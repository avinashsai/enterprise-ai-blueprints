# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The station side of the link: write it down, then try to send it.

Order of operations is the whole design. A record is spooled to disk BEFORE any send is
attempted, so the worst case of a dropped link is a late delivery rather than a lost
incident, and the spool is drained in order so that an observation always reaches the
analyst before the evidence that answers it.

Retries are safe because the far end is idempotent by naming, not by luck: the same
record delivered three times lands on the same path three times. That is what allows
this side to be dumb and keep retrying instead of maintaining an acknowledgement
protocol on a box that reboots.

Only a failure of the LINK is retried. A receiver that refused the document itself — it
does not decode, it is too large — will refuse it on every attempt, and a refused head
of the queue used to hold every record behind it forever. Such a document is moved to
``dead/`` beside the spool with the reason next to it, and the queue moves on. A link
that is down is retried with a doubling pause, so a station in a long outage costs one
send timeout a minute, not two per record.

A failed send never raises into the station's loop — the document stays in the spool,
whatever the transport threw. What the loop would otherwise never see — the link going
and coming back, a refusal, a full spool dropping records — is told to ``notify``, one
line each.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

from ..contracts import EvidenceBundle, Observation, Report
from . import wire
from .receiver import Receiver
from .store import atomic_write
from ..urls import require_http

#: A spool this deep means the link has been down for a long time. The oldest records
#: are dropped first: during an outage the newest state of the station is the useful one,
#: and an unbounded queue on a base station eventually fills the partition the daemons
#: are logging to. An incident's onset is the exception — see ``Shipper._spool``.
MAX_QUEUED = 500

#: Where a document the receiver refused is kept, under the spool directory.
DEAD_DIR = "dead"

#: The pause after a failed send doubles from the first to the last, in seconds.
BACKOFF_FIRST_S = 2.0
BACKOFF_MAX_S = 60.0

#: 4xx answers that are about the path to the receiver, not about the document: a proxy
#: that refuses (403, 407), a URL that points at the wrong service (404), a receiver
#: asking to be left alone for a while (408, 429). Dead-lettering on these would bury a
#: whole outage's records over one wrong setting, so they are retried like a 5xx.
_NOT_ABOUT_THE_DOCUMENT = frozenset({401, 403, 404, 407, 408, 425, 429})

_SPOOLED = re.compile(r"^(?P<seq>\d{6})-(?P<kind>[a-z]+)\.json$")
_TEMPORARY = re.compile(r"^\d{6}-[a-z]+\.json(\.[A-Za-z0-9-]+)?\.tmp$")


class TransportError(RuntimeError):
    """A send that did not get through, with the reason to log.

    ``permanent`` means the receiver refused this document and will refuse it again;
    anything else is the link, and worth another try.
    """

    def __init__(self, message: str, status: Optional[int] = None,
                 permanent: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.permanent = permanent


class Transport(Protocol):
    name: str

    def send(self, message: Mapping[str, Any]) -> None:
        """Deliver one message, or raise ``TransportError``."""


class LocalTransport:
    """Straight into a receiver in this process — for one-box runs and for tests.

    Worth having as a real transport rather than a test double: it exercises the same
    encode/decode path as HTTP, so a document that would not survive the wire fails here
    too instead of passing locally and failing on the station.
    """

    def __init__(self, receiver: Receiver, name: str = "local") -> None:
        self.receiver = receiver
        self.name = name
        self.accepted: List[str] = []

    def send(self, message: Mapping[str, Any]) -> None:
        try:
            result = self.receiver.accept(json.loads(json.dumps(message)))
        except wire.WireError as exc:
            raise TransportError(f"receiver refused it: {exc}", 422,
                                 permanent=True) from exc
        self.accepted.append(str(result))


class HttpTransport:
    """POST one message to a receiver's ``/ingest``.

    No authentication here. In a real deployment this belongs behind mutual TLS at the
    edge — the transport must not be mistaken for the security boundary, and putting a
    shared secret in this file would put it in every station's image.
    """

    def __init__(self, base_url: str, timeout_s: float = 10.0,
                 max_body_bytes: int = 1024 * 1024) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_body_bytes = max_body_bytes
        self.name = self.base_url

    def send(self, message: Mapping[str, Any]) -> None:
        body = json.dumps(message).encode("utf-8")
        if len(body) > self.max_body_bytes:
            raise TransportError(f"{len(body)} B message is over the "
                                 f"{self.max_body_bytes} B limit", permanent=True)
        request = urllib.request.Request(
            f"{self.base_url}/ingest", data=body,
            headers={"Content-Type": "application/json"})
        try:
            require_http(request.full_url)
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response: # nosec B310 - scheme checked by require_http
                if response.status >= 300:
                    raise TransportError(f"{self.base_url} answered {response.status}",
                                         response.status)
        except urllib.error.HTTPError as exc:
            raise TransportError(f"{self.base_url} answered {exc.code}: "
                                 f"{exc.read()[:200].decode('utf-8', 'replace')}",
                                 exc.code, permanent=refused(exc.code)) from exc
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException, ValueError) as exc:
            # A garbled answer or a URL that does not parse is still the link: the
            # document is fine, and it waits in the spool until the setting is fixed.
            raise TransportError(f"{self.base_url} unreachable: {exc}") from exc


def refused(status: int) -> bool:
    """Whether an HTTP answer refuses the document itself, so a retry cannot help."""
    return 400 <= status < 500 and status not in _NOT_ABOUT_THE_DOCUMENT


class Shipper:
    """A spool directory and a transport. Nothing is sent that is not first written."""

    def __init__(self, transport: Transport, spool_dir: str,
                 max_queued: int = MAX_QUEUED,
                 clock: Callable[[], float] = time.monotonic,
                 notify: Optional[Callable[[str], None]] = None) -> None:
        self.transport = transport
        self.spool_dir = os.path.abspath(spool_dir)
        self.dead_dir = os.path.join(self.spool_dir, DEAD_DIR)
        self.max_queued = max_queued
        self.clock = clock
        #: Told, in one line, when the link goes and comes back and when a document is
        #: refused or dropped — thinned out like ``runtime.Complaints`` while it lasts.
        #: Otherwise a station whose records go nowhere logs exactly what a healthy one
        #: does.
        self.notify = notify
        self.dropped = 0
        self.dead = 0
        self.last_error = ""
        self._failures = 0
        self._next_try = 0.0
        os.makedirs(self.spool_dir, exist_ok=True)
        # A write interrupted by a crash leaves its temporary behind, and nothing else
        # will ever remove it: it is not a spooled name, so it is never sent either.
        for name in _listdir(self.spool_dir):
            if _TEMPORARY.match(name):
                _unlink(os.path.join(self.spool_dir, name))

    # -- putting things in -------------------------------------------------
    def ship(self, kind: str, doc: Any) -> bool:
        """Spool one document and try to drain. True when the queue is now empty.

        While a failed send is being waited out, the document is only spooled: the next
        attempt is the one ``due()`` allows, not one per document shipped meanwhile.
        """
        self._spool(kind, wire.message(kind, doc))
        return self._drain()

    def ship_observation(self, observation: Observation) -> bool:
        return self.ship(wire.OBSERVATION, observation)

    def ship_bundle(self, bundle: EvidenceBundle) -> bool:
        return self.ship(wire.BUNDLE, bundle)

    def ship_report(self, report: Report) -> bool:
        return self.ship(wire.REPORT, report)

    def ship_detail(self, incident_id: str, ref: str, text: str) -> bool:
        """Only ever sent because somebody asked for it by ref."""
        self._spool(wire.DETAIL, wire.detail_message(incident_id, ref, text))
        return self._drain()

    # -- getting them out --------------------------------------------------
    def flush(self) -> Tuple[int, int]:
        """Send what is queued, oldest first; stop at the first failure of the link.

        Stopping preserves order, which is what makes the analyst's view of an incident
        coherent: a bundle that arrives before the observation it answers cannot be
        placed, and a receiver that has to buffer out-of-order documents is a second
        implementation of this queue on the wrong machine. A document the receiver
        REFUSED does not stop it — it is dead-lettered and the next one goes.

        An explicit flush always tries, whatever the backoff says; ``due()`` is for a
        loop deciding whether to call this at all.

        A transport that raises something other than ``TransportError`` has a bug, and a
        bug is no verdict on the document: it is kept and tried again like a link that
        is down, with the exception's type in ``last_error``.
        """
        sent = 0
        for name in self.queue():
            path = os.path.join(self.spool_dir, name)
            message = _read(path)
            if message is None:
                _unlink(path)                 # unreadable: nothing to retry
                continue
            try:
                self.transport.send(message)
            except Exception as exc:          # noqa: BLE001 - see the docstring
                self.last_error = (str(exc) if isinstance(exc, TransportError)
                                   else f"{type(exc).__name__}: {exc}")
                if getattr(exc, "permanent", False):
                    self._bury(path, name, exc)
                    continue
                self._failed()
                break
            _unlink(path)
            sent += 1
            if self._failures:
                self._say(f"{self.transport.name} reached again after {self._failures} "
                          f"failed attempt(s)")
            self._failures, self._next_try, self.last_error = 0, 0.0, ""
        return sent, len(self.queue())

    def due(self) -> bool:
        """Whether the pause after the last failed send is over."""
        return self.clock() >= self._next_try

    def queue(self) -> List[str]:
        return sorted(name for name in _listdir(self.spool_dir)
                      if _SPOOLED.match(name))

    def queued(self) -> int:
        return len(self.queue())

    def buried(self) -> List[str]:
        """What the receiver refused, oldest first; each has a ``.why`` beside it."""
        return sorted(name for name in _listdir(self.dead_dir) if name.endswith(".json"))

    # -- internals ---------------------------------------------------------
    def _drain(self) -> bool:
        if self.due():
            return self.flush()[1] == 0
        return self.queued() == 0

    def _failed(self) -> None:
        """One more failed send: wait longer before the next, and say so now and then."""
        self._failures += 1
        pause = min(BACKOFF_FIRST_S * 2 ** (self._failures - 1), BACKOFF_MAX_S)
        self._next_try = self.clock() + pause
        if _thinned(self._failures):
            self._say(f"{self.transport.name} not reached ({self.last_error}); "
                      f"{self.queued()} queued, next try in {pause:.0f} s")

    def _say(self, line: str) -> None:
        if self.notify is not None:
            self.notify(line)

    def _spool(self, kind: str, message: Mapping[str, Any]) -> str:
        """Write one document to the spool, making room if it is full.

        Room is made by dropping the oldest document that is not an incident's onset.
        The onset is the one record that dates the incident and carries the evidence
        taken while the fault was live; every later record of an outage is a newer view
        of the same thing and can be spared first. Only a spool of nothing but onsets
        loses one, the oldest.
        """
        queue = self.queue()
        while len(queue) >= self.max_queued:
            victim = next((name for name in queue
                           if not _onset(os.path.join(self.spool_dir, name))), queue[0])
            queue.remove(victim)
            _unlink(os.path.join(self.spool_dir, victim))
            self.dropped += 1
            if _thinned(self.dropped):
                self._say(f"spool full at {self.max_queued}: dropped {victim} "
                          f"({self.dropped} so far)")
        seq = _next_seq(queue)
        path = os.path.join(self.spool_dir, f"{seq:06d}-{kind}.json")
        return atomic_write(path, json.dumps(message))

    def _bury(self, path: str, name: str, exc: BaseException) -> None:
        """Move a refused document aside, with why, so it neither blocks nor vanishes.

        Kept for an operator to read or re-send by hand — a refusal after an upgrade of
        one half is a version mismatch, and the records are still worth having — and
        bounded like the spool, so a receiver refusing everything cannot fill the disk.
        """
        stem = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{name[:-5]}"
        target, n = os.path.join(self.dead_dir, f"{stem}.json"), 1
        os.makedirs(self.dead_dir, exist_ok=True)
        while os.path.exists(target):
            n += 1
            target = os.path.join(self.dead_dir, f"{stem}-{n}.json")
        os.replace(path, target)
        atomic_write(f"{target[:-5]}.why", f"{exc}\n")
        self.dead += 1
        self._say(f"{self.transport.name} refused {name}, kept as {target}: {exc}")
        buried = self.buried()
        for old in buried[:max(len(buried) - self.max_queued, 0)]:
            _unlink(os.path.join(self.dead_dir, old))
            _unlink(os.path.join(self.dead_dir, f"{old[:-5]}.why"))


def _next_seq(queue: List[str]) -> int:
    """One past the highest sequence still on disk.

    Derived from the directory rather than kept in memory so that a restart does not
    renumber: a fresh counter would write ``000001`` again and the flush order would put
    a new observation behind an old bundle.
    """
    highest = 0
    for name in queue:
        match = _SPOOLED.match(name)
        if match:
            highest = max(highest, int(match.group("seq")))
    return highest + 1


def _thinned(count: int) -> bool:
    """The 1st, 2nd, 4th, 8th... of something that keeps happening."""
    return count & (count - 1) == 0


def _onset(path: str) -> bool:
    """Whether a spooled document is the observation that opened its incident."""
    if not path.endswith(f"-{wire.OBSERVATION}.json"):
        return False
    doc = (_read(path) or {}).get("doc")
    return isinstance(doc, dict) and doc.get("emitted_because") == "opened"


def _read(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _listdir(path: str) -> List[str]:
    try:
        return os.listdir(path)
    except OSError:
        return []
