# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""One small HTTP server that plays either role, depending on what it is handed.

Given a receiver it is the analyst side: records and bundles arrive, reports can be read
back. Given an evidence source it is the station side, and the loopback works — the
analyst can ask for two more measurements or for the full text of something it only has
a summary of. Given both it is a single-box demo of the whole pipeline.

Given a flow log as well, it will also answer ``GET /flow`` — the station's own account of
what it is doing right now, for a visualiser on the other box. That route is read-only and
present only when a log was attached: a station started without one has no such path, so
the surface a node exposes is still exactly the set of roles it was given.

It is deliberately the stdlib server. This process does not need to be fast, it needs to
be present on a base station with nothing installed and to be readable by whoever is
debugging why a record did not arrive. There is no authentication: mutual TLS at the
edge is the boundary, and a token in this file would be a token in every image.

``/health`` says which contract, guide and code this node runs, so each half can ask the
other at start-up (``check_peer``) instead of learning about a half-finished deploy from
a queue of refused records.
"""
from __future__ import annotations

import functools
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

from ..contracts import SCHEMA_VERSION, EvidenceBundle, dumps, schema_hash, to_dict
from ..guide import guide_sha
from . import wire
from .receiver import Receiver
from ..urls import require_http
from .store import Store

#: Bodies above this are refused unread. A record is a couple of kilobytes; anything of
#: this size is a mistake or an attempt, and reading it first would be the damage.
MAX_BODY_BYTES = 4 * 1024 * 1024

_INCIDENT = re.compile(r"^/incident/(?P<id>[A-Za-z0-9._-]{1,120})$")

#: Paths a viewer polls every second or two. Their request lines are not logged: one per
#: poll buried the lines this log is read for — a record arriving, a record refused.
QUIET_PATHS = frozenset({"/flow", "/health"})

STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache(maxsize=1)
def code_hash() -> str:
    """A hash of every source file of the pipeline package, path and content.

    The schema hash catches a contract that moved; this catches everything else a
    half-finished copy leaves behind — a station running yesterday's detector against
    today's analyst reads as the same version everywhere else.
    """
    digest = hashlib.sha256()
    for directory, subdirs, names in sorted(os.walk(_PACKAGE)):
        subdirs[:] = sorted(d for d in subdirs if d != "__pycache__")
        for name in sorted(n for n in names if n.endswith(".py")):
            path = os.path.join(directory, name)
            digest.update(os.path.relpath(path, _PACKAGE).replace(os.sep, "/")
                          .encode("utf-8") + b"\0")
            with open(path, "rb") as handle:
                digest.update(handle.read() + b"\0")
    return digest.hexdigest()[:12]


@functools.lru_cache(maxsize=1)
def _built_from() -> Tuple[str, str, str]:
    return schema_hash(), guide_sha(), code_hash()


def health(roles: Sequence[str] = ()) -> Dict[str, Any]:
    """What ``/health`` answers: the roles, and what this process was built from."""
    contract, guide, code = _built_from()
    return {"ok": True, "roles": list(roles), "schema_version": SCHEMA_VERSION,
            "schema_hash": contract, "guide_sha": guide, "code_hash": code,
            "started_at": STARTED_AT}


def compare_health(theirs: Mapping[str, Any],
                   mine: Optional[Mapping[str, Any]] = None) -> List[str]:
    """What differs between a peer's ``/health`` and ours, worst first. Empty: nothing.

    A peer without a schema version is incompatible, not unknown: every build that can
    read these documents says which ones it reads, so one that does not is older than
    the contract, or not this pipeline at all.
    """
    mine = health() if mine is None else mine
    version = str(theirs.get("schema_version") or "")
    if not wire.compatible(version):
        return [f"INCOMPATIBLE: the peer reads schema {version or '(none given)'}, this "
                f"side {mine['schema_version']} — documents between them will be refused"]
    out: List[str] = []
    if theirs.get("schema_hash") != mine["schema_hash"]:
        out.append(f"contract differs: schema hash {theirs.get('schema_hash') or '?'} "
                   f"there, {mine['schema_hash']} here — same major version, different "
                   f"fields; deploy the same tree to both halves")
    if theirs.get("guide_sha") != mine["guide_sha"]:
        out.append(f"guide differs: {theirs.get('guide_sha') or '?'} there, "
                   f"{mine['guide_sha']} here — the analyst reads records against a "
                   f"legend the station did not write them with")
    if theirs.get("code_hash") != mine["code_hash"]:
        out.append(f"code differs: {theirs.get('code_hash') or '?'} there, "
                   f"{mine['code_hash']} here — not the same build of the pipeline")
    return out


def check_peer(url: str, timeout_s: float = 5.0) -> List[str]:
    """Ask the other half's ``/health`` and say what does not match.

    Over the same path the documents take — the environment's proxy settings included —
    so a peer this cannot reach is a peer the traffic cannot reach either.
    """
    target = f"{url.rstrip('/')}/health"
    try:
        require_http(target)
        with urllib.request.urlopen(target, timeout=timeout_s) as response: # nosec B310 - scheme checked by require_http
            theirs = json.loads(response.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, http.client.HTTPException,
            ValueError) as exc:
        return [f"no answer from {target} ({exc}); versions not compared"]
    if not isinstance(theirs, Mapping):
        return [f"{target} did not answer with an object; versions not compared"]
    return compare_health(theirs)


class EvidenceSource(Protocol):
    """The station side of the loopback, as the server needs it."""

    def run(self, incident_id: str,
            requests: Sequence[Mapping[str, Any]]) -> EvidenceBundle:
        ...

    def detail(self, incident_id: str, ref: str) -> Optional[str]:
        ...


class Node(ThreadingHTTPServer):
    """A server with the two optional halves attached."""

    daemon_threads = True

    def __init__(self, address: Tuple[str, int], receiver: Optional[Receiver] = None,
                 source: Optional[EvidenceSource] = None,
                 flow: Optional[Any] = None) -> None:
        super().__init__(address, _Handler)
        self.receiver = receiver
        self.source = source
        #: A ``flow.FlowLog`` to publish, or ``None``. Typed loosely on purpose: the
        #: transport layer must not gain a dependency on the visualiser to be able to
        #: hand out its ring.
        self.flow = flow

    @property
    def store(self) -> Optional[Store]:
        return self.receiver.store if self.receiver else None


class _Handler(BaseHTTPRequestHandler):
    server_version = "np-transport/1"
    protocol_version = "HTTP/1.1"

    # -- reading -----------------------------------------------------------
    def do_GET(self) -> None:                                  # noqa: N802
        path = urlparse(self.path)
        if path.path == "/health":
            return self._json(health([role for role, on in
                                      (("receiver", self.server.receiver),
                                       ("station", self.server.source),
                                       ("flow", self.server.flow)) if on]))
        if path.path == "/incidents":
            store = self.server.store
            if store is None:
                return self._text(404, "this node holds no incidents")
            return self._json({"incidents": store.incidents()})
        match = _INCIDENT.match(path.path)
        if match:
            return self._incident(match.group("id"))
        if path.path == "/detail":
            return self._detail(parse_qs(path.query))
        if path.path == "/flow":
            return self._flow(parse_qs(path.query))
        self._text(404, f"no such path: {path.path}")

    def _flow(self, query: Mapping[str, Any]) -> None:
        """What this station is doing, after the caller's cursor.

        ``since`` is the last sequence number the caller already has. The reply says how
        many beats it will never see rather than closing the gap silently, because the ring
        is bounded and a viewer that cannot tell a quiet station from a dropped buffer will
        draw the second as the first.
        """
        log = self.server.flow
        if log is None:
            return self._text(404, "this node is not publishing a flow")
        raw = (query.get("since") or ["0"])[0]
        try:
            since = int(raw)
        except ValueError:
            return self._text(400, f"since must be a number, got {raw!r}")
        self._json(log.state(since))

    def _incident(self, incident_id: str) -> None:
        store = self.server.store
        if store is None:
            return self._text(404, "this node holds no incidents")
        envelope = store.load(incident_id)
        if not envelope.observations:
            return self._text(404, f"nothing stored for {incident_id}")
        self._json({
            "incident_id": incident_id,
            "state": envelope.state.value,
            "observations": [to_dict(o) for o in envelope.observations],
            "bundles": [to_dict(b) for b in envelope.bundles],
            "reports": [to_dict(r) for r in envelope.reports],
        })

    def _detail(self, query: Mapping[str, Any]) -> None:
        source = self.server.source
        if source is None:
            return self._text(404, "this node keeps no tool output")
        incident_id = (query.get("incident_id") or [""])[0]
        ref = (query.get("ref") or [""])[0]
        if not incident_id or not ref:
            return self._text(400, "detail needs incident_id and ref")
        text = source.detail(incident_id, ref)
        if text is None:
            return self._text(404, f"no stored output for {ref}")
        self._text(200, text)

    # -- writing -----------------------------------------------------------
    def do_POST(self) -> None:                                 # noqa: N802
        path = urlparse(self.path).path
        body = self._body()
        if body is None:
            return
        if path == "/ingest":
            return self._ingest(body)
        if path == "/evidence":
            return self._evidence(body)
        self._text(404, f"no such path: {path}")

    def _ingest(self, body: str) -> None:
        receiver = self.server.receiver
        if receiver is None:
            return self._text(404, "this node does not accept records")
        try:
            accepted = receiver.accept_json(body)
        except wire.WireError as exc:
            # 422, not 500: the message was understood and rejected, and a station that
            # retries it forever would never learn that. The reason goes in the body.
            return self._text(422, f"refused: {exc}")
        except OSError as exc:
            # This side's fault — a full disk, a permission — so 500: the station keeps
            # it spooled and tries again, and the reason is in its log instead of a
            # connection that just closed.
            return self._text(500, f"could not store it: {exc}")
        self._text(200, str(accepted))

    def _evidence(self, body: str) -> None:
        source = self.server.source
        if source is None:
            return self._text(404, "this node cannot measure anything")
        try:
            request = json.loads(body)
            incident_id = str(request["incident_id"])
            unknown = sorted(set(request) - {"incident_id", "requests"})
            if unknown:
                # 400 and not an empty bundle. A misspelled key would otherwise answer
                # 200 with nothing measured, which reads exactly like a station that
                # looked and found nothing — the one confusion this pipeline exists to
                # prevent. The toolserver refuses unknown arguments for the same reason.
                raise KeyError(f"unknown field(s) {', '.join(unknown)}")
            requests = list(request["requests"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return self._text(400, f"bad evidence request: {exc}")
        bundle = source.run(incident_id, requests)
        self._json(to_dict(bundle))

    # -- plumbing ----------------------------------------------------------
    def _body(self) -> Optional[str]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._text(400, "Content-Length is not a number")
            return None
        if length <= 0:
            self._text(400, "empty body")
            return None
        if length > MAX_BODY_BYTES:
            self._text(413, f"body over {MAX_BODY_BYTES} B")
            return None
        return self.rfile.read(length).decode("utf-8", "replace")

    def _json(self, payload: Dict[str, Any]) -> None:
        self._send(200, dumps(payload).encode("utf-8"), "application/json")

    def _text(self, status: int, text: str) -> None:
        self._send(status, text.encode("utf-8"), "text/plain; charset=utf-8")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        # A poll that was answered is not news; one that failed still is.
        if self.command == "GET" and urlparse(self.path).path in QUIET_PATHS \
                and isinstance(code, int) and 200 <= code < 300:
            return
        super().log_request(code, size)

    def log_message(self, fmt: str, *args) -> None:
        # Flushed, because this process runs with its stdout in a journal or a log file,
        # where a block-buffered request line arrives long after the event it explains —
        # or not at all, if the process is killed. This log is read while debugging why
        # a record did not arrive; a delayed line is a wrong answer to that question.
        print(f"[transport] {self.address_string()} {fmt % args}", flush=True)


def serve(host: str, port: int, receiver: Optional[Receiver] = None,
          source: Optional[EvidenceSource] = None,
          flow: Optional[Any] = None) -> None:
    node = Node((host, port), receiver=receiver, source=source, flow=flow)
    roles = ", ".join(r for r, on in (("receiver", receiver), ("station", source),
                                      ("flow", flow)) if on)
    print(f"[transport] listening on {host}:{port} as {roles or 'nothing useful'}",
          flush=True)
    try:
        node.serve_forever()
    except KeyboardInterrupt:
        print("\n[transport] stopped")
    finally:
        node.server_close()
