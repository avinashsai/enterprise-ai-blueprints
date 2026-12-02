# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Where documents live: one directory per incident, identity in the filename.

That is the whole idempotency mechanism. An observation is ``observation-3.json``
because it is record 3 of that incident, so the same record delivered twice — after a
retry, after a spool flush, after somebody replays yesterday's queue — overwrites
itself and the envelope still has one of it. Nothing has to compare documents, and
there is no sequence counter on the receiving side to get out of step.

A store is used on both sides for different reasons. The station keeps its own records
plus the full tool outputs, which are far too large to ship and are fetched by ref only
when the analyst asks. The analyst side keeps what arrived plus its reports. Same code,
different roots.

Plain files, on purpose. A database would be one more thing to install on a base
station, and this data is small, append-mostly, and needs to be readable by an engineer
with ``cat`` at three in the morning.

Forgetting is the one thing that removes a document, and it removes whole incidents,
never only their reports: a record without a report is exactly what the analyst's sweep
analyses again, so deleting the opinions alone would have them written back within a
minute. The wall and the receiver are separate processes over one root, so a forget is
announced where both can see it — a counter in ``.forgotten`` at the root, bumped BEFORE
anything is removed — and an analysis that was in hand when it moved throws its result
away instead of re-creating the incident it was about.

An incident id names a directory, and it arrives from the network, so it is checked
rather than cleaned: one that is not a plain name is refused on write and simply absent
on read. Cleaning it would file ``../x`` and ``.._x`` under one directory — two incidents
merged by a sender's typo, with nobody told.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

from ..contracts import (Envelope, EvidenceBundle, Observation, Report, dumps,
                         from_dict)

_SAFE = re.compile(r"[^A-Za-z0-9._-]")

#: What an incident id may be: a plain name, so never a path, a dot name or empty.
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")

DETAIL_DIR = "detail"

#: The forget counter, at the root. A dot name, so it can never be an incident id.
FORGOTTEN = ".forgotten"

#: Temporary names are unique per write, so two writers of one document never share one.
_SERIAL = itertools.count()


class Store:
    """A directory of incidents. Every write is atomic; every name is derived."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)

    # -- writing -----------------------------------------------------------
    def put_observation(self, observation: Observation,
                        replace: bool = False) -> Tuple[str, bool]:
        """Written once: ``(path, already_stored)``.

        An observation is what the station measured, and the report written from it
        stands on exactly those measurements. A re-delivery of the same document lands
        on itself and writes nothing. A *different* document under the same incident id
        and sequence is refused (ValueError): replacing it would leave the stored
        evidence and the report that was written from the first one disagreeing, and
        the analysis is not run again for a sequence number it has seen.

        ``replace=True`` is for the stores that hold the writer's own copy: the station's,
        and a replay's. There the newest measurement is the one to keep, and a station
        that refused its own record would never ship it.
        """
        name = f"observation-{observation.record_seq:04d}.json"
        body = dumps(observation, indent=1)
        directory = self._where(observation.incident_id)
        path = os.path.join(directory, name) if directory is not None else None
        if path is not None and os.path.exists(path) and not replace:
            with open(path, encoding="utf-8") as fh:
                if fh.read() == body:
                    return path, True
            raise ValueError(f"{observation.incident_id} seq {observation.record_seq} is "
                             f"already stored with different content; the stored one "
                             f"stands, and the report written from it")
        return self._write(observation.incident_id, name, body), False

    def put_bundle(self, bundle: EvidenceBundle) -> str:
        """Named by content so a re-delivered bundle lands on itself.

        Several bundles can legitimately belong to one observation — the planned round,
        then whatever the analyst asked for afterwards — so the sequence number alone
        cannot name the file, and a counter would number the same bundle differently on
        each delivery.
        """
        body = dumps(bundle, indent=1)
        return self._write(bundle.incident_id,
                           _bundle_name(bundle.observation_seq, body), body)

    def bundle_name(self, bundle: EvidenceBundle) -> str:
        """The file ``put_bundle`` would write, for asking whether it already exists."""
        return _bundle_name(bundle.observation_seq, dumps(bundle, indent=1))

    def put_report(self, report: Report) -> str:
        """One report per observation, replaceable.

        The report is the only document that may be rewritten: it is an opinion, a
        better one can be formed later, and the measurements it rests on are stored
        separately and are not touched.
        """
        return self._write(report.incident_id,
                           f"report-{report.observation_seq:04d}.json",
                           dumps(report, indent=1))

    def put_detail(self, incident_id: str, ref: str, text: str) -> str:
        return self._write(incident_id, os.path.join(DETAIL_DIR, f"{_safe(ref)}.txt"),
                           text)

    def put_text(self, incident_id: str, name: str, text: str) -> str:
        """A rendering, beside the documents it was made from.

        The markdown report is not a document in the schema — it is one presentation of
        a Report — so it is written as plain text and left out of ``load``. Regenerating
        it from the stored documents must always be possible, and that is only true if
        nothing ever reads it back.
        """
        return self._write(incident_id, _safe(name), text)

    def put_details(self, incident_id: str, details) -> int:
        for ref, text in dict(details).items():
            self.put_detail(incident_id, ref, text)
        return len(dict(details))

    # -- reading -----------------------------------------------------------
    def load(self, incident_id: str) -> Envelope:
        """Everything known about one incident, in the order it became known."""
        directory = self._where(incident_id)
        envelope = Envelope()
        for name in sorted(_listdir(directory)):
            if not name.endswith(".json"):
                continue
            data = _read_json(os.path.join(directory, name))
            if data is None:
                continue
            if name.startswith("observation-"):
                envelope.observations.append(from_dict(Observation, data))
            elif name.startswith("bundle-"):
                envelope.bundles.append(from_dict(EvidenceBundle, data))
            elif name.startswith("report-"):
                envelope.reports.append(from_dict(Report, data))
        envelope.observations.sort(key=lambda o: o.record_seq)
        envelope.bundles.sort(key=lambda b: b.observation_seq)
        return envelope

    def latest_observation(self, incident_id: str) -> Optional[Observation]:
        return self.load(incident_id).latest

    def incidents(self) -> List[str]:
        """Incident ids, most recently written first."""
        pairs: List[Tuple[float, str]] = []
        for name in _listdir(self.root):
            path = os.path.join(self.root, name)
            if valid_id(name) and os.path.isdir(path):
                pairs.append((os.path.getmtime(path), name))
        return [name for _, name in sorted(pairs, reverse=True)]

    def exists(self, incident_id: str, name: str) -> bool:
        """Whether one document is already stored, for reporting a re-delivery."""
        directory = self._where(incident_id)
        return directory is not None and os.path.exists(os.path.join(directory, name))

    def detail(self, incident_id: str, ref: str) -> Optional[str]:
        directory = self._where(incident_id)
        if directory is None:
            return None
        path = os.path.join(directory, DETAIL_DIR, f"{_safe(ref)}.txt")
        try:
            with open(path, encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            return None

    def details(self, incident_id: str) -> List[str]:
        directory = self._where(incident_id)
        if directory is None:
            return []
        return sorted(name[:-4] for name in _listdir(os.path.join(directory, DETAIL_DIR))
                      if name.endswith(".txt"))

    def find_detail(self, incident_id: str, wanted: str) -> Optional[Tuple[str, str]]:
        """Resolve a loose request — a ref, or just a tool name — to one detail.

        The analyst reads a bundle where each item is a tool name, not a ref, so asking
        for "the kernel log" must work without knowing the storage scheme. Where a tool
        ran more than once for one incident the newest wins, because the refs sort by
        the record they were gathered for and a later record is the more current
        measurement.
        """
        available = self.details(incident_id)
        if not available:
            return None
        key = _safe(wanted)
        if key in available:
            return key, self.detail(incident_id, key) or ""
        matches = [ref for ref in available if key and key in ref]
        if not matches:
            return None
        best = sorted(matches)[-1]
        return best, self.detail(incident_id, best) or ""

    # -- forgetting ---------------------------------------------------------
    def generation(self) -> int:
        """How many times this store has been told to forget everything; 0 if never."""
        try:
            with open(os.path.join(self.root, FORGOTTEN), encoding="utf-8") as fh:
                return int(fh.read().strip() or 0)
        except (OSError, ValueError):
            return 0

    def forget_all(self) -> Tuple[List[str], List[str]]:
        """Remove every incident, whole: ``(removed, left)``.

        The counter moves first, so a writer that checks it after this line cannot miss
        the forget. ``left`` names an incident that could not be removed — a writer
        racing the delete re-created a file in it — so the caller can say so instead of
        claiming an empty store.
        """
        atomic_write(os.path.join(self.root, FORGOTTEN), f"{self.generation() + 1}\n")
        removed: List[str] = []
        left: List[str] = []
        for incident_id in self.incidents():
            path = os.path.join(self.root, incident_id)
            shutil.rmtree(path, ignore_errors=True)
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)     # one retry after a racer
            (left if os.path.exists(path) else removed).append(incident_id)
        _fsync_dir(self.root)
        return removed, left

    def unwrite(self, incident_id: str, paths: List[str]) -> None:
        """Take back files written for an incident that was forgotten meanwhile.

        Only those files: a record that arrived after the forget is new, and stays. The
        directory goes too once nothing is left in it, so the wall does not list an
        incident the forget already took away.
        """
        for path in paths:
            with contextlib.suppress(OSError):
                os.unlink(path)
        directory = self._where(incident_id)
        if directory is None:
            return
        with contextlib.suppress(OSError):
            os.rmdir(os.path.join(directory, DETAIL_DIR))
        with contextlib.suppress(OSError):
            os.rmdir(directory)

    # -- internals ---------------------------------------------------------
    def _dir(self, incident_id: str) -> str:
        """Where an incident is written. A name that is not an id is refused."""
        if not valid_id(incident_id):
            raise ValueError(f"not an incident id: {incident_id!r}")
        return os.path.join(self.root, incident_id)

    def _where(self, incident_id: str) -> Optional[str]:
        """Where an incident is read from, or ``None``: no incident has that name."""
        return os.path.join(self.root, incident_id) if valid_id(incident_id) else None

    def _write(self, incident_id: str, name: str, body: str) -> str:
        return atomic_write(os.path.join(self._dir(incident_id), name), body)


def valid_id(name: object) -> bool:
    """Whether ``name`` can be an incident id: see ``ID_PATTERN``."""
    return isinstance(name, str) and ID_PATTERN.fullmatch(name) is not None


def atomic_write(path: str, body: str) -> str:
    """The whole file or none of it, still there after the power comes back.

    A reader sees whole files only because the rename is atomic. The file is flushed to
    the disk before the rename and the directory after it, because a rename the kernel
    has not written down is undone by exactly the power cut it was meant to survive —
    and the half-written document it leaves is the one ``_read_json`` then skips. The
    temporary name is unique per write: a fixed ``path.tmp`` let a sweep and a delivery
    writing the same report interleave into one file.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.{os.getpid()}-{next(_SERIAL)}.tmp"
    try:
        with open(temporary, "x", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    _fsync_dir(directory)
    return path


def _fsync_dir(directory: str) -> None:
    try:
        handle = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass                                 # not every filesystem syncs a directory
    finally:
        os.close(handle)


def _safe(name: str) -> str:
    """A ref as a file name: no separators, and never a dot name."""
    return _SAFE.sub("_", name)[:120].lstrip(".") or "unnamed"


def _bundle_name(seq: int, body: str) -> str:
    return f"bundle-{seq:04d}-{_digest(body)}.json"


def _digest(body: str) -> str:
    import hashlib
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]


def _listdir(path: Optional[str]) -> List[str]:
    if path is None:
        return []
    try:
        return os.listdir(path)
    except OSError:
        return []


def _read_json(path: str) -> Optional[Dict]:
    """A file that will not parse is skipped, not fatal.

    One corrupt document — a half-written file from a box that lost power mid-write —
    must not make the other twenty unreadable.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None
