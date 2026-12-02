# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The analyst side's front door: decode, store, and say what happened.

It does one job and finishes. Analysis is NOT started from inside a receiver, it is
offered through a callback, because the two have opposite failure requirements: an
ingest that blocks while a CPU-served model thinks for ninety seconds is an ingest that
drops the next station's record, and the record is the part that must not be lost. The
callback is expected to hand the work to a queue and return; one that raises is logged,
and the document it was offered stays stored and accepted — the sweep finds it later.

Everything about a re-delivery is boring here, which is the point. The store's names
carry document identity, so accepting the same record twice is a write of the same
bytes to the same path; the receiver reports it as ``duplicate``, and a duplicate is not
offered to the callbacks again. A bundle is named by its content, so a station that
re-sends after a timeout gets ``duplicate`` back instead of buying a second analysis.

Reports are refused unless asked for. The analyst writes its own, and a report arriving
over the wire is somebody else's opinion replacing it, keyed to the same record.
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from ..contracts import EvidenceBundle, Observation, Report
from . import wire
from .store import Store


@dataclass(frozen=True)
class Accepted:
    """What the receiver did with one message, in a form a log line can hold."""

    kind: str
    incident_id: str
    path: str = ""
    duplicate: bool = False
    note: str = ""

    def __str__(self) -> str:
        state = "duplicate" if self.duplicate else "stored"
        tail = f" ({self.note})" if self.note else ""
        return f"{state} {self.kind} for {self.incident_id}{tail}"


class Receiver:
    """Stateless apart from its store, so several may run over the same root.

    The lock is only so that two deliveries of one document racing inside this process
    — a retry arriving while the first is still being written — agree on which of them
    was news.
    """

    def __init__(self, store: Store,
                 on_observation: Optional[Callable[[Observation], None]] = None,
                 on_bundle: Optional[Callable[[EvidenceBundle], None]] = None,
                 accept_reports: bool = False) -> None:
        self.store = store
        self.on_observation = on_observation
        self.on_bundle = on_bundle
        self.accept_reports = accept_reports
        self._lock = threading.Lock()

    def accept(self, raw: Mapping[str, Any]) -> Accepted:
        kind, doc = wire.decode(raw)          # raises WireError; the caller reports it
        try:
            if kind == wire.OBSERVATION:
                return self._observation(doc)
            if kind == wire.BUNDLE:
                return self._bundle(doc)
            if kind == wire.REPORT:
                return self._report(doc)
            return self._detail(doc)
        except wire.WireError:
            raise
        except ValueError as exc:             # the store refused a name: see Store._dir
            raise wire.WireError(str(exc)) from exc

    def accept_json(self, text: str) -> Accepted:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise wire.WireError(f"not JSON: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise wire.WireError("a message must be an object")
        return self.accept(raw)

    # -- per kind ----------------------------------------------------------
    def _observation(self, observation: Observation) -> Accepted:
        with self._lock:
            # A conflicting re-delivery raises ValueError, which accept() turns into a
            # refusal (422): see Store.put_observation.
            path, known = self.store.put_observation(observation)
        note = (f"seq {observation.record_seq}, "
                f"{observation.emitted_because.value}, "
                f"{observation.severity.value}")
        if not known:
            note += self._offer(self.on_observation, observation)
        return Accepted(wire.OBSERVATION, observation.incident_id, path, known, note)

    def _bundle(self, bundle: EvidenceBundle) -> Accepted:
        with self._lock:
            known = self._exists(bundle.incident_id, self.store.bundle_name(bundle))
            path = self.store.put_bundle(bundle)
        note = f"{len(bundle.items)} item(s) for seq {bundle.observation_seq}"
        if not known:
            note += self._offer(self.on_bundle, bundle)
        return Accepted(wire.BUNDLE, bundle.incident_id, path, known, note)

    def _report(self, report: Report) -> Accepted:
        if not self.accept_reports:
            raise wire.WireError("this receiver writes its own reports and takes none "
                                 "from elsewhere (--accept-reports to allow it)")
        with self._lock:
            known = self._exists(report.incident_id,
                                 f"report-{report.observation_seq:04d}.json")
            path = self.store.put_report(report)
        return Accepted(wire.REPORT, report.incident_id, path, known,
                        f"by {report.analyst}")

    def _detail(self, detail: Mapping[str, Any]) -> Accepted:
        incident_id = str(detail["incident_id"])
        ref = str(detail["ref"])
        path = self.store.put_detail(incident_id, ref, str(detail.get("text", "")))
        return Accepted(wire.DETAIL, incident_id, path, False, ref)

    def _exists(self, incident_id: str, name: str) -> bool:
        return self.store.exists(incident_id, name)

    @staticmethod
    def _offer(callback: Optional[Callable[[Any], None]], doc: Any) -> str:
        """Hand news on. A hook that fails costs its own work, never the delivery."""
        if callback is None:
            return ""
        try:
            callback(doc)
        except Exception as exc:                 # noqa: BLE001 - see the docstring
            print(f"[receiver] the hook for {getattr(doc, 'incident_id', '?')} failed: "
                  f"{exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            return f"; hook failed: {exc}"
        return ""
