# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The loopback: the analyst asking the station for something it did not ship.

Two things get asked for, and they are different.

*Another measurement.* The analyst names a tool. It goes through the same server, the
same allowlist and the same scope as the planned round — the analyst has no more
authority than the table did, it only has different questions. The cap is two calls,
because an analyst that can measure indefinitely will keep measuring instead of
concluding.

*The full text of something it has a summary of.* No new measurement, no cost, no risk:
the bytes are already on the station and were left there because they did not fit in a
payload. This is the reason the summary can be short in the first place.

The scope is NOT taken from the request. It is loaded from the observation the station
itself published, so a loopback cannot point a tool at a device this incident was never
about — including in the case where the analyst is a model that has been talked into
asking.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..contracts import (EvidenceBundle, EvidenceItem, EvidenceStatus, IncidentState,
                         Observation, from_dict)
from ..evidence.host import Host
from ..evidence.toolserver import LocalTools, ToolAccess, ToolSpec
from ..transport.store import Store
from ..urls import require_http

PRODUCER = "loopback/1"

#: What one round of analyst-driven measurement may cost. Small enough that a report is
#: still produced in one pass, and it is one round, not a conversation.
MAX_LOOPBACK_CALLS = 2


@dataclass(frozen=True)
class Request:
    """One thing the analyst asked for, already shaped for the tool server."""

    tool: str
    args: Mapping[str, Any]
    reason: str = ""

    @staticmethod
    def parse(raw: Mapping[str, Any]) -> Optional["Request"]:
        tool = str(raw.get("tool", "")).strip()
        if not tool:
            return None
        args = raw.get("args") or {}
        if not isinstance(args, Mapping):
            args = {}
        reason = " ".join(str(raw.get("reason", "")).split())[:160]
        return Request(tool, {str(k): v for k, v in args.items()},
                       reason or "asked for by the analyst")

    def render(self) -> str:
        inner = ", ".join(f"{k}={v}" for k, v in sorted(self.args.items()))
        return f"{self.tool}({inner})"


class LocalEvidenceSource:
    """Runs the loopback on this machine, against the station's own store."""

    def __init__(self, store: Store, host: Host,
                 registry: Optional[Mapping[str, ToolSpec]] = None,
                 limit: int = MAX_LOOPBACK_CALLS,
                 tools: Optional[ToolAccess] = None) -> None:
        self.store = store
        self.host = host
        # The same access the planned round used, so the loopback cannot become a second
        # way onto the machine: if the station's tools live in another process, so do
        # the analyst's.
        self.tools = tools if tools is not None else LocalTools(host, registry)
        self.limit = limit

    def run(self, incident_id: str,
            requests: Sequence[Mapping[str, Any]]) -> EvidenceBundle:
        observation = self.store.latest_observation(incident_id)
        if observation is None:
            return self._refuse(incident_id, requests,
                                f"{incident_id} is not an incident this station knows")
        parsed = [r for r in (Request.parse(raw) for raw in requests) if r]
        open_now = observation.state is IncidentState.OPEN

        items: List[EvidenceItem] = []
        for index, request in enumerate(parsed):
            if index >= self.limit:
                items.append(EvidenceItem(
                    tool=request.tool, reason=request.reason, requested_by="analyst",
                    status=EvidenceStatus.DENIED, args=dict(request.args),
                    summary=f"the loopback allows {self.limit} call(s) per round"))
                continue
            measurement = self.tools.call(observation.scope, request.tool, request.args,
                                          request.reason, "analyst",
                                          incident_open=open_now)
            items.append(measurement.item)
            if measurement.detail:
                self.store.put_detail(
                    incident_id,
                    f"seq{observation.record_seq}-lb{index:02d}-{request.tool}",
                    measurement.detail)
        return self._bundle(observation, items)

    def detail(self, incident_id: str, ref: str) -> Optional[str]:
        found = self.store.find_detail(incident_id, ref)
        return None if found is None else found[1]

    # -- internals ---------------------------------------------------------
    def _bundle(self, observation: Observation,
                items: Sequence[EvidenceItem]) -> EvidenceBundle:
        counts: Dict[str, int] = {"items": len(items)}
        for status in EvidenceStatus:
            hits = sum(1 for item in items if item.status is status)
            if hits:
                counts[status.value] = hits
        return EvidenceBundle(incident_id=observation.incident_id,
                              observation_seq=observation.record_seq,
                              produced_by=PRODUCER, items=tuple(items),
                              agent="analyst loopback", counts=counts)

    def _refuse(self, incident_id: str, requests: Sequence[Mapping[str, Any]],
                why: str) -> EvidenceBundle:
        """An unknown incident is answered, not ignored.

        The analyst gets a bundle saying the request was refused and why. Returning
        nothing would look identical to a station where every tool found nothing, which
        is the one reading this pipeline must never allow.
        """
        items = tuple(EvidenceItem(tool=str(raw.get("tool", "?")), reason="loopback",
                                   requested_by="analyst",
                                   status=EvidenceStatus.DENIED, summary=why)
                      for raw in requests) or (
            EvidenceItem(tool="none", reason="loopback", requested_by="analyst",
                         status=EvidenceStatus.DENIED, summary=why),)
        return EvidenceBundle(incident_id=incident_id, observation_seq=0,
                              produced_by=PRODUCER, items=items,
                              agent="analyst loopback",
                              counts={"items": len(items),
                                      EvidenceStatus.DENIED.value: len(items)})


class HttpEvidenceSource:
    """The same loopback over the wire, for an analyst that is not on the station.

    Failures come back as a refused bundle rather than as an exception: the station
    being unreachable is a fact about the incident that belongs in the report, and it
    must not be the reason no report exists.
    """

    def __init__(self, base_url: str, timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def run(self, incident_id: str,
            requests: Sequence[Mapping[str, Any]]) -> EvidenceBundle:
        body = json.dumps({"incident_id": incident_id,
                           "requests": [dict(r) for r in requests]}).encode("utf-8")
        request = urllib.request.Request(f"{self.base_url}/evidence", data=body,
                                        headers={"Content-Type": "application/json"})
        try:
            require_http(request.full_url)
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response: # nosec B310 - scheme checked by require_http
                return from_dict(EvidenceBundle,
                                 json.loads(response.read().decode("utf-8")))
        except Exception as exc:                     # noqa: BLE001 - see the docstring
            return EvidenceBundle(
                incident_id=incident_id, observation_seq=0, produced_by=PRODUCER,
                items=(EvidenceItem(tool="none", reason="loopback",
                                    requested_by="analyst",
                                    status=EvidenceStatus.ERROR,
                                    summary=f"the station did not answer: {exc}"),),
                agent="analyst loopback", counts={"items": 1, "error": 1})

    def detail(self, incident_id: str, ref: str) -> Optional[str]:
        query = urllib.parse.urlencode({"incident_id": incident_id, "ref": ref})
        try:
            url = require_http(f"{self.base_url}/detail?{query}")
            with urllib.request.urlopen(url, timeout=self.timeout_s) as response: # nosec B310 - scheme checked by require_http
                return response.read().decode("utf-8", "replace")
        except Exception:                            # noqa: BLE001
            return None
