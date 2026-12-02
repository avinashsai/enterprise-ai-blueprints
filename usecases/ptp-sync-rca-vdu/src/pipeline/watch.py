# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Attaching the flow log to a running pipeline, from the outside.

Nothing here is a stage. Every object in this module wraps one that already exists and
forwards to it, so the picture is assembled by decoration rather than by adding a
reporting duty to eight modules that each have one job. That matters more than it
sounds: a visualiser is the kind of feature that ends up threaded through everything it
watches, and then the thing being watched cannot be read without it.

Three properties are held here on purpose.

**Every factory is a pass-through when nobody is watching.** ``watch.tools(access, None)``
returns ``access`` itself — not a wrapper with a null log. A station running without a
visualiser therefore has the same object graph it had before this file existed.

**A wrapper never changes an answer.** It times the call, records how it came out, and
returns exactly what came back. A beat that failed to be written is swallowed; a stage
that failed raises as it always did.

**The seams were already there.** ``Detector.on_tick``/``on_event``,
``Receiver(on_observation=, on_bundle=)``, ``StationRuntime.on_record``,
``AnalystRuntime.on_report`` are existing observer hooks, and ``ToolAccess.call``,
``Chat.complete``, ``Transport.send``, ``KnowledgeBase.lookup`` and ``EvidenceSource.run``
are each the single point their whole stage passes through. The one place that needed a
line added is ``evidence.collect``, which builds its plan internally and so is the only
stage whose fan-out width nothing outside it could see.

A note on teeing. ``cli._watched`` assigns ``detector.on_tick`` directly for the ``-v``
trace, so attaching the flow log by assignment would silently turn the trace off — the
kind of bug where two working features cancel each other. ``detector()`` below composes
with whatever is already attached, in that order, and survives an exception in either.
"""
from __future__ import annotations

import collections
import time
from typing import (Any, Callable, Dict, List, Mapping, Optional, Sequence,
                    Tuple)

from . import flow
from .contracts import (EvidenceBundle, Observation, Report)
from .detect import trace
from .rca.kb import lookup as kb_lookup

#: How many offset readings per daemon the pulse carries. About four minutes at the
#: default two-second tick — long enough to see a fault arrive, short enough that the
#: pulse stays a few kilobytes of JSON on a link that may be a spooled tunnel.
SERIES_POINTS = 120


# ---------------------------------------------------------------------------
# The station's evidence: the tools, and the model that may widen the plan
# ---------------------------------------------------------------------------

class WatchedTools:
    """``ToolAccess`` that beats once per measurement.

    The fan-out is the part of this pipeline an operator most often wants to watch
    happen: eight tools with individual time bounds share one 45 s budget, and which of
    them ran, which were refused by the scope ceiling and which the budget cut is
    otherwise only readable in the bundle after it is all over.
    """

    def __init__(self, inner: Any, log: flow.FlowLog) -> None:
        self._inner = inner
        self._log = log
        self.origin = inner.origin

    def specs(self) -> Mapping[str, Any]:
        return self._inner.specs()

    def call(self, scope: Any, name: str, args: Mapping[str, Any], reason: str,
             requested_by: str, incident_open: Optional[bool] = None) -> Any:
        detail = {"args": dict(args), "reason": reason, "requested_by": requested_by,
                  "origin": self.origin}
        with self._log.span(flow.TOOL, name, detail=detail) as beat:
            measurement = self._inner.call(scope, name, args, reason, requested_by,
                                           incident_open=incident_open)
            item = measurement.item
            beat.done(item.status.value,
                      summary=item.summary[:200], raw_bytes=item.raw_bytes,
                      redactions=item.redactions,
                      open_at_capture=item.incident_open_at_capture)
            return measurement


class WatchedChat:
    """``Chat`` that beats around the one slow thing on a CPU-served model.

    Both agents here run on a CPU and take tens of seconds. That wait is the single
    longest silence in the pipeline and the one most often mistaken for a hang, so the
    beat carries the prompt and reply sizes: a reply of a few bytes from a model that
    took a minute is a different problem from no reply at all.
    """

    def __init__(self, inner: Any, log: flow.FlowLog, stage: str,
                 incident_id: str = "") -> None:
        self._inner = inner
        self._log = log
        self._stage = stage
        self.incident_id = incident_id
        self.name = inner.name

    def complete(self, system: str, user: str, *, max_tokens: int = 800,
                 temperature: float = 0.0, want_json: Optional[bool] = None) -> str:
        detail = {"model": self.name, "system_bytes": len(system.encode("utf-8")),
                  "prompt_bytes": len(user.encode("utf-8")), "max_tokens": max_tokens}
        # Passed on only when a caller chose: a question asked again in words is one the
        # page should show as such, and a client that predates the choice still answers.
        choice = {} if want_json is None else {"want_json": want_json}
        if want_json is False:
            detail["in_words"] = True
        with self._log.span(self._stage, self.name, incident_id=self.incident_id,
                            detail=detail) as beat:
            reply = self._inner.complete(system, user, max_tokens=max_tokens,
                                         temperature=temperature, **choice)
            beat.done(flow.OK if reply.strip() else flow.EMPTY,
                      reply_bytes=len(reply.encode("utf-8")))
            return reply

    def __getattr__(self, name: str) -> Any:
        # ``conceded`` and the negotiation flags belong to the client underneath; a
        # reader asking this wrapper for them should get the real ones.
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# The analyst's inputs: precedent, and the loopback back to the station
# ---------------------------------------------------------------------------

class WatchedKb:
    """``KnowledgeBase`` that beats what was asked and what came back.

    ``empty`` rather than ``ok`` on no match, because "the corpus had nothing for these
    codes" and "the corpus answered" send a reader to different places — the first to the
    notes, the second to the prompt budget that may have dropped them again later.
    """

    def __init__(self, inner: Any, log: flow.FlowLog) -> None:
        self._inner = inner
        self._log = log
        self.name = inner.name

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[Any]:
        detail = {"kb": self.name, "rules": list(rules)[:8], "codes": list(codes)[:8],
                  "limit": limit}
        with self._log.span(flow.KB, self.name, detail=detail) as beat:
            docs = self._inner.search(rules, codes, words, limit)
            beat.done(flow.OK if docs else flow.EMPTY,
                      found=[getattr(d, "doc_id", "?") for d in docs])
            return docs

    def lookup(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3, text: str = "") -> Any:
        """The seam the analyst calls, passed on whole.

        Without it ``kb.lookup`` found no ``lookup`` here and fell back to ``search``, so
        watching the analyst changed what it retrieved: a retriever by meaning was asked by
        codes alone and skipped reading the top cases' mechanism, and a chain's searches came
        back as one, under the chain's name, where a part that failed looked like a part
        that had nothing.
        """
        detail = {"kb": self.name, "rules": list(rules)[:8], "codes": list(codes)[:8],
                  "limit": limit, "in_words": bool(text)}
        with self._log.span(flow.KB, self.name, detail=detail) as beat:
            found = kb_lookup(self._inner, rules, codes, words, limit=limit, text=text)
            failed = [s.kb for s in found.searches if s.error]
            beat.done(flow.OK if found.docs else flow.ERROR if failed else flow.EMPTY,
                      found=[getattr(d, "doc_id", "?") for d in found.docs],
                      failed=failed)
            return found


class WatchedSource:
    """``EvidenceSource`` — the loopback the report model may use to ask for more.

    Beaten on the analyst's side because that is where the request is made; the tool
    calls it causes beat again on the station, under the station's own clock. Two beats
    for one measurement is correct here: the round trip crosses a link that can be down,
    and the gap between them is the only place that shows.
    """

    def __init__(self, inner: Any, log: flow.FlowLog) -> None:
        self._inner = inner
        self._log = log

    def run(self, incident_id: str, requests: Sequence[Mapping[str, Any]]
            ) -> EvidenceBundle:
        asked = [str(r.get("tool", "?")) for r in requests]
        with self._log.span(flow.LOOPBACK, ",".join(asked)[:60],
                            incident_id=incident_id,
                            detail={"asked": asked}) as beat:
            bundle = self._inner.run(incident_id, requests)
            beat.done(flow.OK if bundle.items else flow.EMPTY,
                      got=[i.tool for i in bundle.items],
                      statuses=[i.status.value for i in bundle.items])
            return bundle

    def detail(self, incident_id: str, ref: str) -> Optional[str]:
        return self._inner.detail(incident_id, ref)


# ---------------------------------------------------------------------------
# Getting documents across
# ---------------------------------------------------------------------------

class WatchedTransport:
    """``Transport`` that beats each send, including the ones that fail.

    Wrapped instead of ``Shipper`` because the shipper's job is to survive a link that is
    down: it spools first and drains later, so one document may be sent more than once
    and a beat per send is the true picture of the link. A beat per ``ship()`` would say
    a document left the station when it is sitting in the spool.
    """

    def __init__(self, inner: Any, log: flow.FlowLog) -> None:
        self._inner = inner
        self._log = log
        self.name = inner.name

    def send(self, message: Mapping[str, Any]) -> None:
        kind = str(message.get("kind", "?"))
        doc = message.get("doc") or {}
        incident = str(doc.get("incident_id") or message.get("incident_id") or "")
        with self._log.span(flow.SHIP, kind, incident_id=incident,
                            detail={"via": self.name, "kind": kind}) as beat:
            self._inner.send(message)
            beat.done(flow.OK)


# ---------------------------------------------------------------------------
# Factories: a wrapper when somebody is watching, the original when nobody is
# ---------------------------------------------------------------------------

def tools(access: Any, log: Optional[flow.FlowLog]) -> Any:
    return access if log is None or access is None else WatchedTools(access, log)


def chat(inner: Any, log: Optional[flow.FlowLog], stage: str) -> Any:
    return inner if log is None or inner is None else WatchedChat(inner, log, stage)


def kb(inner: Any, log: Optional[flow.FlowLog]) -> Any:
    return inner if log is None or inner is None else WatchedKb(inner, log)


def source(inner: Any, log: Optional[flow.FlowLog]) -> Any:
    return inner if log is None or inner is None else WatchedSource(inner, log)


def transport(inner: Any, log: Optional[flow.FlowLog]) -> Any:
    return inner if log is None or inner is None else WatchedTransport(inner, log)


# ---------------------------------------------------------------------------
# The detector: a pulse every tick, a beat only when something changed
# ---------------------------------------------------------------------------

class Pulse:
    """The station's latest numbers, kept outside the ring.

    Separating this from the beats is the difference between a picture that stays legible
    for an hour and one that does not. A tick happens every two seconds whether anything
    is wrong or not; emitting a beat each would fill a two-thousand-beat ring in about an
    hour and age out the incident the ring exists for. So a tick REPLACES the pulse, and
    only a tick whose decision changed gets a beat.

    The offset series is the one genuinely continuous thing here, and it is the reason
    this class holds state: an operator watching a fault arrive wants the last few
    minutes of offset against the budget it is graded on, which a snapshot cannot give.
    """

    def __init__(self, log: flow.FlowLog, points: int = SERIES_POINTS) -> None:
        self.log = log
        self.points = points
        self._series: Dict[str, "collections.deque"] = {}
        self._lines = 0
        self._by_kind: Dict[str, int] = {}
        self._last_decision = ""

    # -- one parsed line ---------------------------------------------------
    def event(self, event: Any) -> None:
        """Count it. Deliberately not a beat: a line arrives every few milliseconds."""
        self._lines += 1
        kind = getattr(event.kind, "value", str(event.kind))
        self._by_kind[kind] = self._by_kind.get(kind, 0) + 1

    # -- one evaluation of every rule -------------------------------------
    def tick(self, view: trace.TickView) -> None:
        for process in view.processes:
            if process.median_abs_offset_ns is None:
                continue
            series = self._series.setdefault(
                process.name, collections.deque(maxlen=self.points))
            series.append([round(view.now_mono_s, 3),
                           round(process.median_abs_offset_ns)])
        self.log.set_pulse(self._snapshot(view))
        if view.decision != self._last_decision:
            self._beat(view)
        self._last_decision = view.decision

    def _beat(self, view: trace.TickView) -> None:
        """A beat per CHANGE of decision, which is what an operator is waiting for.

        Not "per emitted document": entering ``held`` and entering ``residue`` produce no
        document and are exactly the two outcomes a reader most needs to be able to see —
        the same reason ``Detector._report_tick`` exists at all.
        """
        tag, reason = trace.verdict(view)
        flow.note(self.log, flow.DETECT, phase=flow.MARK,
                  label=view.decision,
                  grade=view.severity.value if view.severity else "",
                  incident_id=view.incident_id or "",
                  detail={"why": view.why, "signature": view.signature,
                          "record_seq": view.record_seq,
                          "findings": [f.rule for f in view.findings][:8],
                          "blocking": [_code(a) for a in view.blocking][:8],
                          "verdict": tag, "verdict_because": reason})

    def _snapshot(self, view: trace.TickView) -> Dict[str, Any]:
        tag, reason = trace.verdict(view)
        return {
            "stage": flow.DETECT,
            "now_mono_s": round(view.now_mono_s, 3),
            "log_now_mono_s": (None if view.log_now_mono_s is None
                               else round(view.log_now_mono_s, 3)),
            "wall_s": round(time.time(), 3),
            "boot_id": self.log.boot_id,
            "decision": view.decision,
            "why": view.why,
            "verdict": tag,
            "verdict_because": reason,
            "signature": view.signature,
            "incident_id": view.incident_id or "",
            "grade": view.severity.value if view.severity else "",
            "findings": [{"rule": f.rule, "severity": f.severity.value,
                          "process": f.process, "headline": f.headline}
                         for f in view.findings],
            "blocking": [_code(a) for a in view.blocking],
            "abstentions": [_code(a) for a in view.abstentions],
            "lines": self._lines,
            "by_kind": dict(self._by_kind),
            "counts": dict(view.counts),
            "processes": [self._process(p) for p in view.processes],
            "series": {name: list(points) for name, points in self._series.items()},
        }

    @staticmethod
    def _process(p: trace.ProcessView) -> Dict[str, Any]:
        return {"name": p.name, "role": p.role, "locked_now": p.locked_now,
                "ever_locked": p.ever_locked, "servo_state": p.servo_state,
                "median_abs_offset_ns": p.median_abs_offset_ns,
                "budget_ns": p.budget_ns, "gradeable": p.gradeable,
                "samples_in_window": p.samples_in_window,
                "last_delay_ns": p.last_delay_ns, "last_freq_ppb": p.last_freq_ppb,
                "behind_freshest_s": p.behind_freshest_s,
                "last_output_mono_s": p.last_output_mono_s,
                "port_states": list(p.port_states),
                "notices_said": dict(p.notices_said),
                "digest": p.digest()}


def _code(abstention: Any) -> str:
    return getattr(abstention.code, "value", str(abstention.code))


def _tee(existing: Optional[Callable], added: Callable) -> Callable:
    """Both observers, the existing one first, and neither able to silence the other.

    The order matters: the ``-v`` trace is what a person is reading on the terminal, so it
    runs before the visualiser, and a visualiser that throws must not stop it printing.
    """
    if existing is None:
        return added

    def both(*args: Any) -> None:
        try:
            existing(*args)
        finally:
            try:
                added(*args)
            except Exception:                    # noqa: BLE001  # nosec B110 - observability only
                pass
    return both


def detector(det: Any, log: Optional[flow.FlowLog]) -> Any:
    """Attach a pulse to a detector, keeping whatever was already attached.

    Returns the detector it was given either way, so a caller can wrap unconditionally.
    """
    if log is None:
        return det
    pulse = Pulse(log)
    det.on_tick = _tee(det.on_tick, pulse.tick)
    det.on_event = _tee(det.on_event, pulse.event)
    return det


# ---------------------------------------------------------------------------
# The remaining hooks: plain callables, teed onto what the runtimes already take
# ---------------------------------------------------------------------------

# There is deliberately no hook on ``StationRuntime.on_record``. Everything it could say
# is already beaten by the stage that did the work — and the one thing it uniquely knows,
# that the time budget cut a planned measurement, belongs where the cut is made rather
# than in a summary afterwards. ``evidence.collect`` beats both: the width of the plan
# before the fan opens, and a ``not_run`` slot at the moment it is skipped. A page that
# only saw the calls that happened would show a fan of five where eight were intended,
# which is the exact misreading that module's docstring exists to prevent.


def receiver_hooks(log: Optional[flow.FlowLog],
                   on_observation: Optional[Callable] = None,
                   on_bundle: Optional[Callable] = None
                   ) -> Tuple[Optional[Callable], Optional[Callable]]:
    """``ingest``: what the analyst just accepted, per document kind.

    Both hooks are taken because they answer different halves of the same question. The
    observation is what turns a tile on the wall; the bundle is what makes the incident
    analysable. ``Receiver`` fires ``on_observation`` only for a document it had not
    already seen, so a re-delivery is correctly silent here.
    """
    if log is None:
        return on_observation, on_bundle

    def saw_observation(observation: Observation) -> None:
        flow.note(log, flow.INGEST, phase=flow.MARK, status=flow.OK,
                  label=f"observation seq{observation.record_seq}",
                  grade=observation.severity.value,
                  incident_id=observation.incident_id,
                  detail={"because": observation.emitted_because.value,
                          "state": observation.state.value,
                          "station": observation.station,
                          "headline": observation.headline})

    def saw_bundle(bundle: EvidenceBundle) -> None:
        flow.note(log, flow.INGEST, phase=flow.MARK, status=flow.OK,
                  label=f"bundle seq{bundle.observation_seq}",
                  incident_id=bundle.incident_id,
                  detail={"items": len(bundle.items),
                          "produced_by": bundle.produced_by,
                          "counts": dict(bundle.counts)})

    return _tee(on_observation, saw_observation), _tee(on_bundle, saw_bundle)


def report_hook(log: Optional[flow.FlowLog],
                existing: Optional[Callable] = None) -> Optional[Callable]:
    """``AnalystRuntime.on_report``: the report landed and the wall's prose changed."""
    if log is None:
        return existing

    def wrote(report: Report, path: str) -> None:
        flow.note(log, flow.REPORT, phase=flow.MARK, status=flow.OK,
                  label=f"seq{report.observation_seq}",
                  grade=report.analyst_severity.value,
                  incident_id=report.incident_id,
                  detail={"analyst": report.analyst,
                          "detector_severity": report.detector_severity.value,
                          "agrees_with_detector": report.agrees_with_detector,
                          "summary": report.summary[:240],
                          "causes": [c.statement[:120] for c in report.causes][:3],
                          "asked_for": list(report.evidence_requested),
                          "kb_docs": list(report.kb_docs),
                          "kb_dropped": list(report.kb_dropped)})
    return _tee(existing, wrote)


def analyst(inner: Any, log: Optional[flow.FlowLog]) -> Any:
    """Wrap an ``Analyst``'s own dependencies in place, rather than wrapping it.

    ``ModelAnalyst`` holds its chat, its knowledge base and its loopback source as plain
    attributes and reads them per call, so replacing them here gives beats from inside a
    single ``analyse()`` — which is what the picture needs: a reader wants to see
    precedent retrieved, then the model think, then the loopback go out, not one opaque
    span that covers all three. A ``TranscriptAnalyst`` has none of them and is returned
    untouched.
    """
    if log is None or inner is None:
        return inner
    if getattr(inner, "chat", None) is not None:
        inner.chat = chat(inner.chat, log, flow.ANALYSE)
    if getattr(inner, "kb", None) is not None:
        inner.kb = kb(inner.kb, log)
    if getattr(inner, "source", None) is not None:
        inner.source = source(inner.source, log)
    return inner
