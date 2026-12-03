# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""What is happening right now, which no document can answer.

Every other surface in this pipeline reads the store, and the store only changes when a
document LANDS. That leaves the interesting minute invisible: the evidence stage has a
45 s budget, two CPU-served models think for tens of seconds each, and the shipper may
be spooling against a link that is down. For all of that the wall shows one tile that
has not moved, and an operator watching it cannot tell a pipeline that is working from a
pipeline that is wedged.

So this module is a second, lossy channel beside the documents: a ring of small beats
saying which stage is busy, what it was pointed at, and how it came out. Three rules keep
it from becoming a fourth kind of record:

**It never decides anything.** Nothing downstream reads a beat. Delete this file and the
pipeline grades, gathers, ships and reports exactly as before — the same contract
``Detector.on_tick`` already holds for the ``-v`` trace.

**It costs nothing when nobody is watching.** Every wrapper here is a factory that
returns the object it was given, unchanged, when no log is attached. No beat is built and
no wrapper is installed for a station running without a visualiser.

**It is not evidence and may not be cited.** The ring drops its oldest beats under
pressure and is never persisted, so a gap in it means "nobody was looking", not "nothing
happened". ``since()`` therefore reports how many beats a reader missed rather than
quietly closing the hole — a viewer that cannot tell a quiet pipeline from a dropped
buffer will read the first as the second.

One clock, named. Each beat carries the uptime of the box that emitted it together with
that box's ``boot_id``, because the station and the analyst do not share a monotonic
clock and some of the faults under test move CLOCK_REALTIME on purpose. When beats from
one box are merged into another's log, ``absorb`` restamps ``seq`` in arrival order and
keeps the origin's own reading untouched: "the lab learned of these in this order" is
true, while "these happened in this order on one clock" would not be.
"""
from __future__ import annotations

import collections
import contextlib
import itertools
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import (Any, Dict, Iterable, Iterator, List, Mapping, Optional,
                    Tuple)

from . import clock
from .contracts import (EvidenceBundle, Envelope, Observation,
                        Severity)

#: Which half of the pipeline a beat came from. Not cosmetic: the two halves run on
#: different hosts with different clocks, and the page draws them as two lanes.
STATION = "station"
ANALYST = "analyst"
LAB = "lab"

#: A beat is the start of something, its end, or a moment with no duration.
BEGIN = "begin"
END = "end"
MARK = "mark"

#: How a step came out. The first six are exactly ``EvidenceStatus`` so a tool call maps
#: across without a translation table; ``BUSY`` is never emitted — it is what a reader
#: infers from a BEGIN whose END has not arrived, and is named here so the page and the
#: tests agree on the word.
OK = "ok"
EMPTY = "empty"
DENIED = "denied"
TIMEOUT = "timeout"
ERROR = "error"
NOT_RUN = "not_run"
BUSY = "busy"

STATUSES: Tuple[str, ...] = (OK, EMPTY, DENIED, TIMEOUT, ERROR, NOT_RUN, BUSY)

#: Beats kept per log. Enough for a full sweep of nine injected faults (measured at
#: roughly thirty beats per incident) without an unbounded buffer on a station that may
#: run for weeks with nobody connected.
DEFAULT_CAPACITY = 2000


# ---------------------------------------------------------------------------
# The stage vocabulary
# ---------------------------------------------------------------------------
# Codes, not sentences — the same discipline as every other record here. This table is
# the ONLY list of stages: the emitters below name stages from it and ``topology()``
# publishes it, so a stage that beats but is not drawn cannot exist. Adding a stage means
# adding a row, and the page gains a node without being redrawn.
#
# Eight of the rows are boxes and three are the wires between them, and which is which is
# in the table rather than in the page. The split is not cosmetic: shipping a document,
# retrieving precedent and asking the station for one more measurement are all things that
# happen BETWEEN two named places, and a box for each was what made the first version of
# this picture twelve steps long — an operator reading it had to hold half of it in their
# head to find the one stage they were waiting on.

@dataclass(frozen=True)
class Stage:
    """One part of the picture, and what makes it light up."""

    code: str
    side: str
    order: int
    title: str
    #: One line an operator can read without knowing the codebase.
    what: str
    #: Whether this stage emits discrete beats. ``log`` does not: a line arrives every
    #: few milliseconds and a beat each would drown the ring in the one stage that has
    #: nothing to say. It is carried in the pulse instead.
    beats: bool = True
    #: Whether one step here becomes many parallel ones. Only the tools do, and the page
    #: draws them as a fan under their lane rather than a box in it.
    fans_out: bool = False
    #: Drawn as the wire ``(from_code, to_code)`` instead of as a box of its own. An empty
    #: first element means it arrives from outside the pipeline, as precedent does.
    wire: Tuple[str, ...] = ()


STAGES: Tuple[Stage, ...] = (
    # Not a stage of the pipeline: the operator's own fault menu, pressed from the lab.
    # It is on the picture because the question an operator asks first is "did my
    # injection land", and a graph that starts at the log cannot answer it — the fault is
    # already three stages upstream of the first thing the pipeline knows about.
    Stage("fault", LAB, 0,
          "fault", "a case pressed on the station's own perturbation menu, from the lab"),
    Stage("log", STATION, 1,
          "logs", "lines from ptp4l and phc2sys arriving on the station", beats=False),
    Stage("detect", STATION, 2,
          "analyzer", "the rules run on every tick; most ticks emit no document"),
    # The plan used to be a box of its own between the two. It was never a step an
    # operator waits on — it is built in microseconds — and what it uniquely says (how
    # wide the fan was meant to be) belongs to the stage that then runs it.
    Stage("agent", STATION, 3,
          "evidence agent",
          "the measurements this observation justifies, and up to two a small model adds"),
    Stage("tool", STATION, 4,
          "tools", "each measurement, taken on the station under a scope ceiling",
          fans_out=True),
    Stage("ship", STATION, 5,
          "ship", "push to the analyst, or spool when the link is down",
          wire=("tool", "ingest")),
    Stage("ingest", ANALYST, 6,
          "live_receiver",
          "the receiver takes the documents in, and writes the report when it comes back"),
    Stage("kb", ANALYST, 7,
          "precedent", "notes and past cases that match this incident's codes",
          wire=("", "analyst")),
    Stage("analyst", ANALYST, 8,
          "RCA agent", "the model that reads the evidence and writes the report"),
    Stage("loopback", ANALYST, 9,
          "loopback", "one more measurement, asked for by the RCA agent",
          wire=("analyst", "tool")),
    Stage("report", ANALYST, 10,
          "report", "the report lands and the wall's prose changes"),
)
# There is deliberately no ``store`` node. Both halves write to a store, and on each side
# the write is inseparable from the stage that does it: shipping spools before it sends,
# and the receiver's accept IS the analyst's store write. A node for it would light up
# every time without ever being the thing an operator is waiting on.

STAGE_BY_CODE: Mapping[str, Stage] = {s.code: s for s in STAGES}

FAULT = "fault"
LOG = "log"
DETECT = "detect"
AGENT = "agent"
TOOL = "tool"
SHIP = "ship"
INGEST = "ingest"
KB = "kb"
ANALYSE = "analyst"
LOOPBACK = "loopback"
REPORT = "report"


def stages_for(side: str) -> Tuple[Stage, ...]:
    return tuple(s for s in STAGES if s.side == side)


def boxes() -> Tuple[Stage, ...]:
    """The stages drawn as a box. The rest are the wires between them."""
    return tuple(s for s in STAGES if not s.wire)


# ---------------------------------------------------------------------------
# One beat
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FlowEvent:
    """One thing that happened, small enough that a thousand of them are cheap.

    ``grade`` and ``status`` are separate on purpose and the page colours on them
    differently: a status is how a step came out (a tool timed out), a grade is what the
    detector said about the station (MAJOR). The incident wall already draws that
    distinction — tile colour from the detector, prose from the analyst — and a single
    "colour" field here would have collapsed it back.
    """

    seq: int
    side: str
    stage: str
    phase: str = MARK
    label: str = ""
    status: str = ""
    grade: str = ""
    incident_id: str = ""
    #: Ties a BEGIN to its END. Empty on a MARK.
    span: str = ""
    #: The emitting box's seconds since boot — the clock its logs are stamped in.
    mono_s: Optional[float] = None
    #: Whose uptime ``mono_s`` is. Compared, never assumed equal.
    boot_id: str = ""
    #: The emitting box's wall clock, for a human-readable time only. Never used to
    #: order beats from two boxes against each other.
    wall_s: Optional[float] = None
    duration_s: Optional[float] = None
    detail: Mapping[str, Any] = field(default_factory=dict)
    #: Set by ``absorb``: this beat's ``seq`` in the log that first wrote it.
    origin_seq: Optional[int] = None

    def as_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"seq": self.seq, "side": self.side,
                               "stage": self.stage, "phase": self.phase}
        for name in ("label", "status", "grade", "incident_id", "span", "boot_id"):
            value = getattr(self, name)
            if value:
                out[name] = value
        for name in ("mono_s", "wall_s", "duration_s", "origin_seq"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        if self.detail:
            out["detail"] = dict(self.detail)
        return out

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> "FlowEvent":
        """Rebuild a beat that arrived over the wire, ignoring fields we do not know.

        Tolerant by design: a station one version ahead of the lab must not be able to
        stop the picture drawing, since this channel is a convenience and the documents
        are the contract.
        """
        return cls(
            seq=int(raw.get("seq") or 0),
            side=str(raw.get("side") or ""),
            stage=str(raw.get("stage") or ""),
            phase=str(raw.get("phase") or MARK),
            label=str(raw.get("label") or ""),
            status=str(raw.get("status") or ""),
            grade=str(raw.get("grade") or ""),
            incident_id=str(raw.get("incident_id") or ""),
            span=str(raw.get("span") or ""),
            mono_s=_number(raw.get("mono_s")),
            boot_id=str(raw.get("boot_id") or ""),
            wall_s=_number(raw.get("wall_s")),
            duration_s=_number(raw.get("duration_s")),
            detail=dict(raw.get("detail") or {}),
            origin_seq=(int(raw["origin_seq"])
                        if isinstance(raw.get("origin_seq"), (int, float)) else None))


@dataclass(frozen=True)
class Slice:
    """Everything after a reader's cursor, and what it will never see.

    ``missed`` is the count the ring dropped between the reader's cursor and its oldest
    surviving beat. A viewer that silently closed that gap would draw a pipeline that
    skipped a stage.
    """

    events: Tuple[FlowEvent, ...]
    last_seq: int
    missed: int = 0

    def as_json(self) -> Dict[str, Any]:
        return {"events": [e.as_json() for e in self.events],
                "last_seq": self.last_seq, "missed": self.missed}


# ---------------------------------------------------------------------------
# The ring
# ---------------------------------------------------------------------------

class FlowLog:
    """A bounded, thread-safe ring of beats, plus one replaceable pulse.

    The pulse is separate from the ring because the two answer different questions with
    very different cadences. "Which stage is busy" is a handful of beats per incident;
    "what is the offset right now" is a fresh number every tick, of which only the
    latest matters. Emitting the second as beats floods the first — a station ticking
    every two seconds fills a two-thousand-beat ring in an hour with nothing but ticks,
    and the incident that ring exists for ages out.
    """

    def __init__(self, side: str, capacity: int = DEFAULT_CAPACITY,
                 boot_id: Optional[str] = None) -> None:
        self.side = side
        self.boot_id = boot_id or clock.boot_id()
        #: This log's own identity. ``boot_id`` names the kernel and survives a restart of
        #: the process; the seq counter and the span tokens do not. A reader holding a
        #: cursor into this log compares it to tell a new process from the one it read.
        self.instance = secrets.token_hex(6)
        self.capacity = max(1, int(capacity))
        self._events: "collections.deque[FlowEvent]" = collections.deque(
            maxlen=self.capacity)
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._dropped = 0
        self._pulse: Dict[str, Any] = {}
        self._cursors: Dict[str, int] = {}
        self._spans = itertools.count(1)

    # -- writing -----------------------------------------------------------
    def emit(self, stage: str, *, phase: str = MARK, label: str = "",
             status: str = "", grade: str = "", incident_id: str = "",
             span: str = "", duration_s: Optional[float] = None,
             detail: Optional[Mapping[str, Any]] = None,
             side: Optional[str] = None) -> FlowEvent:
        event = FlowEvent(
            seq=0, side=side or self.side, stage=stage, phase=phase, label=label,
            status=status, grade=grade, incident_id=incident_id, span=span,
            mono_s=clock.uptime_s(), boot_id=self.boot_id, wall_s=round(time.time(), 3),
            duration_s=(None if duration_s is None else round(duration_s, 3)),
            detail=dict(detail or {}))
        return self._append(event)

    def _append(self, event: FlowEvent) -> FlowEvent:
        with self._lock:
            if len(self._events) == self.capacity:
                self._dropped += 1
            stamped = _renumber(event, next(self._counter))
            self._events.append(stamped)
            return stamped

    @contextlib.contextmanager
    def span(self, stage: str, label: str = "", *, incident_id: str = "",
             detail: Optional[Mapping[str, Any]] = None) -> Iterator["Span"]:
        """A BEGIN now and an END when the body finishes, however it finishes.

        An exception closes the span as ``error`` and is re-raised: a stage that blew up
        must show as having blown up, and must still blow up.
        """
        token = f"{self.side}-{next(self._spans)}"
        handle = Span(token, stage, label, incident_id, dict(detail or {}))
        self.emit(stage, phase=BEGIN, label=label, incident_id=incident_id,
                  span=token, detail=handle.detail)
        started = time.monotonic()
        try:
            yield handle
        except BaseException as exc:            # noqa: BLE001 - re-raised below
            handle.status = handle.status or ERROR
            handle.detail.setdefault("error", f"{type(exc).__name__}: {exc}"[:200])
            raise
        finally:
            self.emit(handle.stage, phase=END, label=handle.label,
                      status=handle.status or OK, grade=handle.grade,
                      incident_id=handle.incident_id, span=token,
                      duration_s=time.monotonic() - started, detail=handle.detail)

    def set_pulse(self, values: Mapping[str, Any]) -> None:
        """Replace the latest-numbers snapshot. Last writer wins, by design."""
        with self._lock:
            self._pulse = dict(values)

    def absorb(self, events: Iterable[FlowEvent], side: str = "") -> int:
        """Take another box's beats into this log, in the order we learned of them.

        Restamped with local ``seq`` so one reader needs one cursor. The origin's number
        is kept in ``origin_seq`` and its ``mono_s``/``boot_id`` are left alone, so
        nothing here claims the two boxes share a clock.
        """
        taken = 0
        for event in events:
            # Numbering starts at 1, so a zero here is an unnumbered beat rather than the
            # first one. Carrying the zero through would pin the cursor at zero and every
            # poll would take the whole ring again — silently, and forever.
            origin = event.origin_seq or event.seq
            self._append(FlowEvent(**{**_fields(event), "seq": 0,
                                      "origin_seq": origin or None}))
            taken += 1
            if origin and (side or event.side):
                self._cursors[side or event.side] = max(
                    self._cursors.get(side or event.side, 0), origin)
        return taken

    def replay(self, events: Iterable[FlowEvent]) -> int:
        """Take beats as this log's OWN, keeping their stamps and renumbering them here.

        ``absorb`` is for another box's beats: it records where each came from, because a
        cursor into that box is built out of those numbers. This is for beats that belong
        to this side but were not written now — a fixture playing a scripted incident, a
        log rebuilt from documents — so a reader polling this log sees them exactly as if
        they had been emitted here, and can page through them with one cursor.
        """
        taken = 0
        for event in events:
            self._append(FlowEvent(**{**_fields(event), "seq": 0, "origin_seq": None}))
            taken += 1
        return taken

    def cursor_for(self, side: str) -> int:
        """The newest origin seq absorbed from that side, so the next poll asks after it."""
        with self._lock:
            return self._cursors.get(side, 0)

    def forget_cursor(self, side: str) -> None:
        """Read that side from its first beat again: its process restarted, and so did
        its numbers."""
        with self._lock:
            self._cursors.pop(side, None)

    def open_spans(self, side: str) -> List[FlowEvent]:
        """That side's BEGINs held here with no END after them, oldest first.

        Exact for what the ring holds: it drops the oldest beat first, so an END is never
        gone while its BEGIN is still here.
        """
        with self._lock:
            held: Dict[str, FlowEvent] = {}
            for event in self._events:
                if event.side != side or not event.span:
                    continue
                if event.phase == BEGIN:
                    held[event.span] = event
                elif event.phase == END:
                    held.pop(event.span, None)
            return list(held.values())

    # -- reading -----------------------------------------------------------
    def since(self, seq: int = 0) -> Slice:
        with self._lock:
            events = tuple(e for e in self._events if e.seq > seq)
            last = self._events[-1].seq if self._events else 0
            oldest = self._events[0].seq if self._events else 0
            missed = max(0, oldest - seq - 1) if (oldest and seq < oldest - 1) else 0
        return Slice(events, max(last, seq), missed)

    def pulse(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._pulse)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {"held": len(self._events), "capacity": self.capacity,
                    "dropped": self._dropped,
                    "last_seq": self._events[-1].seq if self._events else 0}

    def state(self, seq: int = 0) -> Dict[str, Any]:
        """Everything a viewer needs in one reply: new beats, the pulse, the counters."""
        out = self.since(seq).as_json()
        out["pulse"] = self.pulse()
        out["counts"] = self.counts()
        out["side"] = self.side
        out["boot_id"] = self.boot_id
        out["instance"] = self.instance
        return out


@dataclass
class Span:
    """The mutable handle a ``span`` body uses to say how it went."""

    token: str
    stage: str
    label: str
    incident_id: str
    detail: Dict[str, Any]
    status: str = ""
    grade: str = ""

    def note(self, **values: Any) -> "Span":
        self.detail.update(values)
        return self

    def done(self, status: str = OK, **values: Any) -> "Span":
        self.status = status
        self.detail.update(values)
        return self


def _fields(event: FlowEvent) -> Dict[str, Any]:
    return {"seq": event.seq, "side": event.side, "stage": event.stage,
            "phase": event.phase, "label": event.label, "status": event.status,
            "grade": event.grade, "incident_id": event.incident_id,
            "span": event.span, "mono_s": event.mono_s, "boot_id": event.boot_id,
            "wall_s": event.wall_s, "duration_s": event.duration_s,
            "detail": dict(event.detail), "origin_seq": event.origin_seq}


def _renumber(event: FlowEvent, seq: int) -> FlowEvent:
    return FlowEvent(**{**_fields(event), "seq": seq})


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) else None


def note(log: Optional[FlowLog], stage: str, **kwargs: Any) -> None:
    """Emit a beat if anybody is watching, and never let that be what breaks a stage.

    Fail-open for the same reason the evidence agent and the knowledge base are: this is
    a convenience channel, and a pipeline that stopped shipping because a viewer's ring
    misbehaved would be a worse failure than no picture.
    """
    if log is None:
        return
    try:
        log.emit(stage, **kwargs)
    except Exception:                            # noqa: BLE001  # nosec B110 - observability only
        pass


@contextlib.contextmanager
def span(log: Optional[FlowLog], stage: str, label: str = "", *,
         incident_id: str = "", detail: Optional[Mapping[str, Any]] = None
         ) -> Iterator[Optional[Span]]:
    """``FlowLog.span`` when somebody is watching, a no-op when nobody is."""
    if log is None:
        yield None
        return
    with log.span(stage, label, incident_id=incident_id, detail=detail) as handle:
        yield handle


# ---------------------------------------------------------------------------
# The picture, described by the code that emits into it
# ---------------------------------------------------------------------------

def topology(tools: Optional[Mapping[str, Any]] = None,
             profile: Optional[Any] = None) -> Dict[str, Any]:
    """What the page draws, derived rather than drawn.

    The node list is ``STAGES``; the fan under the tools is the tool registry the station
    actually granted; the daemons are the ones the profile declares. Hand-drawing any of
    the three is how a diagram ends up describing a pipeline that no longer exists.
    """
    out: Dict[str, Any] = {
        "sides": [
            # The lab first, and named as not being the pipeline: everything on its lane
            # was done BY the viewer, and reading it as something the pipeline observed is
            # the one misreading this channel can cause.
            {"code": LAB, "title": "lab",
             "what": "what the viewer did: a case pressed on the station's own menu"},
            {"code": STATION, "title": "station",
             "what": "on the box with the fault: detect, measure, ship"},
            {"code": ANALYST, "title": "analyst / SMO",
             "what": "off the box: precedent, a report, the wall"},
        ],
        "stages": [{"code": s.code, "side": s.side, "order": s.order,
                    "title": s.title, "what": s.what, "beats": s.beats,
                    "fans_out": s.fans_out, "wire": list(s.wire)} for s in STAGES],
        "statuses": list(STATUSES),
        "grades": [s.value for s in Severity],
    }
    if tools:
        out["tools"] = [{"name": name,
                         "purpose": getattr(spec, "purpose", ""),
                         "max_seconds": getattr(spec, "max_seconds", None)}
                        for name, spec in sorted(tools.items())]
    if profile is not None:
        out["profile"] = {
            "log_type": getattr(profile, "log_type", ""),
            "processes": [getattr(p, "name", str(p))
                          for p in getattr(profile, "processes", ())],
        }
    return out


# ---------------------------------------------------------------------------
# The same picture for an incident that is already over
# ---------------------------------------------------------------------------

def from_envelope(envelope: Envelope, incident_id: str = "") -> List[FlowEvent]:
    """Rebuild one incident's flow from its documents, for a viewer that arrived late.

    Document order, not one clock. The station-side documents carry the station's own
    uptime and are placed on it; a report's ``generated_mono_s`` was read on the
    ANALYST's clock and is left off the axis, carried in ``detail`` instead. Putting the
    two on one line would be inventing a shared timebase between two hosts, one of which
    is having its clock deliberately moved in half the faults this lab injects.
    """
    out: List[FlowEvent] = []
    seq = itertools.count(1)

    def add(stage: str, side: str, **kwargs: Any) -> None:
        out.append(FlowEvent(seq=next(seq), side=side, stage=stage,
                             incident_id=incident_id or _incident_of(envelope),
                             **kwargs))

    for observation in envelope.observations:
        add(DETECT, STATION, phase=MARK,
            label=f"{observation.emitted_because.value} seq{observation.record_seq}",
            grade=observation.severity.value,
            mono_s=observation.scope.window_to_mono_s,
            boot_id=observation.scope.boot_id,
            detail={"headline": observation.headline,
                    "state": observation.state.value,
                    "findings": len(observation.findings),
                    "signature": observation.signature})
        for bundle in envelope.bundles_for(observation.record_seq):
            _bundle_beats(bundle, observation, add)

    for report in envelope.reports:
        if report.kb_docs or report.kb_dropped:
            add(KB, ANALYST, phase=MARK, label=f"seq{report.observation_seq}",
                status=OK if report.kb_docs else EMPTY,
                detail={"given": list(report.kb_docs),
                        "dropped_by_budget": list(report.kb_dropped)})
        if report.evidence_requested:
            add(LOOPBACK, ANALYST, phase=MARK, label=f"seq{report.observation_seq}",
                status=OK, detail={"asked": list(report.evidence_requested)})
        add(REPORT, ANALYST, phase=MARK,
            label=f"seq{report.observation_seq}", grade=report.analyst_severity.value,
            detail={"analyst": report.analyst,
                    "agrees_with_detector": report.agrees_with_detector,
                    "causes": len(report.causes),
                    # The analyst's own uptime reading, kept as a fact about that host
                    # rather than as a position on the station's axis.
                    "generated_mono_s": report.generated_mono_s})
    return out


def _bundle_beats(bundle: EvidenceBundle, observation: Observation, add: Any) -> None:
    planned = bundle.counts.get("planned", len(bundle.items))
    add(AGENT, STATION, phase=MARK, label=f"plan seq{bundle.observation_seq}",
        mono_s=observation.scope.window_to_mono_s, boot_id=observation.scope.boot_id,
        detail={"planned": planned, "produced_by": bundle.produced_by})
    if bundle.agent:
        add(AGENT, STATION, phase=MARK, label=bundle.agent.split(":")[0],
            detail={"note": bundle.agent})
    for item in bundle.items:
        add(TOOL, STATION, phase=END, label=item.tool, status=item.status.value,
            mono_s=item.started_mono_s, boot_id=observation.scope.boot_id,
            duration_s=item.duration_s,
            detail={"reason": item.reason, "requested_by": item.requested_by,
                    "args": dict(item.args), "summary": item.summary[:200],
                    "open_at_capture": item.incident_open_at_capture})


def _incident_of(envelope: Envelope) -> str:
    latest = envelope.latest
    return latest.incident_id if latest is not None else ""
