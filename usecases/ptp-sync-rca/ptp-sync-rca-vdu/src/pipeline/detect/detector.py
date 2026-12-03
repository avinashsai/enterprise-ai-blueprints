# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The detector: lines in, observations out, one incident at a time.

The hard part of this stage is not deciding that something is wrong — the rules do
that — it is deciding when to SAY so. A detector that reports every tick produces an
alarm storm and trains everyone downstream to ignore it; a detector that reports once
never says the fault got worse or went away. So the contract here is:

    an observation exists when the finding set CHANGES

opened, changed, escalated, closed. Same incident id throughout, one increasing
sequence number, each record naming the one it replaces. That is what lets the
receiver merge instead of accumulate, and it is a decision only this stage can make:
nothing downstream knows whether this is the same fault as thirty seconds ago.

WHAT COUNTS AS THE SAME INCIDENT. Any overlap. While at least one finding is still
true the incident continues, even if its shape changes — a reference loss that becomes
a stale daemon that becomes a lock loss is one event and reporting it as three would
lose the sequence, which is the most diagnostic thing about it. The cost is that the
incident's onset is the earliest of its findings, so a report about a LATER symptom
must cite that finding's own ``since_mono_s`` rather than the incident's onset. Both
numbers are in the record for exactly that reason.

WITH ONE EXCEPTION, AND IT WAS MEASURED. "While any finding is true" also holds an
incident open on its own tail: fixing a fault means restarting a daemon, a restart is
itself a WARNING, and it stays true until it ages out of a 120 s window. In a sweep of
eight injected faults that kept one incident open across three of them — the second and
third fault were filed under the first one's onset and headline, and nothing downstream
could tell that three things had happened. So an incident that rose above WARNING is
closed once nothing above WARNING has been true for ``RESIDUE_HOLD_TICKS`` ticks: the
tail is named in the closing record, still flagged true, and then suppressed for one
window so it cannot immediately open a WARNING incident of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence,
                    Tuple)

from .. import clock
from ..contracts import (Abstention, Attestation, Emit, EvidenceLine, Finding,
                         IncidentState, LineShape, Observation, Scope, ServoState,
                         Severity, Timebase, incident_id_for, schema_hash, signature_for,
                         worst)
from ..guide import guide_sha
from . import trace
from .profile import Profile
from .ptp_log import Event, EventKind, Parser
from .rules import BLOCKING, RawFinding, evaluate
from .vocab import choose, rank_of, refold
from .window import UNKNOWN_DEVICE_PER_SECTION, Stream, median

DETECTOR = "np-detect/1.0"

#: How many undeclared devices one question names, freshest first. Three because a station
#: with a reverted fault behind it carries the ports of BOTH configurations plus the one in
#: hand, and because each name now costs a quoted line in the ledger as well as its phrase.
STRAYS_NAMED = 3


@dataclass
class _Incident:
    """What is known about one incident, including what is no longer true.

    The history matters because of who reads the last record. An incident is reported
    while it changes and closed when it stops; the record an engineer opens first is the
    newest one, which is the CLOSED one — and a closed record built only from the last
    tick's findings says "recovered" about a station that is now fine and says nothing
    about the four minutes that were not. ``worst_by_key`` and ``peak`` are that history:
    every finding this incident ever carried, kept at its worst, so the closing record
    can state what happened rather than only that it stopped.
    """

    incident_id: str
    onset_mono_s: float
    signature: str
    severity: Severity
    shape: Tuple[str, ...] = ()
    seq: int = 0
    last_record: Optional[str] = None
    findings: Dict[str, RawFinding] = field(default_factory=dict)
    #: rule@process -> (the worst sighting of it, how long it had been true then).
    #:
    #: "Worst" is the highest severity, and among equal severities the sighting that had
    #: been true the LONGEST when it was reported. A finding is re-measured every time
    #: the incident changes shape and its numbers move with the window, so the choice
    #: matters: the first critical sighting of this station's reference loss had one
    #: announce timeout in it, and the last had fifteen and a master that was already
    #: back. The longest-standing one had eighteen, no master, and the daemon following
    #: its own clock — the only one of the three that describes the outage.
    #:
    #: The sighting is kept WHOLE. Splicing an earlier onset into a later measurement
    #: produced a restart finding dated 215 s before the restart its own fields named.
    worst_by_key: Dict[str, Tuple[RawFinding, float]] = field(default_factory=dict)
    #: The last moment any finding was true — where the fault ended, as opposed to where
    #: the incident was closed. They differ by however long the last finding took to age
    #: out of the window, and calling that difference part of the outage overstates it.
    last_true_mono_s: Optional[float] = None
    peak: Severity = Severity.INFO
    #: The record that carried the peak: the one whose evidence describes the fault.
    peak_seq: int = 0
    #: When nothing above WARNING was true any more, and for how many ticks running. An
    #: incident continues while ANY finding is true, and after a fault is fixed one mild
    #: finding usually stays true for the rest of the window — the restart that fixed it
    #: is itself a ``daemon_restarted``. Waiting for that to age out held one incident
    #: open across two later faults and filed both under the first one's onset, so the
    #: mild tail is timed here and the incident is closed on it. Reset the moment
    #: anything above WARNING is true again, which is what keeps a flapping fault one
    #: incident instead of a series of them.
    mild_since_mono_s: Optional[float] = None
    mild_ticks: int = 0
    #: (process, shape) -> the most departed sighting of that line shape while this
    #: incident ran. The same argument as ``worst_by_key`` one field up, for the material
    #: rather than the grades: a closing record's window holds a recovered station, so the
    #: digest taken at the close is an account of what the daemons say when nothing is
    #: wrong. The flood of ``Waiting for ptp4l...`` that WAS the fault is four minutes in
    #: the past by then, and the closing record is the one an operator opens.
    wrote_by_shape: Dict[Tuple[str, str], LineShape] = field(default_factory=dict)
    #: What was still true when this incident was closed on its tail. Mild by
    #: construction, and named in the closing record: "all clear" about a station with a
    #: warning standing is the kind of sentence that costs a reader their trust.
    residue: Tuple[RawFinding, ...] = ()
    #: The findings this incident inherited from the previous one's tail, which belong in
    #: it but may not DATE it — for the incident's whole life and not only its opening
    #: record. The exclusion used to hold once: an m07 incident in the 2026-09-11 feed
    #: opened at 176632.953 with the offset breach that started it, and on the next
    #: escalation its onset moved BACK to 176532.482, the inherited warning's own onset, so
    #: the record then said the breach happened 103.5 s after the incident began and the
    #: reports went looking for what happened first. It was the tail: negative path delays
    #: from the previous case, none of them in the newest third of the window.
    not_dating: Tuple[str, ...] = ()
    #: The newest stamp on the clock this incident was measured on, when a line on ANOTHER
    #: clock arrived while it was open. It is closed there and it did not recover there:
    #: see ``Detector._new_segment``.
    cut_mono_s: Optional[float] = None


#: How many ever-true findings a closing record may restate. The closing record is the
#: one a human reads first, and it is also a prompt somebody pays for: six is more than
#: any incident measured here has produced and still bounded.
CLOSING_FINDINGS = 6

#: How many consecutive ticks with nothing above WARNING true before an incident is
#: closed on its mild tail. Ticks rather than seconds because that is the clock this
#: stage actually runs on, and three of them because one is a gap in a servo's output
#: and two is a fault that flapped — at the 5 s tick of this profile it is 15 s, against
#: the 120 s a mild finding needs to age out of the window on its own.
RESIDUE_HOLD_TICKS = 3

#: How many "I am waiting" lines a daemon has to write before the wait is worth a question
#: beside its source's own measurements. One is a daemon starting up and two is one that
#: restarted; a third says the wait outlived any settling that would explain it.
_WAITING_REPEATS = 3

#: And for how long both were true at once: the source producing graded samples, this
#: daemon still saying it waits. A daemon that starts beside a locked source connects in a
#: second or two and prints the wait once a second while it does, and a daemon waiting for a
#: source that only just locked has not had its chance yet — so the count alone makes both
#: of those read as the fault. Half a minute of overlap, a quarter of the default window, is
#: a wait that nothing about starting up accounts for.
_WAITING_SPAN_S = 30.0

#: How much of the daemon's own line the question carries. Enough for the words it chose
#: and the name it used, short enough that a question stays one sentence long.
_QUOTED_LINE = 120


class _Wait(NamedTuple):
    """One daemon's unanswered wait, as the gate found it and before it is worded.

    ``line`` is the daemon's own freshest "I am waiting" line, kept verbatim because it is
    both what the question quotes and what the ledger numbers, and those two have to be the
    same string for the ref to point at the sentence's own evidence.

    ``sources`` is what the record measures of the thing being waited for, one row per
    source, as ``(daemon, graded samples, median |offset| ns, seconds of overlap)``.
    """

    process: str
    line: str
    waits: int
    lines: int
    sources: Tuple[Tuple[str, int, float, float], ...]


def _quote(line: str) -> str:
    """One of the daemon's own lines, inside a question, on one line and bounded."""
    text = " ".join(line.split())
    if len(text) > _QUOTED_LINE:
        text = text[:_QUOTED_LINE - 1].rstrip() + "…"
    return f"\"{text}\""


def _describe(shape: Tuple[str, ...]) -> str:
    """A shape as one readable phrase, for a watcher rather than for a comparison."""
    return ", ".join(shape) or "nothing"


def _shape(findings, blocking, asked: Tuple[str, ...] = ()) -> Tuple[str, ...]:
    """What has to change before this incident is worth speaking about again.

    The signature deliberately has no magnitudes in it, so that two stations with the
    same fault retrieve the same past cases. That makes it too coarse to decide when to
    re-report: a reference loss whose port then leaves SLAVE keeps the same signature
    while the finding underneath it escalates from MAJOR to CRITICAL, and keying the
    emit on the signature alone hid exactly that transition.

    Magnitudes are still excluded. A number that drifts every second (seconds silent,
    cycles missed) would turn this into a timer, which is the alarm storm this whole
    stage exists to avoid — so the fields in a record are true as of its
    ``last_change_mono_s``, and a reader who needs them fresher asks the store.

    A question the station's own measurements raise is part of the shape, by its subject
    and not its wording: the rules that are true can sit unchanged for the length of an
    incident while something the record can state about it becomes true halfway through,
    and on a held tick nothing is written. The canonical fixture for this — a daemon
    waiting for a source that is serving — changed no rule after its second record, so
    the one sentence that localised the fault was computed on every tick for four minutes
    and reached no document at all. Keyed by subject because that flips at most twice: on
    when the question becomes answerable, off when it stops being true.
    """
    parts = [f"{f.rule}@{f.process}:{f.severity.value}" for f in findings]
    parts += [f"abstain:{a.code.value}@{a.subject}" for a in blocking]
    parts += list(asked)
    return tuple(sorted(parts))


class Detector:
    """Stateful, single-station, single-threaded. One instance per log stream."""

    def __init__(self, profile: Profile, boot_id: Optional[str] = None,
                 live: bool = False) -> None:
        self.profile = profile
        self.stream = Stream(profile)
        self.parser = Parser(profile.config_patterns)
        self.boot_id = boot_id or clock.boot_id()
        #: Whether ``now`` in a tick is a real clock reading. A live tail says yes and
        #: gains the rule that notices a station going silent; a replay says no,
        #: because in a replay that rule would only ever report the end of the file.
        self.live = live
        #: Optional observers, for somebody watching the detector rather than reading
        #: its records. Nothing downstream may depend on them: they are told what
        #: happened, they cannot change it, and when they are absent this class does
        #: exactly the work it did before they existed.
        self.on_tick: Optional[Callable[[trace.TickView], None]] = None
        self.on_event: Optional[Callable[[Event], None]] = None
        self._open: Optional[_Incident] = None
        self._next_tick: Optional[float] = None
        #: When an incident was last closed on its tail, and which findings that tail
        #: was. While this stands, a tick where NOTHING is worse than a warning opens no
        #: incident: what is true is the tail of one that has just been reported and
        #: closed, and re-opening on it is the alarm storm this stage exists to avoid —
        #: measured, as "closed, opened, closed" three ticks apart on one restart.
        #:
        #: It is not keyed on the tail's own rules, because a tail does not stay the same
        #: shape while it ages out: the delay step that was true at the close is still
        #: true two ticks later beside a restart, and keying on the rule set let exactly
        #: that pair open a second incident. Anything above WARNING opens immediately,
        #: which is what keeps this from hiding a fault; and the hold ends at the first
        #: clean tick, or after one window, whichever comes first.
        self._tail_closed_at: Optional[float] = None
        self._tail_keys: Tuple[str, ...] = ()
        #: How many times the log's clock went back. See ``_new_segment``.
        self.segments = 0
        #: Records a segment boundary produced between ticks, handed out by the next tick.
        self._pending: List[Observation] = []

    # -- input -------------------------------------------------------------
    def feed(self, line: str) -> None:
        event = self.parser.parse(line)
        if self.on_event is not None:
            self.on_event(event)
        latest = self.stream.latest_mono_s
        if (event.mono_s is not None and latest is not None
                and latest - event.mono_s > self.profile.detector.window_s):
            self._new_segment(latest)
        self.stream.observe(event)

    def _new_segment(self, ended: float) -> None:
        """A line far below the newest stamp is on another clock: start again on it.

        The stamps are seconds since boot, so a file that spans a reboot — a pod log kept
        across node restarts, a journal read with ``--from-start``, a directory of rotated
        logs — goes back to a few seconds at every boot. Read as one timeline, the new
        boot's lines were "two hours ago": every window trimmed them the moment they
        arrived, the station read as silent while it was writing, and the first boot's
        incident stayed open across the second. Nothing a window holds is comparable across
        that line, so nothing crosses it but the printed configuration — see
        ``Stream.carry_config``.

        "Far" is one window: a line older than that could not be graded beside the newest
        one anyway, and a merged feed whose files are a few seconds out of step with each
        other is not a new clock.

        An incident still open at the boundary is evaluated one last time on the old clock
        and closed there, with what was still true named as still true. It is NOT
        recovered — nobody saw it end — so its record carries no recovery time.
        """
        if self._open is not None:
            record = self.tick(ended)
            if record is not None:
                self._pending.append(record)
        if self._open is not None:
            findings, abstentions = evaluate(ended, self.profile, self.stream,
                                             live=self.live)
            self._open.cut_mono_s = ended
            self._pending.append(self._close(ended, abstentions,
                                             residue=tuple(findings)))
        old = self.stream
        self.stream = Stream(self.profile)
        self.stream.carry_config(old)
        self._next_tick = None
        self._tail_closed_at, self._tail_keys = None, ()
        self.segments += 1

    def seed_config(self, lines: Iterable[str]) -> int:
        """Take the daemons' PRINTED configuration out of a log without replaying it.

        linuxptp prints its configuration once, as it starts. A station that joins a log
        already in progress — the normal case for a live tail, and the only case for a
        merged feed that begins empty — never sees those lines, so ``reported_config``
        stays empty and every tool that needs the domain asks in 0. In domain 0 a daemon
        configured for 24 ignores the request, ``pmc`` exits 0 having answered nothing,
        and the bundle reports "nothing answered" — which reads like a dead master
        rather than a question asked in the wrong domain. That is what this prevents.

        ONLY configuration is taken. No line is counted, no sample enters a window, no
        clock moves and nothing is graded: the seed answers "what did this daemon say it
        was configured to do", never "what was happening at the time". Feeding these
        lines normally would replay an old fault as current, which is the opposite of
        what a station joining a running log wants.
        """
        seeded = 0
        for line in lines:
            event = self.parser.parse(line)
            if (event.kind is EventKind.CONFIG
                    and self.stream.adopt_config(event, seeding=True)):
                seeded += 1
        return seeded

    def feed_all(self, lines: Iterable[str]) -> List[Observation]:
        """Feed lines and tick on the log's own clock, which is what live mode does.

        Ticking on log time rather than wall time is what makes a replay and a live
        tail produce the same records: the rules ask "how long has it been silent",
        and during a replay the only clock that can answer is the log's.
        """
        out: List[Observation] = []
        for line in lines:
            self.feed(line)
            if self._pending:
                out.extend(self._pending)
                self._pending.clear()
            now = self.stream.latest_mono_s
            if now is None:
                continue
            if self._next_tick is None:
                self._next_tick = now
            while now >= self._next_tick:
                record = self.tick(self._next_tick)
                if record is not None:
                    out.append(record)
                self._next_tick += self.profile.detector.tick_s
        return out

    def finish(self) -> Optional[Observation]:
        """One last evaluation at the newest line, for input that ended.

        The tick loop only fires on tick boundaries, so a fault in the last few
        seconds of a file would otherwise never be evaluated. This does NOT advance
        the clock past the end of the input: a file that ended is not a station that
        went quiet, and pretending otherwise fabricated a stalled daemon in every
        scenario the first time this was tried. Live callers keep ticking instead.
        """
        latest = self.stream.latest_mono_s
        return self.tick(0.0 if latest is None else latest)

    # -- output ------------------------------------------------------------
    @property
    def incident_open(self) -> bool:
        """Whether an incident is open now — what a healthy-state measurement waits out."""
        return self._open is not None

    def tick(self, now: float) -> Optional[Observation]:
        """Evaluate the rules; emit only if what we would say has changed.

        The decision and the record are separated because four of the five outcomes
        produce no document, and two of those — holding an unchanged incident, and
        grading a healthy station — are the ones an operator most needs to be able to
        see. They are handed to ``on_tick`` and are not otherwise observable.

        A record a segment boundary produced since the last tick is handed out first, and
        this tick's evaluation waits for the next one: see ``_new_segment``.
        """
        if self._pending:
            return self._pending.pop(0)
        self.stream.trim(now)
        findings, abstentions = evaluate(now, self.profile, self.stream,
                                        live=self.live)
        blocking = [a for a in abstentions if a.code in BLOCKING]
        signature = signature_for(findings, blocking)
        record, decision, why = self._decide(now, findings, abstentions, blocking,
                                             signature)
        if self.on_tick is not None:
            self._report_tick(now, findings, abstentions, blocking, signature,
                              record, decision, why)
        return record

    def _report_tick(self, now: float, findings, abstentions, blocking,
                     signature: str, record: Optional[Observation], decision: str,
                     why: str) -> None:
        """Hand the observer one tick, including the incident it was held against."""
        open_now = self._open
        view = trace.build(
            now, self.profile, self.stream, findings, abstentions, blocking,
            signature, decision, why, live=self.live,
            incident_id=(record.incident_id if record is not None
                         else open_now.incident_id if open_now else None),
            record_seq=record.record_seq if record is not None else None,
            severity=record.severity if record is not None else None)
        self.on_tick(view)

    def _decide(self, now: float, findings: List[RawFinding],
                abstentions: List[Abstention], blocking: List[Abstention],
                signature: str) -> Tuple[Optional[Observation], str, str]:
        self._age_tail(now, findings, blocking)
        if not findings and not blocking:
            if self._open is None:
                return None, trace.QUIET, ""
            closing = self._open
            record = self._close(now, abstentions)
            return (record, Emit.CLOSED.value,
                    f"{len(closing.findings)} finding(s) no longer true")

        mild = not blocking and all(f.severity.rank <= Severity.WARNING.rank
                                    for f in findings)
        if self._open is not None:
            record, why = self._maybe_close_on_tail(now, findings, abstentions, mild)
            if record is not None:
                return record, Emit.CLOSED.value, why
        elif mild and findings and self._tail_closed_at is not None:
            names = ", ".join(sorted({self._key(f) for f in findings}))
            return (None, trace.RESIDUE,
                    f"{names} still true, nothing above warning, and an incident was "
                    f"closed on its tail {now - self._tail_closed_at:.0f} s ago")

        if findings:
            severity = worst(f.severity for f in findings)
            onset = min(f.since_mono_s for f in findings)
        else:
            # Nothing was gradeable. MAJOR rather than CRITICAL: the station may well
            # be fine, and what is certainly broken is our ability to see it. The
            # code in the record says which, and the report will say it plainly.
            severity = Severity.MAJOR
            onset = self.stream.first_mono_s if self.stream.first_mono_s is not None \
                else now

        shape = _shape(findings, blocking,
                       tuple(f"waiting:{w.process}" for w in self._waits(now))
                       + tuple(f"instances:{p}" for p, _ in self._instances()))
        if self._open is None:
            # A finding carried over from a closed incident's tail belongs in this
            # incident — it is true, and it is part of the picture — but it does not DATE
            # it. Letting it did: the domain change injected at 177259 opened an incident
            # dated 177181, because a delay step left over from the previous case's revert
            # was the earliest finding in it, and every window and report went with it.
            inherited = tuple(sorted({self._key(f) for f in findings
                                      if self._key(f) in self._tail_keys}))
            fresh = [f for f in findings if self._key(f) not in inherited]
            if fresh:
                onset = min(f.since_mono_s for f in fresh)
            self._tail_closed_at, self._tail_keys = None, ()
            # The segment is part of the identity: two boots in one file restart the clock,
            # and the same fault at the same uptime after each would otherwise be one id.
            boot = self.boot_id if not self.segments else f"{self.boot_id}/{self.segments}"
            self._open = _Incident(
                incident_id=incident_id_for(self.profile.station, boot,
                                            signature, onset),
                onset_mono_s=onset, signature=signature, severity=severity,
                shape=shape, not_dating=inherited)
            record = self._emit(now, Emit.OPENED, findings, abstentions, signature,
                                severity, shape)
            return record, Emit.OPENED.value, _describe(shape)

        incident = self._open
        if shape == incident.shape:
            # Nothing is written, but the history still moves. A held tick is where a fault
            # spends most of its life — one record at the start of a four-minute outage and
            # nothing until it changes — so skipping this left the closing record quoting
            # the sighting from the first seconds, and dated the recovery from the last
            # WRITTEN record instead of the last tick the finding was true.
            self._remember(now, findings)
            return (None, trace.HELD,
                    f"same shape as {incident.last_record}: {_describe(shape)}")

        why = Emit.ESCALATED if severity.rank > incident.severity.rank else Emit.CHANGED
        was = incident.shape
        # An incident can only be re-dated earlier by a finding that is allowed to date it.
        # A NEW symptom whose condition started before the incident was noticed is exactly
        # that — the record should say the reference was lost before anything else moved —
        # but a finding inherited from the previous incident's tail is not, and moving the
        # onset onto it makes every ``after_onset_s`` in the record measure from an event
        # this incident is not about.
        dating = [f.since_mono_s for f in findings
                  if self._key(f) not in incident.not_dating]
        if dating:
            incident.onset_mono_s = min(incident.onset_mono_s, min(dating))
        record = self._emit(now, why, findings, abstentions, signature, severity,
                            shape)
        return record, why.value, f"{_describe(was)} -> {_describe(shape)}"

    def _age_tail(self, now: float, findings: List[RawFinding],
                  blocking: List[Abstention]) -> None:
        """Stop treating mild findings as a closed incident's tail.

        Two ways out, and they are the two ways this hold could otherwise hide something
        real: a clean tick (the tail is gone, so anything mild after it is its own event),
        or one window elapsed — by then nothing the closed incident was measured on is
        still in the window, so whatever is true stands on its own evidence.
        """
        if self._tail_closed_at is None:
            return
        if ((not findings and not blocking)
                or now - self._tail_closed_at > self.profile.detector.window_s):
            self._tail_closed_at, self._tail_keys = None, ()

    def _maybe_close_on_tail(self, now: float, findings: List[RawFinding],
                             abstentions: List[Abstention], mild: bool
                             ) -> Tuple[Optional[Observation], str]:
        """Close an incident that has come down to a mild tail, once the tail holds.

        Only for an incident that was worse than a warning: one that never rose above
        WARNING is still being reported for the first time, and closing it on the tick it
        opened would report every mild fault as already over.
        """
        incident = self._open
        assert incident is not None
        if not (mild and incident.peak.rank > Severity.WARNING.rank):
            incident.mild_since_mono_s, incident.mild_ticks = None, 0
            return None, ""
        if incident.mild_since_mono_s is None:
            incident.mild_since_mono_s = now
        incident.mild_ticks += 1
        if incident.mild_ticks < RESIDUE_HOLD_TICKS:
            return None, ""
        held = now - incident.mild_since_mono_s
        record = self._close(now, abstentions, residue=tuple(findings))
        self._tail_closed_at = now
        self._tail_keys = tuple(sorted({self._key(f) for f in findings}))
        names = ", ".join(self._tail_keys)
        return record, (f"nothing above warning for {held:.0f} s; closed with "
                        f"{names} still true and ageing out")

    def _close(self, now: float, abstentions: List[Abstention],
               residue: Tuple[RawFinding, ...] = ()) -> Observation:
        """The last word on an incident: what cleared, and when.

        Emitted even though there is nothing wrong any more, because the alternative
        is a receiver holding an open incident forever and an analyst reading a stale
        report as current. Recovery is a finding about the station too.
        """
        incident = self._open
        assert incident is not None
        incident.residue = residue
        # Everything that was ever true, worst first — not the subset that happened to
        # be true at the last tick. Those are different sets whenever a fault changes
        # shape as it clears, which is the normal way a fault clears: the daemon that
        # never locked locks, and one tick later the only finding left is the mild one.
        history = sorted((f for f, _ in incident.worst_by_key.values()),
                         key=lambda f: (-f.severity.rank, f.since_mono_s))
        # A rule in the tail keeps its worst sighting too, and only if that sighting was
        # worse than the tail: "restarted and has not locked" (MAJOR, over) and
        # "restarted 40 s ago, locked since" (WARNING, still true) are two measurements
        # of one restart, and the closing record needs both — the first is what happened,
        # the second is why this record exists while something is still true. Where the
        # worst sighting IS the tail, one row says it once.
        mildest = {self._key(f): f.severity.rank for f in residue}
        history = [f for f in history
                   if mildest.get(self._key(f), -1) < f.severity.rank]
        cleared = (*history[:CLOSING_FINDINGS], *residue)
        # The material the same way: what the daemons wrote at its most departed from
        # normal while this incident ran, not what they are writing now that it is over.
        wrote = choose(refold(incident.wrote_by_shape.values()),
                       keep=self.stream.vocab.declared)
        record = self._build(now, Emit.CLOSED, (), abstentions, incident.signature,
                             Severity.INFO, IncidentState.CLOSED, cleared,
                             wrote=wrote, residue=residue)
        self._open = None
        return record

    def _emit(self, now: float, why: Emit, findings: List[RawFinding],
              abstentions: List[Abstention], signature: str,
              severity: Severity, shape: Tuple[str, ...]) -> Observation:
        incident = self._open
        assert incident is not None
        cleared = tuple(f for rule_id, f in incident.findings.items()
                        if rule_id not in {self._key(x) for x in findings})
        wrote = self.stream.vocab.digest(now)
        for entry in wrote:
            key = (entry.process, entry.shape)
            best = incident.wrote_by_shape.get(key)
            if best is None or rank_of(entry) < rank_of(best):
                incident.wrote_by_shape[key] = entry
        record = self._build(now, why, findings, abstentions, signature, severity,
                             IncidentState.OPEN, cleared, wrote=wrote)
        incident.signature = signature
        incident.severity = severity
        incident.shape = shape
        incident.findings = {self._key(f): f for f in findings}
        self._remember(now, findings)
        if severity.rank > incident.peak.rank:
            incident.peak, incident.peak_seq = severity, incident.seq
        return record

    def _remember(self, now: float, findings: Sequence[RawFinding]) -> None:
        """Keep each finding's worst sighting, and the last moment anything was true."""
        incident = self._open
        assert incident is not None
        for finding in findings:
            key = self._key(finding)
            lasted = max(0.0, now - finding.since_mono_s)
            worst_yet = incident.worst_by_key.get(key)
            if (worst_yet is None
                    or (finding.severity.rank, lasted)
                    >= (worst_yet[0].severity.rank, worst_yet[1])):
                incident.worst_by_key[key] = (finding, lasted)
        if findings:
            incident.last_true_mono_s = round(now, 3)

    @staticmethod
    def _key(finding: RawFinding) -> str:
        return f"{finding.rule}@{finding.process}"

    def _build(self, now: float, why: Emit, findings, abstentions, signature: str,
               severity: Severity, state: IncidentState,
               cleared: Tuple[RawFinding, ...],
               wrote: Tuple[LineShape, ...] = (),
               residue: Tuple[RawFinding, ...] = ()) -> Observation:
        incident = self._open
        assert incident is not None
        # Which of the cleared rows are the tail, by identity: two rows can name the same
        # rule and only one of them is still true.
        still = {id(f) for f in residue}
        incident.seq += 1
        ledger, refs = _ledger([*findings, *cleared], self.parser,
                               self._question_lines(now))
        window_s = self.profile.detector.window_s
        record = Observation(
            station=self.profile.station,
            incident_id=incident.incident_id,
            signature=signature,
            record_seq=incident.seq,
            emitted_because=why,
            severity=severity,
            state=state,
            headline=self._headline(now, findings, cleared, state, abstentions),
            onset_mono_s=round(incident.onset_mono_s, 3),
            last_change_mono_s=round(now, 3),
            supersedes=incident.last_record,
            peak_severity=(incident.peak
                           if incident.peak.rank > severity.rank else None),
            peak_record_seq=(incident.peak_seq
                             if incident.peak.rank > severity.rank else None),
            recovered_mono_s=self._recovered(now, state),
            timebase=Timebase(boot_id=self.boot_id, captured_mono_s=round(now, 3),
                              wall_offset_s=clock.wall_offset_s()),
            scope=Scope(
                boot_id=self.boot_id,
                window_from_mono_s=round(max(0.0, min(incident.onset_mono_s,
                                                      now - window_s)), 3),
                window_to_mono_s=round(now, 3),
                processes=tuple(name for name, w in self.stream.windows.items()
                                if w.has_output),
                interfaces=self.stream.interfaces(),
                pci_addresses=self.profile.pci_addresses,
                reported_config=dict(self.stream.reported_config),
                expected_rates=dict(self.profile.expected_rates),
                dpll_clock_ids=tuple(self.profile.dpll_clock_ids),
                dpll_inputs_from_phc=dict(self.profile.dpll_inputs_from_phc),
                dpll_normal=dict(self.profile.dpll_normal)),
            findings=tuple(_finding(f, refs, still_true=True,
                                    onset_mono_s=incident.onset_mono_s)
                           for f in findings),
            cleared=tuple(_finding(f, refs, still_true=id(f) in still,
                                   onset_mono_s=incident.onset_mono_s)
                          for f in cleared),
            servos=self._servos(now),
            abstentions=tuple(abstentions),
            evidence=ledger,
            wrote=wrote,
            # Only the questions this station's own measurements raise. The open question
            # of each rule is the same sentence every time that rule fires, it is in the
            # guide's rule table in both agents' system prompts, and ``open_questions()``
            # joins the two for anybody who needs them together. What is left here is what
            # nothing else can say.
            questions=(self._scope_questions(now, refs, incident.onset_mono_s)
                       + self._together_questions(list(findings) + list(cleared))
                       + self._waiting_questions(now, refs)
                       + self._instance_questions(refs)),
            limits=self.profile.limits(),
            counts=self._counts(findings, abstentions, cleared, residue),
            attestation=Attestation(schema_hash=schema_hash(), guide_sha=guide_sha(),
                                    detector=DETECTOR,
                                    profile_id=self.profile.profile_id))
        incident.last_record = f"{incident.incident_id}#{incident.seq}"
        return record

    def _strays(self) -> Tuple[Tuple[str, str, Optional[float], bool], ...]:
        """Every undeclared device this log named, freshest sighting first.

        Separate from the question it is worded into because the ledger needs the same list
        one step earlier: the lines that named these devices have to be quoted, and numbered,
        before a question can carry the ref that cites one.

        ``bound`` is sticky. A device the daemon actually opened a port on stays one even
        when a later configuration line is the freshest thing that named it — which is the
        m04 shape, and the reason the two branches below must not be decided by whichever
        sighting happened to be last.
        """
        declared = self.profile.interfaces
        #: device -> (daemon, when it was last named, whether a port was opened on it)
        strays: Dict[str, Tuple[str, Optional[float], bool]] = {}

        def sighted(device: str, daemon: str, when: Optional[float], bound: bool) -> None:
            old = strays.get(device)
            bound = bound or bool(old and old[2])
            if old is None or (when is not None and (old[1] is None or when > old[1])):
                strays[device] = (daemon, when, bound)
            elif bound and not old[2]:
                strays[device] = (old[0], old[1], True)

        for name, window in self.stream.windows.items():
            for iface in window.interfaces:
                if iface not in declared:
                    sighted(iface, name, window.interface_last_mono_s.get(iface), True)
        for device, seen in self.stream.unknown_device_seen.items():
            if device not in declared:
                sighted(device, seen.process, seen.named_mono_s, False)
        freshest = sorted(strays.items(),
                          key=lambda item: (item[1][1] is not None, item[1][1] or 0.0),
                          reverse=True)
        return tuple((device, daemon, when, bound)
                     for device, (daemon, when, bound) in freshest[:STRAYS_NAMED])

    def _stray_line(self, device: str) -> str:
        """The daemon's own line that named this device, or nothing if it only bound to it.

        A device that appeared in a port line has the port's own lines all over the record;
        a device that exists only in a configuration section has exactly one line in the
        whole log, and that is the one this returns.
        """
        seen = self.stream.unknown_device_seen.get(device)
        return seen.line if seen is not None else ""

    def _question_lines(self, now: float) -> Tuple[Tuple[str, str], ...]:
        """The lines the record's questions are built from, for the ledger to quote.

        Why a question needs a ref at all: the analyst may build a cause on an evidence ref,
        a rule id, an abstention code, a tool that ran or a retrieved note, and a sentence
        it cannot cite belongs in ``unresolved`` by its own rules. The stray-device question
        was the one measurement in the record made of nothing else — no rule fires on it, no
        tool may aim at it — so a model following those rules could only ever pass it on to
        an operator. Measured on the 2026-09-11 replay: six rounds of the with-material arm,
        every one of them put ``bad0`` under "what to do next" or nowhere at all, and named
        the restart it caused as the cause. The question's facts were in the prompt each
        time; what was missing was permission to conclude from them.

        Quoted lines only — never a paraphrase — because the ledger is the record's one
        place for the daemons' own words, and a ref that points at a sentence this pipeline
        wrote would make an inference look like a measurement.

        THE SAME ARGUMENT FOR THE WAITING DAEMON'S LINE, which no rule fires on either: the
        rules grade what a daemon measures and this daemon measures nothing, so its one
        account of itself — "Waiting for ptp4l..." — reaches the record through the question
        alone. It is quoted inside the sentence for the reader and numbered here for the
        model, and both have to be the same string or the ref points somewhere else.
        """
        lines = []
        for device, _daemon, _when, _bound in self._strays():
            line = self._stray_line(device)
            if line:
                seen = self.stream.unknown_device_seen[device]
                lines.append((seen.process, line))
        lines += [(wait.process, wait.line) for wait in self._waits(now)]
        lines += [(process, line) for process, instances in self._instances()
                  for _, line in instances if line]
        return tuple(lines)

    def _instances(self) -> Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...]:
        """Each declared daemon with more than one instance writing in the window."""
        return tuple((name, found) for name, window in self.stream.windows.items()
                     for found in (window.concurrent_instances(),) if len(found) > 1)

    def _instance_questions(self, refs: Optional[Dict[str, str]] = None
                            ) -> Tuple[str, ...]:
        """More than one process of one daemon, writing at the same time: said, not judged.

        Every rule here grades a daemon by NAME, so two ptp4l processes are one window —
        and the two ports numbered 1 that a boundary clock beside a slave has were, until
        port state was keyed by instance, one port that was in two states at once. The
        state is kept apart now; what no rule can say is which instance the station's other
        daemons take their time from, and that is the question. Two instances is a normal
        deployment and it is also a daemon that outlived a reconfiguration: the log does
        not tell them apart, so the sentence ends in a question mark and names no cause.

        Gated on the window by construction: ``concurrent_instances`` counts only what
        wrote inside it, and a line from each is quoted and cited.
        """
        refs = refs or {}
        out = []
        for process, found in self._instances():
            quoted = "; ".join(
                f"{name}: {_quote(line)}" + (f" [{refs[line]}]" if line in refs else "")
                for name, line in found)
            out.append(f"{len(found)} instances of {process} wrote in this window at the "
                       f"same time, and each one's ports are graded apart ({quoted}). "
                       f"Which of them do the station's other daemons take time from?")
        return tuple(out)

    def _scope_questions(self, now: float, refs: Dict[str, str],
                         onset: float) -> Tuple[str, ...]:
        """What the record can ask about a port the profile does not declare.

        A daemon prints the port it is bound to and ``Stream.interfaces`` keeps every one
        of them, undeclared ones included, deliberately — the profile and the log
        disagreeing about which hardware carries PTP is a fault worth surfacing. Nothing
        said so out loud: the stray name appeared in ``scope.interfaces`` between the
        declared ones, and since the tool server's ceiling is the profile's, every wire
        tool aimed at it came back DENIED in a sentence that reads like a caller mistake.

        Measured on the 2026-09-17 sweep: with ptp4l moved to ``enp27s0f1np1``, the analyst
        asked for a capture there twice, was refused twice, and settled on "ptp4l is
        misconfigured or failing to negotiate with the master on the local interface" —
        while every capture that did run measured the other port.

        TWO WAYS A DAEMON NAMES A DEVICE, and only one of them opens a port. A device that
        the configuration files settings under but that the daemon never binds to appears in
        no port line at all, so it is not in ``interfaces`` and this question could not see
        it: m03 started both daemons on ``bad0``, which is not a device, and the single line
        in the log that says so is ``config item bad0.phc_index is -1``.

        HOW OLD EACH SIGHTING IS, said out loud, because a port name is kept for the
        daemon's whole lifetime and a reverted fault leaves its port in the list for the
        rest of the boot. Replaying the 2026-09-11 feed, every m03 record asked about
        ``enp27s0f1np1`` — the port the PREVIOUS case had moved ptp4l to, eight minutes
        earlier and long reverted — and none of them mentioned ``bad0``. The freshest
        sighting goes first and the ages are printed, so a stale name cannot pass for the
        one that is true now.

        AND WHERE EACH SIGHTING FALLS ON THE INCIDENT'S OWN CLOCK, because an age against
        the record's capture time still needs arithmetic before it says whether the name was
        already there while the station was inside its limits. Measured on the 2026-09-21
        probe, the first run in which a report made an undeclared device its cause at all:
        this station carries three of them, and the analyst named the one whose last sighting
        was 303 s BEFORE the onset over the one first printed 14 s AFTER it — the plausible
        name over the timely one. Every sighting now prints its distance from the onset, the
        same arithmetic the findings carry in ``after_onset_s``.

        A question and not an answer. Which port SHOULD carry PTP at this site is not in
        the log, so the detector states the disagreement and names both sides of it.
        """
        declared = self.profile.interfaces
        strays = self._strays()
        if not strays:
            return ()
        named = ", ".join(self._stray_phrase(device, daemon, when, bound, now, onset,
                                            refs.get(self._stray_line(device)))
                          for device, daemon, when, bound in strays)
        # The disagreement first, the tooling consequence last. Worded the other way round
        # — "nothing here may measure the other one" ahead of the two device names — the
        # sentence read as a caveat about the pipeline rather than a fact about the station,
        # and the reports treated it as one: ``bad0`` is in no report at all, not one file
        # of the 2026-09-17 store and not one of any re-run since, while the stray PORT is
        # in 33 of that store's files — as a device a capture was refused on, never as the
        # station's own configuration disagreeing with itself. m03's whole mechanism is the
        # name in this sentence.
        return (f"{named}, and this profile declares "
                f"{', '.join(declared) if declared else 'no interface'}: which device "
                f"should carry PTP at this station? Nothing here can measure an undeclared "
                f"one, so a capture asked for on it comes back DENIED.",)

    def _stray_phrase(self, device: str, daemon: str, when: Optional[float], bound: bool,
                      now: float, onset: float, ref: Optional[str]) -> str:
        """One undeclared device, and what this station can say about it.

        A device the daemon OPENED A PORT on gets the name and the age, because everything
        else about it is measurable: it is in ``scope.interfaces``, its port states are in
        the record, and a tool can be aimed at it — that is the m04 shape, and this sentence
        is the one that made it nameable.

        A device that only ever appeared in a CONFIGURATION line gets more, because for that
        device the sentence is all there is. No port was opened, so nothing else in the whole
        log mentions it, no rule can fire on it and no tool may aim at it; a name and an age
        alone leave a reader with a curiosity rather than a measurement. So it also carries
        what the daemon printed UNDER it and whether that daemon has produced a sample since
        — the two facts that separate a device that is only unexpected from one the daemon
        was started on and never worked again after.

        Measured on the 2026-09-11 replay: m03's records asked about ``bad0`` and every
        report ignored the question, cited ``config item (null).assume_two_step is 0`` as the
        restart's evidence, and settled on "the ptp4l daemon restarted, breaking the link
        required by phc2sys" — the consequence, one layer below the cause, with the cause's
        only trace sitting unread in the sentence above it.

        ``ref`` is that line's place in the ledger, printed beside the name, so the reader
        who may only conclude from what it can cite has something to cite. See
        ``_question_lines``.
        """
        age = f" {now - when:.0f} s ago" if when is not None else ""
        cite = f" [{ref}]" if ref else ""
        since = self._since_onset(when, onset)
        if bound:
            return f"{device} (named by {daemon}{age}{since}{cite})"
        return (f"{device} (named by {daemon}{age}{since}, in a configuration line{cite}"
                f"{self._printed_under(daemon, device)}"
                f"{self._sampled_since(device, daemon)})")

    def _since_onset(self, when: Optional[float], onset: float) -> str:
        """Where a sighting falls relative to the incident's own start.

        The age beside it is against the record's capture time, which is the right number for
        "is this name still true" and the wrong one for "was it already true when the station
        was fine". Both readings matter and neither is worth making a reader derive: a device
        the log named before the onset was there while the station was inside its limits, and
        one first printed after it is news of this incident.

        Sign carried in words rather than a ``+``/``-`` figure. ``after_onset_s`` in a finding
        is a field with a guide entry beside it; this is a clause in the middle of a sentence,
        where a minus sign is one character away from being read as part of the age.
        """
        if when is None:
            return ""
        delta = when - onset
        if delta >= 0:
            return f", {delta:.0f} s after this incident began"
        return f", {-delta:.0f} s before this incident began"

    def _printed_under(self, daemon: str, device: str) -> str:
        """The settings the daemon filed under a device this station does not have.

        The name says the configuration and the hardware disagree. The settings say what the
        daemon was trying to do with it, and they are the only account of that device in
        existence — which is worth the bytes only because there are so few of them: the same
        budget that let these into ``reported_config`` caps them at two per section, so a
        daemon printing two hundred settings for a stray port cannot flood the sentence.

        Read as the daemon's own strings, unconverted, exactly as ``reported_config`` keeps
        them: what is being reported is the daemon's account of itself.
        """
        prefix = f"{daemon}.{device}."
        printed = [(key[len(prefix):], value)
                   for key, value in self.stream.reported_config.items()
                   if key.startswith(prefix)]
        if not printed:
            return ""
        return " — " + ", ".join(f"{option} {value}" for option, value
                                 in printed[:UNKNOWN_DEVICE_PER_SECTION])

    def _sampled_since(self, device: str, daemon: str) -> str:
        """How long that daemon went without a sample after it named the device.

        The one measurement that separates a name which is true now from a name left behind.
        A reverted fault leaves its device in the daemon's printed configuration for the rest
        of the boot, and a daemon whose next sample came a second later was plainly not
        stopped by it. A daemon that produced nothing for the next four minutes is a
        different sentence entirely, and the record should not make the reader guess.

        A DURATION and not "has it sampled since", which was the first version of this and
        was worse than nothing: on the m03 replay the fault stopped ptp4l for 279 s and the
        daemon came back 1 s before the record was built, so the honest boolean read "ptp4l
        has produced samples since" — true, and an argument against the only cause in the
        record. The gap says both halves at once: it stopped, and it is back.
        """
        seen = self.stream.unknown_device_seen.get(device)
        if seen is None or seen.process != daemon:
            return ""
        if seen.next_sample_mono_s is None:
            return f", and {daemon} has produced no samples since"
        return (f", and {daemon}'s next sample came "
                f"{seen.next_sample_mono_s - seen.named_mono_s:.0f} s later")

    def _together_questions(self, raw: List[RawFinding]) -> Tuple[str, ...]:
        """Two daemons that broke at the same moment, said out loud as one event.

        Every rule here grades ONE daemon, so a fault that hits the whole machine arrives as
        two findings on two daemons and is read as two faults — the record's own shape argues
        for the wrong answer. The daemons share almost nothing: different references,
        different sockets, different clocks, separate processes. When they leave their limits
        within a sample interval of each other, the coincidence is a measurement about what
        they DO share, and it is the only part of the record that is about the machine.

        Measured on the 2026-09-11 feed: under a real-time load pinned to the cores both
        daemons run on, ptp4l stopped producing output at 174661.9 s and phc2sys 0.7 s later,
        both locked, both inside budget, both writing other lines throughout. The report
        named "intermittent loss of Announce messages from the master" and sent an engineer
        to read the grandmaster's logs, because two same-second stoppages on two daemons look
        exactly like one network fault and its consequence.

        A question, and deliberately not a shortlist: a shared core, a shared journal, a
        shared kernel and a shared administrator all produce this, the log cannot separate
        them, and naming one here would be the detector diagnosing.
        """
        events = sorted(raw, key=lambda f: f.since_mono_s)
        for i, first in enumerate(events):
            for second in events[i + 1:]:
                if second.process == first.process:
                    continue
                gap = second.since_mono_s - first.since_mono_s
                # One sample interval each: the resolution at which "when did this daemon
                # stop" is even answerable, so anything tighter is the same instant as far
                # as the log can tell.
                if gap > self._interval(first) + self._interval(second):
                    break
                return (f"{first.process} {first.rule} at {first.since_mono_s:.1f} s and "
                        f"{second.process} {second.rule} {gap:.1f} s later: two daemons in "
                        f"separate processes, on separate references, left their limits "
                        f"within one sample interval of each other. Neither daemon's log can "
                        f"say what happened to both at once.",)
        return ()

    def _waiting_questions(self, now: float,
                           refs: Optional[Dict[str, str]] = None) -> Tuple[str, ...]:
        """The sentence for each wait ``_waits`` found, cited where the ledger has the line.

        ``refs`` is optional because two callers want different halves of this: the record
        wants the sentence with its ref, and the emit policy wants only the subject, before
        any ledger exists — see ``_shape``.
        """
        refs = refs or {}
        out = []
        for wait in self._waits(now):
            others = ", ".join(
                f"{who} produced {count} graded sample(s), median {mid:.0f} ns, over "
                f"{over:.0f} s of that wait" for who, count, mid, over in wait.sources)
            cite = f" [{refs[wait.line]}]" if wait.line in refs else ""
            out.append(
                f"{wait.process} wrote {wait.lines} line(s) in this window, {wait.waits} of "
                f"them saying it is waiting, and produced no gradeable sample; in the same "
                f"window {others}. Its own line is {_quote(wait.line)}{cite}. Nothing in "
                f"either daemon's log says what is between them. Do "
                f"{' and '.join((wait.process, *(who for who, *_ in wait.sources)))} agree "
                f"on the domain number and the UDS path?{self._printed_agreement(wait)}")
        return tuple(out)

    def _printed_agreement(self, wait: _Wait) -> str:
        """What each daemon of a wait PRINTED about the two settings the question names.

        Measurements only, and only the ones that exist: a daemon that printed neither is
        said to have printed neither, because "phc2sys printed no domainNumber" is itself
        the answer to half the question — whatever it uses, the log does not say.
        """
        parts = []
        for process in (wait.process, *(who for who, *_ in wait.sources)):
            said = [f"{option} {value}" for option in ("domainNumber", "uds_address")
                    for value in sorted({v for k, v in self.stream.reported_config.items()
                                         if k.startswith(f"{process}.")
                                         and k.rsplit(".", 1)[-1] == option})]
            parts.append(f"{process} printed {', '.join(said)}" if said
                         else f"{process} printed neither")
        return " As printed: " + "; ".join(parts) + "."

    def _waits(self, now: float) -> Tuple[_Wait, ...]:
        """A daemon waiting for a source that another line of this record is measuring.

        Every rule grades one daemon against its own budget, and a daemon with nothing to
        grade produces ``samples: 0`` and a silence — the shape of a daemon that died, of
        one that was starved, and of one that is telling you, once a second, what it is
        waiting for. The third is the only one whose own words name the thing that is
        missing, and the only one where the record can also say whether that thing is
        there: the source is another daemon on this station, with a line of its own.

        So the pair is stated. Not because it names a cause — it cannot, and the cause is
        not the detector's to name — but because the two measurements are in different
        blocks of the record and mean nothing apart. A daemon waiting for something this
        station is measurably producing is not a daemon whose source is absent, and the
        report that says the grandmaster was lost has to get past that sentence first.

        Measured on the 2026-09-11 sweep, m06: ``phc2sys`` wrote 115 lines in a window,
        every one of them saying it was waiting for ``ptp4l``, and produced no gradeable
        sample for 280 s — while ``ptp4l``, in the same seconds, held the NIC's clock 1 ns
        from the master and logged 397 lines. Five of six reports on that incident blamed
        the master.

        Generic and not m06's: this fires for any daemon whose own account is that it is
        waiting, whenever the record measures its source working. Whether what is between
        them is a domain, a socket, a path or a second instance is exactly what the
        question leaves open, and what a tool or the analyst answers.

        "Working" is the record's own word for it — the samples the budget rule grades, the
        figure printed in ``servos`` — and not merely samples parsed. The first version of
        this counted anything the source had logged and asked the question three times on
        the 2026-09-11 feed where it had no business being asked: twice about a ptp4l that
        had just restarted, was pulling in, and had nothing graded to its name, and once
        about one that had locked seconds before the record and had a single graded sample
        against a wait a minute and a half old. A daemon waiting for a source that is itself
        unwell, or that has only just begun serving, is the record's other lines already, and
        a question about it sends a reader past the finding that explains it.

        So what is measured is the OVERLAP: the seconds in which both were true at once, the
        source producing graded samples and this daemon still writing that it waits. That
        single quantity is also what separates the wait from a daemon's own start-up, which
        prints the same line at the same rate for the second or two it takes to connect.

        The gate only, with no sentence in it, because three parts of the record need
        different things from the same decision: the ledger needs the daemon's line quoted
        and numbered before any question can cite it, the emit policy needs the daemon's
        name as a key — see ``_shape``, the overlap crosses its bar in the middle of an
        incident whose rules are not changing, and without the key the sentence is
        recomputed on every tick and written to nothing — and only the record itself needs
        the wording.
        """
        _, of_last = self.profile.detector.breach_of_last
        serving: Dict[str, Tuple[int, float, float]] = {}
        for who, window in self.stream.windows.items():
            graded = window.gradeable()
            # Count and median from the tail the budget rule grades, so the figures here are
            # the figures printed for this daemon in ``servos`` and a reader can join them.
            offsets = window.offsets()[-of_last:]
            if offsets:
                serving[who] = (len(offsets), round(median(offsets)), graded[0].mono_s)
        if not serving:
            return ()
        for name, window in self.stream.windows.items():
            if name in serving:
                continue
            waits = [n for n in window.notices if n.name == "waiting_for_source"]
            # One line is a daemon starting and two is one restarting.
            if len(waits) < _WAITING_REPEATS:
                continue
            overlaps = {}
            for who, (count, mid, since) in serving.items():
                over = waits[-1].mono_s - max(waits[0].mono_s, since)
                if over >= _WAITING_SPAN_S:
                    overlaps[who] = (count, mid, over)
            if not overlaps:
                continue
            return (_Wait(process=name, line=waits[-1].line, waits=len(waits),
                          lines=window.cadence(now).lines,
                          sources=tuple((who, count, mid, over) for who, (count, mid, over)
                                        in sorted(overlaps.items()))),)
        return ()

    def _interval(self, raw: RawFinding) -> float:
        """How often the daemon a finding is about speaks, from the profile."""
        pp = self.profile.processes.get(raw.process)
        return pp.sample_interval_s if pp else 1.0

    def _recovered(self, now: float, state: IncidentState) -> Optional[float]:
        """When the fault ended: the last tick anything was true, NOT now.

        A finding keeps being true until its evidence ages out of a 120 s window, so
        closing at ``now`` would have every incident here last two minutes longer than it
        did and would report a 227 s outage as 350 s. The headline and the record's own
        ``recovered_mono_s`` read it from here rather than each computing it, because a
        report whose prose and whose field disagree about when the station came back is
        one an engineer stops trusting for anything.
        """
        incident = self._open
        if state is not IncidentState.CLOSED or incident is None:
            return None
        if incident.cut_mono_s is not None:
            return None
        if incident.residue and incident.mild_since_mono_s is not None:
            # Closed on a mild tail: the fault ended when the last finding above WARNING
            # did. Reading ``last_true_mono_s`` here would date the recovery from the tail,
            # which is still true and would still be true in two minutes.
            return round(incident.mild_since_mono_s, 3)
        return round(now if incident.last_true_mono_s is None
                     else incident.last_true_mono_s, 3)

    def _headline(self, now: float, findings, cleared, state: IncidentState,
                  abstentions) -> str:
        """One factual line: station, daemon, what was measured. No cause, no advice."""
        if state is IncidentState.CLOSED:
            incident = self._open
            recovered = self._recovered(now, state)
            ended = now if recovered is None else recovered
            span = max(0.0, ended - incident.onset_mono_s) if incident else 0.0
            peak = incident.peak.value.upper() if incident else Severity.INFO.value
            # Named per daemon and worst first. "recovered, offset_out_of_budget no
            # longer true" was the whole of what one four-minute outage came to, and it
            # named the mildest of its five findings because that one cleared last.
            worst = ", ".join(f"{f.rule} on {f.process}" for f in cleared[:3]) \
                or "no findings"
            more = f", +{len(cleared) - 3} more" if len(cleared) > 3 else ""
            # "all clear now" is only sayable when it is true. Where the incident was
            # closed on a mild tail, the tail is named here: a reader who is told a
            # station is clear and then finds a standing warning in the same record
            # stops believing either.
            tail = ", ".join(f"{f.rule} on {f.process}"
                             for f in (incident.residue if incident else ()))
            clear = ("all clear now" if not tail else
                     f"nothing above warning since — {tail} still true, ageing out")
            if incident is not None and incident.cut_mono_s is not None:
                return (f"{self.profile.station}: the log's clock went back at "
                        f"{incident.cut_mono_s:.1f} s, {span:.0f} s after onset, peak "
                        f"{peak} — {worst}{more}; still true at the last line on that "
                        f"clock: {tail or 'nothing'}")
            return (f"{self.profile.station}: recovered after {span:.0f} s, peak "
                    f"{peak} — {worst}{more}, {clear}")
        if not findings:
            codes = ", ".join(sorted({a.code.value for a in abstentions
                                      if a.code in BLOCKING}))
            return (f"{self.profile.station}: nothing could be graded ({codes}); "
                    f"this is about the input, not yet about the station")
        top = findings[0]
        # The OTHER daemon's worst finding is named, not counted. Findings arrive worst
        # first, so this line has always been the loudest daemon's — and in a sweep of
        # eight faults the finding that localised two of them (``never_locked`` on ptp4l,
        # while phc2sys was the daemon that had stopped printing altogether) never reached
        # a headline, because it was never the worst finding on the station. An operator
        # reading the wall, and anybody reading which record a closed incident was filed
        # under, sees this line and nothing else; "(+1 other daemon)" is the count of a
        # fact where the fact itself costs twenty characters.
        others = [f for f in findings if f.process != top.process]
        tail = ""
        if others:
            other = others[0]
            rest = len({f.process for f in others}) - 1
            more = f", +{rest} other daemon{'s' if rest > 1 else ''}" if rest else ""
            incident = self._open
            onset = incident.onset_mono_s if incident is not None else top.since_mono_s
            # Named unless it is BOTH milder than the top finding and older than the
            # incident, in which case it is prior history and this line is not about it.
            # Both m07 incidents in the 2026-09-11 feed are a phc2sys offset breach whose
            # headline advertised ``path_delay_step`` on ptp4l — a WARNING over negative
            # delays that had stopped 100 s and 35 s before the incident opened, none of
            # them in the newest third of the window — and every report written from those
            # records named the NIC's timestamps as the cause. It is still in ``findings``,
            # with its ages in its own fields and ``after_onset_s`` saying it came first,
            # so nothing is hidden. A second's
            # tolerance because two daemons reacting to one event stamp it a fraction apart.
            older = (other.severity.rank < top.severity.rank
                     and other.since_mono_s < onset - 1.0)
            if older:
                same = sum(1 for f in others if f.process == other.process)
                tail = (f" (+{other.process}: {same} finding"
                        f"{'s' if same > 1 else ''} older than this incident{more})")
            else:
                tail = f" (+{other.process}: {other.rule}{more})"
        return f"{self.profile.station} {top.process}: {top.headline}{tail}"

    def _servos(self, now: float) -> Tuple[ServoState, ...]:
        """Every daemon that logged, over the newest samples the budget rule grades.

        The tail and NOT the whole window, which was the first version of this and hid the
        thing it exists to show: a window is 120 s, a fault that starts inside it moves a
        minority of the samples, and the median over all of them stayed at 293 ns while the
        newest ten were 4 ms. Both daemons sample about once a second, so their tails cover
        the same seconds and are comparable — which is the whole job — and a breaching
        daemon's figure is then its own finding's figure.

        No daemon is left out for being quiet. One that logged and produced nothing gradeable
        comes with ``samples: 0`` and no offsets, which is the measurement — the alternative
        is a reader inferring health from an absent line, which the guide tells it not to do
        and which it does anyway.

        Which is why the test is that the daemon wrote SOMETHING, and was that it had
        produced servo output. A ptp4l pointed at a device that does not exist prints its
        configuration, complains, and exits without ever printing an offset: the daemon this
        record is most about had no line here at all, and the reader was left to infer it
        from the other one. It now gets a line whose cadence is the whole story — lines in
        the window, no samples, and a silence as long as the window.
        """
        _, of_last = self.profile.detector.breach_of_last
        out: List[ServoState] = []
        for name, window in self.stream.windows.items():
            if not window.has_output and not window.line_times:
                continue
            pp = self.profile.processes.get(name)
            offsets = window.offsets()[-of_last:]
            middle = median(offsets)
            last = window.samples[-1] if window.samples else None
            # Whole nanoseconds. A servo whose median is being read to a decimal place is
            # being read for something this line cannot tell anybody.
            out.append(ServoState(
                process=name,
                role=pp.role if pp else "",
                samples=len(offsets),
                median_abs_offset_ns=None if middle is None else round(middle),
                worst_abs_offset_ns=round(max(offsets)) if offsets else None,
                servo=last.servo if last is not None else None,
                cadence=window.cadence(now)))
        return tuple(out)

    def _counts(self, findings, abstentions, cleared, residue=()) -> Dict[str, int]:
        """The absence semantics: what was looked at, not only what was found."""
        # A daemon carrying the tail of a closed incident is not a daemon reporting no
        # findings, and counting it as one is how a closed record with a standing warning
        # in it comes out reading as a station with nothing to say.
        noisy = {f.process for f in (*findings, *residue)}
        healthy = sum(1 for name, w in self.stream.windows.items()
                      if w.has_output and name not in noisy)
        counts = dict(self.stream.counts)
        # How many distinct line shapes the daemons have written, so that the handful in
        # ``wrote`` reads as the selection it is and not as the whole vocabulary.
        counts.update(self.stream.vocab.counts())
        counts.update({
            "findings": len(findings),
            "findings_cleared": len(cleared),
            "abstentions": len(abstentions),
            "processes_with_findings": len({f.process for f in findings}),
            "processes_reporting_no_findings": healthy,
        })
        if residue:
            #: Closed while these were true — mild, and ageing out of the window.
            counts["findings_still_true"] = len(residue)
        if self.stream.undeclared:
            counts["undeclared_processes"] = len(self.stream.undeclared)
        return counts


def _ledger(findings, parser: Parser,
            also: Sequence[Tuple[str, str]] = ()) -> Tuple[Tuple[EvidenceLine, ...],
                                                           Dict[str, str]]:
    """Quote every line once, in time order, and hand back the refs to cite it with.

    A finding, a check and a feature quoting the same offset line three times is three
    copies of the same 90 bytes in a prompt two models will read. The ledger is the
    only place text lives; everything else carries ``e3``.

    The stamp is read back out of the quoted line with the same parser that read it in.
    It costs one regex per quoted line and it is what lets a reader place a cited line
    on the timeline without re-parsing the log — and the refs are numbered oldest first,
    so ``e1`` before ``e2`` is also earlier, which is how anybody reading them assumes
    they are ordered.

    ``also`` is for lines nothing fired on: the ones a QUESTION is built from, as
    ``(process, line)``. A finding's lines come first and duplicates are dropped, so a line
    that is both stays one entry with one ref. Nothing here marks them apart, on purpose —
    the ledger says what the daemons wrote, and which part of the record reached for a line
    is not a property of the line.
    """
    seen = set()
    dated: List[Tuple[float, int, str, Optional[float], str]] = []
    for finding in findings:
        for text in finding.evidence:
            if not text or text in seen:
                continue
            seen.add(text)
            mono = parser.parse(text).mono_s
            dated.append((mono if mono is not None else float("inf"), len(dated),
                          text, mono, finding.process))
    for process, text in also:
        if not text or text in seen:
            continue
        seen.add(text)
        mono = parser.parse(text).mono_s
        dated.append((mono if mono is not None else float("inf"), len(dated),
                      text, mono, process))
    refs: Dict[str, str] = {}
    lines: List[EvidenceLine] = []
    for _, _, text, mono, process in sorted(dated):
        ref = f"e{len(refs) + 1}"
        refs[text] = ref
        lines.append(EvidenceLine(ref=ref, line=text, mono_s=mono, process=process))
    return tuple(lines), refs


def _finding(raw: RawFinding, refs: Dict[str, str], still_true: bool,
             onset_mono_s: float) -> Finding:
    return Finding(rule=raw.rule, severity=raw.severity, process=raw.process,
                   since_mono_s=round(raw.since_mono_s, 3), still_true=still_true,
                   after_onset_s=round(raw.since_mono_s - onset_mono_s, 1),
                   fields=dict(raw.fields),
                   evidence_refs=tuple(refs[t] for t in raw.evidence if t in refs))


def replay(profile: Profile, lines: Iterable[str], boot_id: Optional[str] = None,
           on_tick: Optional[Callable[[trace.TickView], None]] = None,
           on_event: Optional[Callable[[Event], None]] = None) -> List[Observation]:
    """A finished log through a detector, as if it had arrived live.

    Same code path and same records as a live tail, which is the property that makes a
    fixture worth anything: a replay that took a shortcut would let a defect pass here
    and fire on the station.
    """
    detector = Detector(profile, boot_id=boot_id, live=False)
    detector.on_tick, detector.on_event = on_tick, on_event
    records = detector.feed_all(lines)
    last = detector.finish()
    if last is not None:
        records.append(last)
    return records
