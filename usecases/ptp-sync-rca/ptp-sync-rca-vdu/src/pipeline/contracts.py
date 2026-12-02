# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The wire contract: three documents about one incident, added to and never rewritten.

An incident travels through four stages that run on two machines, and the only thing
they share is this module. Each stage APPENDS a document:

    Observation   the detector's measurement          (base station, deterministic)
    EvidenceBundle  what the tools found              (base station, appended n times)
    Report        the analyst's reading of both       (SMO, appended once, replaceable)

They are additive on purpose. A stage that rewrites an earlier document destroys the
one property this pipeline depends on: that an absence in the final report can be
traced to something that was measured, rather than to something a middle stage
dropped. So ``Envelope`` is a list of documents, not a merged blob, and the only
mutation any stage performs is adding to that list.

THREE RULES THAT SHAPED THE FIELD LIST.

*Anything a later stage branches on is a code, not a sentence.* ``AbstentionCode``
exists because "the reference channel could not be assessed" is a sentence a model
has to interpret, while ``NO_ANNOUNCE_DATA`` is a table lookup that picks a tool. The
prose that explains a code lives once, in ``guide.py``, and is shipped in a system
prompt instead of in every payload.

*The log's clock is the only clock.* linuxptp stamps carry no date, so every time in
this contract is monotonic seconds since boot — the same clock ``dmesg`` prints by
default, which is what makes a scoped kernel-log read possible at all. A wall-clock
date is derived, never authoritative, and ``Timebase.wall_offset_s`` is published so
a reader can see how far the deriving would take them.

*Absence is stated, not implied.* Empty collections are dropped when encoding (they
cost bytes and say nothing), so anything that must be distinguishable from "nothing
happened" is a count or a flag: ``counts``, ``still_true``, ``incident_open_at_capture``,
``status``. A reader must never have to infer health from a missing key.
"""
from __future__ import annotations

import collections.abc as abc
import enum
import hashlib
import json
import re
from dataclasses import dataclass, field, fields, is_dataclass
from typing import (Any, Dict, List, Mapping, Optional, Tuple, Union, get_args,
                    get_origin, get_type_hints)

#: Bumped whenever a field changes meaning. Readers compare it against the version
#: named by the guide in their system prompt; a mismatch is a hard stop, because a
#: silently misread field is worse than a refused report.
SCHEMA_VERSION = "np-1.0"


class Severity(str, enum.Enum):
    """How bad, and nothing about why.

    A cause is not a severity: a kernel reset that the servo absorbed inside its
    budget is a MAJOR finding about the kernel and a healthy station, and collapsing
    those two into one number is how a pipeline ends up shouting about a recovered
    fault. Severity here answers one question only — how far the measured behaviour
    is from what the profile permits.
    """

    INFO = "info"
    WARNING = "warning"
    MAJOR = "major"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_ORDER.index(self.value)


_SEVERITY_ORDER = ("info", "warning", "major", "critical")


def worst(severities) -> Severity:
    """The highest severity in an iterable, INFO when it is empty."""
    return max(severities, key=lambda s: s.rank, default=Severity.INFO)


class AbstentionCode(str, enum.Enum):
    """Why something could not be graded — the pipeline's strongest tool trigger.

    An abstention is not a failure. It is the detector saying "this signal never
    reached me", and that is a measurement about the station: a reference channel
    with no announce data means either the master stopped transmitting or this host
    stopped receiving, and exactly one tool on the base station can tell those apart.
    The planner turns these codes into tool calls without a model in the loop.
    """

    NO_SAMPLES = "no_samples"                     # daemon logged nothing to grade
    NO_ANNOUNCE_DATA = "no_announce_data"         # nothing observed about the master
    NEVER_LOCKED = "never_locked"                 # no post-lock statistics exist
    BASELINE_TOO_SHORT = "baseline_too_short"     # window shorter than the rule needs
    SIGNAL_NOT_IN_PROFILE = "signal_not_in_profile"   # site data the profile omits
    UNRECOGNISED_FORMAT = "unrecognised_format"   # ingest did not understand the log
    DPLL_FEED_SILENT = "dpll_feed_silent"         # the clock tree is no longer watched


class EvidenceStatus(str, enum.Enum):
    """The outcome of one tool call, kept separate from its output.

    ``EMPTY`` and ``NOT_RUN`` are different facts and the difference has bitten this
    project before: a capture that returned no packets is a measurement (the master
    is silent), while a capture that never started is a hole in the evidence. A
    reader that cannot tell them apart will read silence as proof.
    """

    OK = "ok"
    EMPTY = "empty"
    DENIED = "denied"
    TIMEOUT = "timeout"
    ERROR = "error"
    NOT_RUN = "not_run"


class Provenance(str, enum.Enum):
    """Where a statement in the report came from.

    Carried on every citation because a small model with a knowledge base will
    otherwise present a similar ticket as a measurement of this station. OBSERVED and
    MEASURED are facts about this box; RETRIEVED is somebody else's box; INFERRED is
    the analyst's own step and is the only kind a reader is entitled to distrust
    without checking anything.
    """

    OBSERVED = "observed"     # the detector measured it here
    MEASURED = "measured"     # a tool measured it here, after the fact
    RETRIEVED = "retrieved"   # a knowledge-base document said it, elsewhere
    INFERRED = "inferred"     # the analyst concluded it


class IncidentState(str, enum.Enum):
    OPEN = "open"
    CLOSED = "closed"
    SUPERSEDED = "superseded"


class Emit(str, enum.Enum):
    """Why this observation exists, so the receiver can merge instead of duplicate."""

    OPENED = "opened"
    CHANGED = "changed"
    ESCALATED = "escalated"
    CLOSED = "closed"


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Timebase:
    """What the numbers in this document are measured against.

    ``boot_id`` is part of the timebase and not decoration: monotonic seconds from a
    previous boot look perfectly valid and point at logs that no longer exist. Any
    consumer holding state across a restart must compare boot ids before comparing
    times.
    """

    boot_id: str
    captured_mono_s: float
    clock: str = "monotonic-since-boot"
    wall_offset_s: Optional[float] = None   # wall clock minus mono, at capture


@dataclass(frozen=True)
class Scope:
    """Everything a tool needs to be pointed at this incident, and nothing else.

    This block is why the evidence stage does not have to guess. It carries the time
    window in the log's own clock, the devices under BOTH names the kernel uses for
    them (an interface in ethtool, a PCI address in dmesg), and the daemon's own
    account of its configuration.

    ``reported_config`` comes from what the daemon PRINTED, never from its command
    line. Reading argv back would mean quoting the operator's own change into the
    evidence and calling it an observation. It is a SELECTION of what was printed — a
    real ptp4l prints its whole configuration and the record has a budget — and the list
    with a reason per option is ``detect.window.CARRIED_OPTIONS``.
    """

    boot_id: str
    window_from_mono_s: float
    window_to_mono_s: float
    processes: Tuple[str, ...] = ()
    interfaces: Tuple[str, ...] = ()
    pci_addresses: Tuple[str, ...] = ()
    reported_config: Mapping[str, str] = field(default_factory=dict)
    expected_rates: Mapping[str, float] = field(default_factory=dict)
    #: The station's own DPLLs by clock id, from its profile (``Profile.dpll_clock_ids``),
    #: the inputs of theirs that its own PHC feeds, and their healthy lock states.
    dpll_clock_ids: Tuple[str, ...] = ()
    dpll_inputs_from_phc: Mapping[str, str] = field(default_factory=dict)
    dpll_normal: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    def config_sections(self, option: str) -> Dict[str, str]:
        """Every configuration key that named this option, and what it was set to.

        The keys in ``reported_config`` carry the daemon that printed the line and the
        section it filed the option under (``ptp4l.(null).domainNumber``,
        ``ptp4l.enp19s0f0np0.network_transport``), the section kept as printed. A caller
        knows the option it cares about and cannot know either of the other two, so this
        finds them — and returns all of them, because how many there are is the answer.
        """
        return {key: value for key, value in self.reported_config.items()
                if key == option or key.rsplit(".", 1)[-1] == option}

    def config_value(self, option: str) -> Optional[str]:
        """One setting, by its bare option name, or ``None`` when there is not one.

        ``None`` covers two different situations and the caller has to tell them apart
        with ``config_sections`` if it matters: nothing printed this option, or several
        sections printed it with different values. Neither is a value, and choosing one
        of two disagreeing sections here would put the choice in the one place where no
        reader of the record could see it was made.
        """
        exact = self.reported_config.get(option)
        if exact is not None:
            return exact
        found = set(self.config_sections(option).values())
        return found.pop() if len(found) == 1 else None


@dataclass(frozen=True)
class EvidenceLine:
    """One line the daemon wrote, quoted once and cited by ref everywhere else."""

    ref: str
    line: str
    mono_s: Optional[float] = None
    process: str = ""


@dataclass(frozen=True)
class LineShape:
    """One shape of line a daemon wrote, counted now and against its own past.

    The record's counterweight to the rules. A finding is something somebody wrote a rule
    for; this is what the daemons said that no rule reads, and on a real station most of
    it is. It exists because an anomaly nobody has met yet arrives as text: the injected
    fault that put an NTP client on the same clock left no trace in any finding, and
    ``negative delay -6875`` at twenty-five times its usual rate was the whole of the
    station's account of it.

    NOT a grade and not a candidate cause. There is no severity here, nothing fires on
    it, and ``versus_baseline`` compares this daemon with itself — ``new``, ``stopped``,
    ``faster``, ``slower``, ``steady`` — because on this station the highest-volume shapes
    of all are two perfectly healthy ones. A reader is expected to interpret it; the
    detector is not. See ``detect.vocab`` for how the shapes are formed and chosen.
    """

    process: str
    #: Which bucket the parser filed these lines under — ``notice`` and ``port_state``
    #: are read by rules, ``other`` is read by nobody, and that difference tells a reader
    #: whether the rest of the record already accounts for what it is looking at.
    kind: str
    shape: str
    in_window: int
    per_s: float
    versus_baseline: str
    #: What the same daemon wrote before this window, per second, and over how long. Both,
    #: because a rate without its span cannot be told apart from an accident of when the
    #: monitor started: ``new`` against four minutes of history is not news.
    baseline_per_s: Optional[float] = None
    baseline_span_s: float = 0.0
    #: How far this window's rate is from that baseline, as a factor, on the entries where
    #: the two are comparable — ``faster`` and ``slower``. Derived from the two rates above
    #: and stored anyway, for the same reason ``Finding.after_onset_s`` is: the division is
    #: between a rate and a four-decimal rate, and the readers do not do it. Measured on the
    #: 2026-09-11 feed, the record a report got the mechanism wrong from: one daemon saying a
    #: line it had said five times in 4545 s, now 115 times in 120 s, and two others 5.6× and
    #: 14× their own chatter, all three of them the word ``faster`` and nothing else. The
    #: report has always printed this figure; the prompt did not carry it.
    times_baseline: Optional[float] = None
    #: One of these lines as the daemon actually wrote it — the only place the numbers and
    #: device names the shape replaced can still be read. It is a line from the window being
    #: counted whenever there is one, so its stamp agrees with the counts beside it.
    example: str = ""
    first_mono_s: Optional[float] = None
    last_mono_s: Optional[float] = None
    #: Other shapes this daemon wrote at the same moments, each with its own count in this
    #: window. linuxptp stamps the seven lines of one delay calculation with one timestamp,
    #: so those are seven shapes moving as one thing; ranked separately they took four of a
    #: record's six slots to say it four times. This entry holds the slot and names them.
    with_lines: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Finding:
    """One rule that fired, with the numbers it fired on.

    ``rule`` is the grade's reason and travels with the grade so that a later stage
    can disagree with the reasoning explicitly instead of quietly relabelling the
    severity. ``fields`` holds measured values only — no adjectives, no ranking, no
    suggested cause. Deciding what the numbers mean is the analyst's job and giving
    it away here would make the detector's output impossible to audit.
    """

    rule: str
    severity: Severity
    process: str
    since_mono_s: float
    still_true: bool
    #: Where this finding sits on the incident's own clock: ``since_mono_s`` minus the
    #: incident's ``onset_mono_s``, so 0.0 means this is the departure the incident
    #: started with. Derived, and stored anyway, because the subtraction is between two
    #: six-digit floats and the readers get it wrong. Measured over the 2026-09-11 sweep:
    #: three of its fourteen incidents were reported as a daemon restart breaking the
    #: servo, and in the two where that was wrong the record's own timestamps put the
    #: restart 13.7 s and 12.1 s AFTER the silence it was said to have caused, and those
    #: incidents' second restarts 285 s after it. The report already prints this figure
    #: in its ``started`` column; the prompt the cause was written from did not have it.
    after_onset_s: Optional[float] = None
    fields: Mapping[str, Any] = field(default_factory=dict)
    evidence_refs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Cadence:
    """How much of a daemon's periodic output arrived, and the worst silence in it.

    A daemon that is not running writes nothing, and every rule in this pipeline reads that
    as one of the things it grades: no samples to grade, silence past its grace, a servo
    that never locked. None of them states the plainest fact about it — that a daemon due to
    print once a second printed twelve times in two minutes. On the CPU-contention case of
    the 2026-09-11 sweep (``inc-502adc3f``) that WAS the fault, on both daemons at once, and
    what the record carried was ``samples: 0`` twice: true, and read as "unlocked". The
    report named a grandmaster that had never stopped transmitting.

    Which is why ``due`` comes from the profile's ``sample_interval_s`` and never from the
    window's own lines. A cadence inferred from a starved daemon's own spacing says it wrote
    exactly as often as it wrote.

    ``seen`` counts the periodic output — samples and summaries — and ``lines`` counts
    everything, because a daemon can be talkative and produce nothing gradeable (a port
    flapping) or quiet and healthy (a servo with a long summary interval). Two numbers, so
    neither has to stand for both. ``due`` is the denominator of ``seen`` only: measured on
    this station's own feed, a healthy ``ptp4l`` writes about three lines per sample and
    ``phc2sys`` one, so ``lines`` is a count to compare with the same daemon's past — which
    is what ``wrote`` in the record is for — and not a fraction of anything here.

    ``longest_silence_s`` is a real gap between two of this daemon's own lines, dated from
    the last one before the window when the window opens mid-silence, and not clipped to the
    window: a daemon quiet for an hour is quiet for an hour, not for 120 s.
    ``silence_ended_mono_s`` is absent when the longest silence is the one still running.

    ``silence_spans_restart`` is the difference between a daemon that was starved and one
    that was replaced, and it is not a diagnosis: a restart marker in the gap is a thing the
    daemon printed, and which of the two it makes is the reader's to say. On the same sweep
    it is what separates the two cases that look identical here — a station whose daemons
    both went quiet for half an hour with no restart between them, and one whose ptp4l was
    killed and came back.
    """

    #: Everything this daemon wrote inside the window, gradeable or not.
    lines: int
    #: Its periodic output inside the window: samples and summaries.
    seen: int
    #: How many samples the profile says were due over the part of the window this daemon
    #: existed for. Absent when the profile declares no interval for it.
    due: Optional[int] = None
    longest_silence_s: float = 0.0
    silence_ended_mono_s: Optional[float] = None
    silence_spans_restart: bool = False
    #: The named lines this daemon wrote in the window that are not its periodic output,
    #: tallied by kind. ``lines`` already says a mute daemon was talking; this says what
    #: about. Measured on the 2026-09-11 feed, the case where ``phc2sys`` produced no
    #: sample for 280 s: it printed ``Waiting for ptp4l...`` 255 times in those seconds,
    #: which is a daemon naming its own fault, and the record carried the sentence "still
    #: writing other lines" and not one of them. Every report on that incident blamed the
    #: restart of the sibling that came 12 s AFTER the silence began.
    #:
    #: Bounded by the parser's vocabulary of named lines, not by the log: a daemon that
    #: repeats one line ten thousand times adds one entry with a count in it.
    notices: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ServoState:
    """Where one daemon's clock stood in this window, whether a rule fired on it or not.

    The record used to describe only what broke. Every daemon that broke nothing appeared
    as a number in ``counts`` — ``processes_reporting_no_findings: 1`` — and the guide tells
    a reader not to read a missing measurement as a healthy one, correctly, so the reader was
    left with one servo's numbers and no way to place them. Each of these daemons servos a
    DIFFERENT pair of clocks: ``ptp4l`` holds the NIC's clock to the master, ``phc2sys``
    holds the system clock to the NIC's. Which of the two moved is the first question about
    any offset, and it is answered by the pair of lines, never by one of them.

    Measured on the 2026-09-11 feed: six of its fourteen incidents were an injected second
    writer on the system clock, and in the plainest of them ``phc2sys`` was 7.9 ms out while
    ``ptp4l`` was writing 8 ns delays through the whole window. The record carried the 7.9 ms
    and not the 8 ns, and the report concluded "a discrete jump or failure in the phc2sys
    servo" — the only reading its material allowed.

    Numbers and no verdict: whether a median inside budget is good news depends on what else
    is true, and that is the reader's call. The budget itself is in ``limits``, once, under
    the daemon's name.
    """

    process: str
    #: What this daemon servos, from the profile — ``network_servo``, ``system_clock``. The
    #: pair of clocks the offsets below are between, without which they are just numbers.
    #: It lives here and no longer in ``limits``: a role is a fact about one daemon, and
    #: this is the line about one daemon.
    role: str
    #: How many post-lock samples the two offsets below are over: the newest ones, the same
    #: slice the profile's budget rule grades (``breach_of_last``), all of them when the
    #: daemon produced fewer. The newest and not the whole window, because a window is two
    #: minutes and a fault that starts inside it moves a minority of the samples — measured
    #: over all of them, a daemon 4 ms out for the last minute had a median of 293 ns, which
    #: is the healthy majority reported as the state of the station. Both daemons sample at
    #: about the same rate, so their slices cover the same seconds and remain comparable,
    #: which is this line's only job. ``0`` with a daemon that logged is the measurement that
    #: matters: nothing gradeable, and the offsets are absent rather than good.
    samples: int
    median_abs_offset_ns: Optional[float] = None
    worst_abs_offset_ns: Optional[float] = None
    #: The daemon's own servo word from its last sample — linuxptp's ``s0``/``s1``/``s2``,
    #: where 2 is locked and holding. From the last sample it printed, gradeable or not, and
    #: so the one field here that can be present when ``samples`` is 0: a daemon still
    #: settling after a restart has produced nothing to grade and has nonetheless said where
    #: it thinks it is, and that sentence is most of the news about it.
    servo: Optional[int] = None
    #: What this daemon delivered against what it owed, and its worst silence. See
    #: ``Cadence``. It rides here and not in a block of its own because the reading it makes
    #: possible is a comparison BETWEEN the daemons — one late is a daemon, both late in the
    #: same seconds is the host they share — and this is already the one place in the record
    #: where every daemon has a line whether or not a rule fired on it.
    cadence: Optional[Cadence] = None


@dataclass(frozen=True)
class Abstention:
    code: AbstentionCode
    subject: str
    detail: str = ""
    #: True when the gap is a property of how this station logs, not of the moment: a
    #: ptp4l that prints rms SUMMARIES carries no servo state in any line, so NO_SAMPLES and
    #: NEVER_LOCKED hold on every tick of every incident. Still said — the grade really is
    #: missing — but it is no reason to measure the station again on every record.
    standing: bool = False


@dataclass(frozen=True)
class Attestation:
    """What produced this document, so a mismatch is detectable rather than silent."""

    schema_version: str = SCHEMA_VERSION
    schema_hash: str = ""
    guide_sha: str = ""
    detector: str = ""
    profile_id: str = ""


@dataclass(frozen=True)
class Observation:
    """The detector's measurement of one incident at one moment.

    Emitted when the finding set CHANGES, not on a timer, and carrying the incident
    identity so that the change is an update rather than a new alarm. That is the
    whole defence against an alarm storm, and it lives here because the receiver
    cannot reconstruct it: only the detector knows whether this is the same fault it
    reported thirty seconds ago.
    """

    station: str
    incident_id: str
    signature: str
    record_seq: int
    emitted_because: Emit
    severity: Severity
    state: IncidentState
    headline: str
    onset_mono_s: float
    timebase: Timebase
    scope: Scope
    schema_version: str = SCHEMA_VERSION
    supersedes: Optional[str] = None
    last_change_mono_s: Optional[float] = None
    #: The worst this incident ever was, which ``severity`` deliberately is not.
    #: ``severity`` is the station's state NOW — a closed record is INFO because the
    #: fault is over — and a reader who has only that reads the last record of a
    #: four-minute outage as an informational note about a healthy station. That report
    #: was written, read, and believed. Absent while the peak is the current severity.
    peak_severity: Optional[Severity] = None
    #: Which record of this incident was that worst one. Not decoration: the evidence
    #: worth reading about a fault was gathered while the fault was happening, and the
    #: closing record's own tools ran on a station that had already recovered. This is how
    #: a reader — or an analyst — gets from the last record to the measurements that
    #: explain it. Absent for the same reason ``peak_severity`` is.
    peak_record_seq: Optional[int] = None
    #: The last moment any finding of this incident was still true. The fault was over
    #: from here on, so this — not the record's own timestamp — is when the station
    #: recovered: a finding keeps being true until its evidence ages out of the rolling
    #: window, and a closing record is emitted after that. Only the headline used to carry
    #: the number, as prose, which left every later stage unable to say when the outage
    #: ended or how long it lasted. Absent while the incident is open, because nothing
    #: has recovered yet.
    recovered_mono_s: Optional[float] = None
    findings: Tuple[Finding, ...] = ()
    cleared: Tuple[Finding, ...] = ()
    #: One line per daemon that logged in this window, fired or not. Small, always present,
    #: and the last thing a renderer gives up: it is what makes a single daemon's offsets
    #: readable at all. See ``ServoState``.
    servos: Tuple[ServoState, ...] = ()
    abstentions: Tuple[Abstention, ...] = ()
    evidence: Tuple[EvidenceLine, ...] = ()
    #: What the daemons wrote that no rule measures, counted by shape against their own
    #: past. Always present, incident or not: it is the material the evidence stage picks
    #: tools from and the analyst names a cause from, and it is the only part of the record
    #: that can carry a fault nobody has written a rule for yet.
    wrote: Tuple[LineShape, ...] = ()
    questions: Tuple[str, ...] = ()
    limits: Mapping[str, Any] = field(default_factory=dict)
    counts: Mapping[str, int] = field(default_factory=dict)
    attestation: Attestation = field(default_factory=Attestation)


@dataclass(frozen=True)
class EvidenceItem:
    """One tool call: what was asked, what came back, and whether it was still true.

    ``incident_open_at_capture`` is the field that stops a correct measurement from
    becoming a wrong conclusion. A packet capture run four minutes after a link was
    restored reports a healthy link, which is true and says nothing about the fault;
    without this flag an analyst reads it as "the fault never happened".

    There is deliberately no argv here. The tool name and its validated arguments are
    the auditable part; the command line is not evidence and reproducing it in the
    record is how an operator's own injected change ends up quoted back as a symptom.
    """

    tool: str
    reason: str
    requested_by: str
    status: EvidenceStatus
    args: Mapping[str, Any] = field(default_factory=dict)
    started_mono_s: Optional[float] = None
    duration_s: Optional[float] = None
    incident_open_at_capture: Optional[bool] = None
    summary: str = ""
    raw_bytes: int = 0
    redactions: int = 0
    #: Not measured for this record: the same call answered for record ``reused_from_seq``
    #: of this incident, nothing that asks for it is new since, and that answer is still
    #: fresh. The fields above are THAT measurement's, its time included — a reader sees
    #: when it was taken, and the station is not asked the same question twice a minute.
    reused_from_seq: Optional[int] = None


@dataclass(frozen=True)
class EvidenceBundle:
    """One round of evidence, keyed to the observation it answers.

    Keyed to ``observation_seq`` and not just to the incident: evidence gathered for
    the first report of a fault answers a different question than evidence gathered
    after the analyst asked for more, and a bundle that cannot say which observation
    it belongs to cannot be placed on the timeline.
    """

    incident_id: str
    observation_seq: int
    produced_by: str
    items: Tuple[EvidenceItem, ...] = ()
    agent: str = ""
    counts: Mapping[str, int] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class Citation:
    kind: Provenance
    ref: str
    note: str = ""


#: Which side of the link a cause puts the fault on, and which layer of it. Two closed
#: lists rather than free text, because a sentence can be read as any of them and a field
#: cannot: measured over the 2026-09-17 sweep, the reports that named nothing an operator
#: could act on were the ones where this was left implicit — "a transient physical path
#: change or network instability" is every end and every layer at once. A cause that cannot
#: answer both is not thereby wrong; it is a cause held at ``low``, saying so.
CAUSE_ENDS = ("this host", "the wire", "the master", "unknown")
CAUSE_LAYERS = ("configuration", "the wire", "the servo", "the host", "unknown")

#: The answer that is not one, and the only value either field may hold without a report
#: also saying in ``unresolved`` what could not be answered.
FRAME_UNKNOWN = "unknown"


@dataclass(frozen=True)
class Cause:
    """A candidate cause, its confidence, and what would settle it.

    ``discriminator`` is the field that makes a report actionable rather than
    plausible: it names the observation that would separate this candidate from the
    others, which is what an engineer at 3 a.m. actually needs.

    ``end`` and ``layer`` are that same demand made answerable in one word each: see
    ``CAUSE_ENDS``. They default to ``unknown`` so that a report written before this
    contract, or by an analyst that skipped them, still reads.
    """

    statement: str
    confidence: str
    citations: Tuple[Citation, ...] = ()
    discriminator: str = ""
    end: str = FRAME_UNKNOWN
    layer: str = FRAME_UNKNOWN


@dataclass(frozen=True)
class KbSearch:
    """One knowledge base asked for precedent about one record, and how it answered.

    Kept per knowledge base because the three outcomes a reader has to tell apart look
    identical from the notes alone: nothing matched, the corpus was unreachable, and the
    corpus answered and the prompt budget dropped what it said. Before this the report
    could only say which notes were given, and "none" meant all three.
    """

    kb: str
    #: What was asked, verbatim — for a retriever, the sentence that was embedded. It is
    #: generated from the record's structure and never from its headline, so the same
    #: fault on two stations asks the same question.
    query: str = ""
    returned: int = 0
    #: Why nothing came back when something should have. Empty when it answered.
    error: str = ""


@dataclass(frozen=True)
class KbUse:
    """One retrieved note, and what became of it in this report.

    ``given`` is whether the analyst actually read it: a note the search returned and the
    prompt budget then dropped is listed, so a reader can see it existed, and is never
    presented as something the report was written from. ``excerpt`` is the text the
    analyst was shown, byte for byte, so "the report used PTP Knowledge" is a claim a
    reader can check rather than take on trust.
    """

    doc_id: str
    kb: str = ""
    title: str = ""
    score: Optional[float] = None
    given: bool = False
    excerpt: str = ""
    #: Which causes cite it, 1-based, in report order.
    cited_by: Tuple[int, ...] = ()
    #: The analyst's own reading of the note: does it describe this incident's mechanism,
    #: and what does it add. ``applies`` is ``None`` when the analyst said nothing.
    applies: Optional[bool] = None
    reading: str = ""


@dataclass(frozen=True)
class Report:
    """The deliverable, and the only document allowed to contain an opinion.

    It carries the detector's severity beside its own. An analyst that disagrees says
    so in ``disagreement`` and the original grade stays visible: the deterministic
    grade is reproducible and the opinion is not, so overwriting the reproducible one
    with the opinion would make the disagreement undiscoverable later.
    """

    incident_id: str
    observation_seq: int
    analyst: str
    detector_severity: Severity
    analyst_severity: Severity
    summary: str
    generated_mono_s: Optional[float] = None
    agrees_with_detector: bool = True
    disagreement: str = ""
    timeline: Tuple[str, ...] = ()
    causes: Tuple[Cause, ...] = ()
    checks_next: Tuple[str, ...] = ()
    unresolved: Tuple[str, ...] = ()
    evidence_requested: Tuple[str, ...] = ()
    kb_docs: Tuple[str, ...] = ()
    #: Notes the search DID return and the prompt budget then dropped. Separate from
    #: ``kb_docs`` because a note the analyst never saw must not be listed as one it was
    #: given, and separate from silence because "nothing matched" would send a reader
    #: looking for a corpus that is there and was crowded out.
    kb_dropped: Tuple[str, ...] = ()
    #: Measurements in this incident that the causes above do not explain, or that argue
    #: against the first of them. The section of a report that keeps a confident answer
    #: honest: a fault nobody has written a rule for shows up first as a fact that fits
    #: none of the readings, and a report with no place to put it drops it.
    contradictions: Tuple[str, ...] = ()
    #: How each knowledge base answered, and every note it returned. ``kb_docs`` and
    #: ``kb_dropped`` are the same notes as ids only, kept for older readers.
    kb_searches: Tuple[KbSearch, ...] = ()
    kb: Tuple[KbUse, ...] = ()
    schema_version: str = SCHEMA_VERSION


#: What a cause may claim about itself, best first. Named here rather than in the analyst
#: because two readers rank on it: the validator that lowers a confidence, and
#: ``Envelope.earlier_causes`` below, which drops the last one.
CONFIDENCE = ("high", "medium", "low", "unsupported")

_CONFIDENCE_RANK = {value: index for index, value in enumerate(CONFIDENCE)}


@dataclass(frozen=True)
class PriorCause:
    """A cause named for an EARLIER record of this same incident.

    Not a wire document — derived from the reports already in the envelope, so it is
    absent from ``schema_hash`` and nothing serializes it as itself. It exists because of
    what a closing record is: a measurement of a station that has already recovered. The
    analyst reading one has no fault in front of it, and the report it writes is the one
    an operator opens first and often only. Every closing report of the 2026-09-11 sweep
    proved it — the record that had named the wrong domain graded CRITICAL at its peak,
    and the closing report of the same incident said the master had become unavailable.
    The diagnosis was in the envelope the whole time, one document earlier.

    So the cause travels forward WITH its provenance: which record it was formed for, how
    that record was graded, whether it was the worst one, and which analyst said it. A
    carried cause presented as this record's own finding would be a different lie from
    the one this fixes.
    """

    record_seq: int
    #: The grade of the record the cause was formed for, not of the incident. A cause
    #: named on a CRITICAL record is a different claim from one named on the quiet tail.
    severity: Severity
    at_peak: bool
    analyst: str
    cause: Cause


#: How many sightings of ONE rule on ONE daemon the incident's history may carry.
_EARLIER_PER_RULE = 2


@dataclass
class Envelope:
    """Everything known about one incident, in the order it became known."""

    observations: list = field(default_factory=list)   # list[Observation]
    bundles: list = field(default_factory=list)        # list[EvidenceBundle]
    reports: list = field(default_factory=list)        # list[Report]

    @property
    def latest(self) -> Optional[Observation]:
        return self.observations[-1] if self.observations else None

    @property
    def state(self) -> IncidentState:
        obs = self.latest
        return obs.state if obs else IncidentState.CLOSED

    def record(self, seq: int) -> Optional[Observation]:
        """The record a report or a bundle names by its seq, or None if it is not here."""
        return next((o for o in self.observations if o.record_seq == seq), None)

    def bundles_for(self, seq: int) -> Tuple[EvidenceBundle, ...]:
        return tuple(b for b in self.bundles if b.observation_seq == seq)

    def bundles_about(self, observation: Observation) -> Tuple[EvidenceBundle, ...]:
        """The evidence that describes this record's fault, not only this record's tick.

        A record emitted after the worst is over — the closing one above all — plans its
        tools against the findings that are still true, which by then are none. Its own
        bundle is therefore a measurement of a station that is already well, and a reader
        or an analyst given only that has nothing to explain the incident with.

        So the peak record's bundle comes too. Two bundles and not the whole incident on
        purpose: each one has a floor in the prompt budget, and nine of them do not fit in
        any prompt this pipeline can afford. The last resort is everything measured up to
        this record, for a record that has no bundle of its own at all — up to, because an
        envelope loaded whole from a store also holds what came after, and a replay that
        let it in would score an analyst on evidence no live analyst ever had.
        """
        own = self.bundles_for(observation.record_seq)
        peak = self.worst_seq(observation)
        extra = (self.bundles_for(peak)
                 if peak is not None and peak != observation.record_seq else ())
        return (own + extra) or tuple(b for b in self.bundles
                                      if b.observation_seq <= observation.record_seq)

    def worst_seq(self, observation: Observation) -> Optional[int]:
        """Which record of this incident measured the fault at its worst.

        The detector's own ``peak_record_seq`` first: it is what the detector saw live,
        across records this envelope need not hold. It is absent whenever the peak was
        never carried to the record asking — a replay that begins in the middle of an
        incident, a detector that started after the onset, and five of the twelve incidents
        stored on 2026-09-11 — and then a closing record loses the peak's evidence at the
        one moment the whole point is to have it.

        Derived from the grades already in the envelope, which is a lookup and not a second
        opinion: worst grade wins, earliest of a tie, and only if it is worse than the
        record asking. That last condition is the detector's own rule for the field, so the
        two answers cannot disagree about whether there was a worse moment at all.

        Only EARLIER records count. A record cannot have a peak that had not happened yet
        when it was written, and an envelope loaded whole from a store holds the records
        that came after it: a replay that let those in would hand the analyst of record 2
        the evidence of record 5, which no live analyst ever had.
        """
        if observation.peak_record_seq is not None:
            return observation.peak_record_seq
        worse = [o for o in self.observations
                 if o.record_seq < observation.record_seq
                 and o.severity.rank > observation.severity.rank]
        if not worse:
            return None
        return min(worse, key=lambda o: (-o.severity.rank, o.record_seq)).record_seq

    def earlier_findings(self, observation: Observation,
                         limit: int = 6) -> Tuple[Tuple[int, Finding], ...]:
        """What this incident showed before, that its current record no longer can.

        A record states what the detector's rolling window holds, which is right for a
        grade and blinding for a diagnosis. Four minutes into the wrong-domain injection
        the window had scrolled past the line that named the domain, so the live record
        said "ptp4l restarted 5 s ago and moved to domain 24" — true, and read by the
        analyst as the fault rather than as the repair. The earlier records of the same
        incident are still in the envelope; nothing but the lookup was missing.

        One entry per EVENT — the rule, the daemon and when it started being true — and
        only events the record does not already carry, because a repetition of what is in
        front of the reader teaches nothing and costs prompt. Keyed on the onset and not on
        the rule alone for the reason the whole method exists: the record at that moment
        held a ``config_changed`` of its own, the revert, and a key that could not tell two
        domain changes apart would drop the one that caused the incident. Earliest first,
        because that is the order in which a cause precedes its consequences.
        """
        def key(finding: Finding) -> Tuple[str, str, float]:
            return (finding.rule, finding.process, round(finding.since_mono_s, 3))

        now = {key(f) for f in (*observation.findings, *observation.cleared)}
        first: Dict[Tuple[str, str, float], Tuple[int, Finding]] = {}
        for other in self.observations:
            if other.record_seq >= observation.record_seq:
                continue
            for finding in (*other.findings, *other.cleared):
                if key(finding) in now or key(finding) in first:
                    continue
                first[key(finding)] = (other.record_seq, finding)
        history = sorted(first.values(), key=lambda pair: pair[1].since_mono_s)
        # A rule may re-date itself while its fault continues — one long reference loss
        # can be sighted at four onsets as the announce timeouts pile up — and a history
        # that let one rule fill it would push the other daemons' events out of a list this
        # short. Two per rule keeps the second DIFFERENT event, which is how the injected
        # domain change and the revert both survive.
        seen: Dict[Tuple[str, str], int] = {}
        kept: List[Tuple[int, Finding]] = []
        for seq, finding in history:
            shape = (finding.rule, finding.process)
            if seen.get(shape, 0) >= _EARLIER_PER_RULE:
                continue
            seen[shape] = seen.get(shape, 0) + 1
            kept.append((seq, finding))
        return tuple(kept[:limit])

    def earlier_causes(self, observation: Observation,
                       limit: Optional[int] = None) -> Tuple[PriorCause, ...]:
        """What this incident was already diagnosed as, before the record in hand.

        The reports of one incident are in the envelope beside its records, and until this
        existed nothing read them: every stage looked at the newest report only. That is
        the right document to look at while a fault is live and the wrong one afterwards,
        because a fault ends and the analysis of it does not travel with the recovery.

        Ranked, not merely listed, and by how strong each diagnosis is: the most confident
        first — a confidence the validator has already lowered for a cause nothing on this
        station measured — then the most severely graded record, then the peak. The peak
        used to come first whatever it said, and on the 2026-09-24 sweep that put the
        worst record's ``medium`` guess ("phc2sys was restarted outside systemd") over a
        ``high`` diagnosis four records later of the same CRITICAL incident ("phc2sys runs
        in a domain its ptp4l does not"), which was the fault. Seven records of that
        incident were CRITICAL; the first of them is the peak by the record's grade, and it
        was written with the least evidence of any.

        ``unsupported`` is dropped entirely: the confidence means nothing in the incident
        supported it, and carrying a guess forward into the report that outlives the fault
        is how a guess becomes history. A statement the record in hand already makes is
        dropped too — it is in front of the reader.
        """
        peak = self.worst_seq(observation)
        graded = {o.record_seq: o for o in self.observations}
        already = {_claim(c.statement) for r in self.reports
                   if r.observation_seq == observation.record_seq for c in r.causes}
        found: Dict[str, PriorCause] = {}
        for report in self.reports:
            if report.observation_seq >= observation.record_seq:
                continue
            record = graded.get(report.observation_seq)
            for cause in report.causes:
                claim = _claim(cause.statement)
                if not claim or cause.confidence == CONFIDENCE[-1]:
                    continue
                if claim in already or claim in found:
                    continue
                found[claim] = PriorCause(
                    record_seq=report.observation_seq,
                    severity=(record.severity if record is not None
                              else report.detector_severity),
                    at_peak=peak is not None and report.observation_seq == peak,
                    analyst=report.analyst, cause=cause)
        ranked = sorted(found.values(),
                        key=lambda p: (_CONFIDENCE_RANK.get(p.cause.confidence,
                                                            len(CONFIDENCE)),
                                       -p.severity.rank, not p.at_peak, p.record_seq))
        # One per record before a second from any of them. A reader taking the top three
        # of a long incident should be reading three moments of it, not the peak record's
        # whole answer — the peak's second-best cause is worth less than another record's
        # best, and on the eighteen-record incident of the 2026-09-11 sweep the ranking
        # alone spent two of three slots inside one report.
        widest: List[PriorCause] = []
        again: List[PriorCause] = []
        seen: set = set()
        for prior in ranked:
            (again if prior.record_seq in seen else widest).append(prior)
            seen.add(prior.record_seq)
        spread = widest + again
        return tuple(spread if limit is None else spread[:limit])


def _claim(statement: str) -> str:
    """A cause statement reduced to what makes it the same claim twice.

    Punctuation, case and backticks differ between two records that named one fault; the
    words do not. This is not a synonym matcher and is not meant to be — a model that
    rewords its own conclusion gets both wordings carried, which is verbose and honest.
    """
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", statement.lower()).split())


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

#: How far outside a record's own window a reading may fall and still plausibly come
#: from the same clock. Generous on the late side: evidence is gathered after the record.
_BEFORE_S = 60.0
_AFTER_S = 900.0


def on_the_same_clock(observation: Observation, mono_s: Optional[float]) -> bool:
    """Whether a monotonic reading may be compared with this record's timestamps.

    A tool's timestamp comes from the machine that ran the tool. On a station that is
    the same clock the daemons stamp their logs with, so the two are directly
    comparable; replaying somebody else's log on another box, it is not, and a
    difference of weeks sorts every measurement to the end of the timeline while
    looking like a perfectly ordinary number.

    A band around the record's own window is enough to decide it: two clocks that are
    not the same clock are never nearly the same, and boot ids are not available on
    every document that carries a time.
    """
    if mono_s is None:
        return False
    return (observation.scope.window_from_mono_s - _BEFORE_S <= mono_s
            <= observation.timebase.captured_mono_s + _AFTER_S)


#: Outcomes that mean nothing was learned, as against "nothing was there". ``EMPTY`` is
#: deliberately not one of them: a capture that returned no packets measured a silent
#: master. Shared because four stages ask the same question of a bundle — which tools are
#: holes in the evidence — and a fifth spelling of the tuple is a stage quietly
#: disagreeing with the others about what was measured.
BLIND_STATUSES = (EvidenceStatus.NOT_RUN, EvidenceStatus.DENIED, EvidenceStatus.ERROR,
                  EvidenceStatus.TIMEOUT)


def unusable(item: EvidenceItem) -> str:
    """One wording for "this tool produced nothing usable", shared by every stage.

    Both the analyst and the report walk the bundles looking for the same holes, and two
    stages wording one hole two ways puts two bullets under *Not measured, not known* —
    which a reader counts as two problems and an engineer chases twice. Sharing the
    sentence makes the duplicate detectable by comparing strings, which is the only
    de-duplication that keeps working when a model writes one of them.
    """
    return f"`{item.tool}` produced nothing usable ({item.status.value}): {item.summary}"


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def signature_for(findings, abstentions=()) -> str:
    """A fingerprint of the SHAPE of a fault, with none of its magnitudes.

    Three jobs, one field. The receiver uses it to recognise a re-report of the same
    fault; the knowledge base uses it to retrieve past cases, which only works if
    two stations with the same failure produce the same signature; and the detector
    uses a change in it to decide that something new happened. All three break if
    magnitudes go in, because an offset of 812 ns and one of 913 ns are the same
    fault.
    """
    parts = sorted(f"{f.rule}@{f.process}" for f in findings)
    parts += sorted(f"abstain:{a.code.value}@{a.subject}" for a in abstentions)
    return "sig-" + _digest("|".join(parts))


def incident_id_for(station: str, boot_id: str, signature: str,
                    first_seen_mono_s: float) -> str:
    """Identity of one OCCURRENCE, so a re-report updates and a relapse does not.

    The onset is bucketed to whole seconds rather than used raw: the detector refines
    its estimate of when a fault started as more of it becomes visible, and an id
    that moved with every refinement would split one incident into several.
    """
    seed = f"{station}|{boot_id}|{signature}|{int(first_seen_mono_s)}"
    return "inc-" + _digest(seed)


def _digest(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def schema_hash() -> str:
    """A hash of the contract's own shape, for the guide to name.

    Cheap insurance against the failure mode where an agent's system prompt describes
    fields that no longer exist: the reader compares this against the hash baked into
    its guide and refuses rather than interpreting a renamed field by position.
    """
    shape = []
    for cls in (Timebase, Scope, EvidenceLine, LineShape, Finding, Cadence, ServoState,
                Abstention, Attestation, Observation, EvidenceItem, EvidenceBundle,
                Citation, Cause, KbSearch, KbUse, Report):
        shape.append(cls.__name__ + ":" + ",".join(f.name for f in fields(cls)))
    for enum_cls in (Severity, AbstentionCode, EvidenceStatus, Provenance,
                     IncidentState, Emit):
        shape.append(enum_cls.__name__ + ":" +
                     ",".join(m.value for m in enum_cls))
    return _digest("\n".join(shape))


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------

def to_dict(doc: Any) -> Dict[str, Any]:
    """Encode a document, dropping empties.

    Empty tuples and maps are removed because they cost bytes in a prompt and carry
    no information that ``counts`` does not carry better. The rule is safe only
    because of the discipline stated at the top of this module: nothing in this
    contract expresses a fact by being an empty list.
    """
    encoded = _encode(doc)
    if not isinstance(encoded, dict):
        raise TypeError(f"not a document: {type(doc).__name__}")
    return encoded


def dumps(doc: Any, indent: Optional[int] = None) -> str:
    """The one serializer, so that what is measured is what is sent.

    Compact by default. Default separators cost a byte and a token per key, and a
    payload measured with one spacing and delivered with the other is a budget that
    silently does not hold.
    """
    d = doc if isinstance(doc, dict) else to_dict(doc)
    if indent is None:
        return json.dumps(d, separators=(",", ":"), sort_keys=False)
    return json.dumps(d, indent=indent, sort_keys=False)


def from_dict(cls, data: Mapping[str, Any]):
    """Decode, tolerating unknown keys and missing optional ones.

    Forward tolerance is deliberate: the base station and the SMO are upgraded on
    different days, and a receiver that rejects a document because it gained a field
    turns a schema change into an outage. Every field that can have a default has
    one, so an older reader keeps working on a newer document.
    """
    hints = get_type_hints(cls)
    kwargs = {k: _decode(hints[k], v) for k, v in data.items() if k in hints}
    return cls(**kwargs)


def loads(cls, text: str):
    return from_dict(cls, json.loads(text))


def _encode(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        out: Dict[str, Any] = {}
        for f in fields(value):
            enc = _encode(getattr(value, f.name))
            if enc is None or enc == () or enc == [] or enc == {}:
                continue
            out[f.name] = enc
        return out
    if isinstance(value, abc.Mapping):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(hint: Any, value: Any) -> Any:
    if value is None:
        return None
    origin, args = get_origin(hint), get_args(hint)
    if origin is Union:
        inner = [a for a in args if a is not type(None)]
        return _decode(inner[0], value) if inner else value
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], v) for v in value)
        return tuple(_decode(a, v) for a, v in zip(args, value))
    if origin is list:
        return [_decode(args[0], v) for v in value]
    if origin in (dict, abc.Mapping, abc.MutableMapping):
        return {k: _decode(args[1], v) for k, v in value.items()} if args else dict(value)
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        try:
            return hint(value)
        except ValueError:
            return hint[str(value).upper()]
    if isinstance(hint, type) and is_dataclass(hint):
        return from_dict(hint, value)
    if hint in (int, float, str, bool):
        return hint(value)
    return value
