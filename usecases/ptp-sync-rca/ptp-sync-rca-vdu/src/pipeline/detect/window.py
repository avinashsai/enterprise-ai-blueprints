# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The rolling state the rules read: one window per daemon, plus what they share.

Rules are pure functions of this object. Everything a rule could want to know is
computed here once — how long the daemon has been silent, whether it ever locked,
which samples are old enough to be worth grading — so that no rule keeps state of its
own and adding a rule cannot change what an existing rule sees.

Three distinctions in here exist because collapsing them produced wrong grades.

*A summary line is servo output, but it is not a sample.* linuxptp prints one line per
``summary_interval`` with an rms and a max and NO servo state in it. A daemon
configured that way is alive and gradeable for staleness while carrying nothing to
grade an offset against, so ``last_output_mono_s`` counts both kinds and ``samples``
counts only the ones with a state.

*Locked once is not locked now.* A servo's history and its present state answer
different questions: post-lock statistics only exist if it ever locked, and a lock
loss only exists if it locked and then stopped being locked.

*Nothing observed is not the same as nothing happening.* The window keeps counters
for what it saw, and callers ask about the absence explicitly rather than reading an
empty list as calm.

*A restart is a process boundary, not a gap in one process.* A daemon that stopped and
started again is a NEW servo with an empty history, and a window that carries the old
one across the boundary reports two wrong things at once: it will not say the new
instance never locked (the old one had), and it grades the new instance's pull-in
against the old one's settled floor, so a perfectly normal restart arrives as a time
error out of budget. Both were observed on the same 215 s fault.
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

from ..contracts import Cadence
from .dpll_state import DPLL_FEED, DpllState
from .profile import ProcessProfile, Profile
from .ptp_log import Event, EventKind
from .vocab import Vocabulary

LOCKED_STATE = 2   # linuxptp servo state s2

#: The port states a port holds only while it has a master: UNCALIBRATED has chosen one
#: and is calibrating against its Sync, SLAVE is following it. linuxptp enters either only
#: from the other or on the BMCA's recommendation, and the BMCA recommends SLAVE only for
#: a port whose master's announces arrived and qualified.
FOLLOWING_STATES = ("SLAVE", "UNCALIBRATED")

#: The configuration options a RECORD carries, and why each is worth its bytes. A real
#: ptp4l prints its entire configuration when it starts — 207 options, 9.7 KB on the
#: station this was measured on — and a record carrying all of it is a record whose
#: configuration block the renderer drops whole to fit the prompt of two CPU-served
#: models. So the list is short, and an option earns its place by changing how the rest
#: of the record has to be READ:
#:
#: ``domainNumber``          which domain a management request must be sent in; asked in
#:                           the wrong one, ``pmc`` answers nothing and exits 0
#: ``logAnnounceInterval``   the length of the cycle the reference-loss rule counts in
#: ``logSyncInterval``       the same, for sync
#: ``summary_interval``      whether this daemon prints samples at all, or one summary
#:                           line per interval instead — alive and ungradeable
#: ``clientOnly``            whether this daemon is meant to take time from the wire
#: ``slaveOnly``             the same option under its older name
#: ``network_transport``     L2 or UDP: what a capture on this port should expect to see
#: ``uds_address``           the socket ``pmc`` reaches, and so which daemon answers it
#: ``step_threshold``        whether an offset this size should have been stepped
#: ``first_step_threshold``  the same, for the servo's first correction
#:
#: Everything else a daemon printed is counted as ``config_other`` and left in the log,
#: which is where a reader who needs it can still find it in full.
CARRIED_OPTIONS = (
    "domainNumber", "logAnnounceInterval", "logSyncInterval", "summary_interval",
    "clientOnly", "slaveOnly", "network_transport", "uds_address",
    "step_threshold", "first_step_threshold",
)

#: Sections a configuration line can be filed under that name no device: linuxptp prints
#: its global settings under ``(null)``, and a station has one of those by definition.
GLOBAL_SECTIONS = ("(null)", "global", "")


def config_section(key: str, declared: Sequence[str] = ()) -> str:
    """Which device a printed configuration line was filed under.

    linuxptp prints ``<section>.<option>``, and BOTH halves can contain a dot: an option
    name does when it comes from a profile — ``G.8275.defaultDS.localPriority`` — and a
    section does when the port is a VLAN, ``eth0.100``. So neither end of the string is a
    reliable place to cut it, and each way of cutting invents a device out of the other
    shape: splitting on the last dot read the real m03 log's
    ``config item (null).G.8275.defaultDS.localPriority is 128`` as a port called
    ``(null).G.8275.defaultDS``. A global profile setting was then carried into the record
    as an undeclared device's setting, and it spent one of the six slots that exist for the
    real thing — a station printing several of these has no room left for its ``bad0``.

    In order: a port this profile declares, so a declared VLAN keeps its id; then the
    global marker; then the first dot, with a numeric second component folded back in
    because a number after a device name is a VLAN id and not an option.
    """
    for iface in declared:
        if key.startswith(f"{iface}."):
            return iface
    for marker in GLOBAL_SECTIONS:
        if marker and key.startswith(f"{marker}."):
            return marker
    head, dot, rest = key.partition(".")
    if not dot:
        return ""
    tail = rest.split(".", 1)[0]
    return f"{head}.{tail}" if tail.isdigit() else head

#: How many configuration items naming a device this profile does not declare a record
#: carries — per section, and over all of them.
#:
#: The option list above is a selection by option NAME, which is right for a real ptp4l
#: printing two hundred settings and wrong for exactly one case: the section. A section is
#: the port the daemon filed the setting under, so a section this station has no such
#: device for is the configuration disagreeing with the hardware, whatever the option
#: happens to be. The 2026-09-17 sweep injected precisely that — one line,
#: ``config item bad0.phc_index is -1``, a port that does not exist — and because
#: ``phc_index`` is not a carried option the entire trace of the fault in the record was
#: ``config_other`` going up by one. No report of that incident named ``bad0``.
#:
#: A couple per section, because what is worth the bytes is the NAME of the device and not
#: an inventory of what was set on it; the rest are counted like any other option.
UNKNOWN_DEVICE_PER_SECTION = 2
UNKNOWN_DEVICE_TOTAL = 6


@dataclass(frozen=True)
class Sample:
    mono_s: float
    line: str
    offset_ns: Optional[float] = None
    servo: Optional[int] = None
    freq_ppb: Optional[float] = None
    delay_ns: Optional[float] = None
    #: The message tag of the instance that printed it, "" untagged. See ``Event.instance``.
    instance: str = ""


@dataclass(frozen=True)
class Notice:
    mono_s: float
    name: str
    line: str
    port: Optional[int] = None
    instance: str = ""
    #: The device the daemon named beside the port, "" when it named none.
    iface: str = ""


@dataclass(frozen=True)
class PortChange:
    mono_s: float
    port: int
    from_state: str
    to_state: str
    reason: str
    line: str
    iface: str = ""
    instance: str = ""

    @property
    def key(self) -> "PortKey":
        return (self.instance, self.port, self.iface)


#: One port of one daemon process: (instance tag, port number, device as printed). The
#: number alone is not a port. Port numbers are unique inside ONE ptp4l process, and a
#: station running a boundary clock and a slave runs two, each with a port 1 — keyed by
#: the number, the second instance's transitions overwrote the first's state and the
#: rules read one port that was in two states at once. The device is in the key for the
#: logs that carry no tag: it is then the only thing that tells the two port 1s apart.
PortKey = Tuple[str, int, str]


def port_label(key: PortKey) -> str:
    """A port key as the daemon itself would name it: ``port 1 (eth0)``."""
    instance, port, iface = key
    name = f"port {port}" + (f" ({iface})" if iface else "")
    return f"{instance} {name}" if instance else name


#: How close two lines' stamps may be and still be the same moment. linuxptp stamps to
#: the millisecond, and the lines one event produces are microseconds apart — so either
#: the same millisecond or, across a rollover, the next.
SAME_STAMP_S = 0.0015


@dataclass(frozen=True)
class ConfigChange:
    """One option whose printed value is not the value it was printed as before.

    The most diagnostic line a linuxptp log contains and the one that reads like noise:
    a daemon restarted with a different ``domainNumber`` prints 207 configuration lines
    of which ONE differs from the 207 it printed an hour ago. Nothing downstream can
    find that by reading a record — a record carries the current value, and a stage that
    sees one record at a time cannot diff it against a record it never saw. So the diff
    is taken here, once, at the moment the line arrives.

    ``was`` and ``now`` are the daemon's own strings, unconverted: what is worth
    reporting is that the daemon's account of itself changed, not our reading of it.
    """

    mono_s: float
    process: str
    key: str          # section-qualified, as the daemon printed it: "(null).domainNumber"
    option: str       # the bare option name: "domainNumber"
    was: str
    now: str
    line: str


@dataclass
class UnknownDevice:
    """A device a configuration line named that this station has no such device for.

    Kept for the daemon's lifetime, like the configuration line itself: printed once at
    start-up, and still the answer to "which device was this daemon started on?" an hour
    later. Not trimmed with the window and deliberately not a count — ``unknown_sections``
    is the count, this is the name.

    ``next_sample_mono_s`` is the first gradeable line that daemon produced AFTER the
    naming, and it is here because it is the only thing that separates the two devices this
    list holds at once: one the daemon was started on and never worked again after, and one
    a reverted fault left behind in a configuration it has been sampling happily under ever
    since. Filled in as the samples arrive, because by the time a record is built the
    window has trimmed away the seconds the answer is in.

    ``line`` is the daemon's own sentence that named the device, kept verbatim for the same
    lifetime as the name. It is here because a record that only PARAPHRASES a measurement
    cannot be cited: the analyst's rules allow a cause to rest on an evidence ref, a rule
    id, an abstention code, a tool or a note, and prose in ``questions`` is none of those.
    With the line in hand the detector can put it in the ledger and hand the question the
    ref, which is the difference between a fact the report may conclude from and one it can
    only pass on to an operator.
    """

    process: str
    named_mono_s: float
    next_sample_mono_s: Optional[float] = None
    line: str = ""


#: The startup markers a restart can be recognised by, worst quotable line first. Both
#: date the same event to within a tenth of a second, but only one of them READS like a
#: restart: the first line of a re-printed configuration is whichever option comes first
#: in the file — "config item (null).assume_two_step is 0" — and quoting that as the
#: evidence for a restart makes a correct finding look like a parser accident.
RESTART_MARKERS = ("printed its configuration again",
                   "re-initialised its management socket")

#: How close two startup markers may be and still be one restart. A daemon start prints
#: its configuration and then initialises its ports, tenths of a second apart and in that
#: order, so both markers describe one event; nothing restarts twice inside this.
#:
#: Measured from the PREVIOUS MARKER, not from the first one. One start on the real
#: station printed ``(null).domainNumber`` at 8388.593 and its per-port items at 8390.456,
#: 1.86 s later, followed by two UDS ports: a start is a burst of markers with sub-second
#: gaps and no fixed length, and measured from its first line a slower start would have
#: been counted as two.
RESTART_DEDUPE_S = 2.0

#: The configuration items a running ptp4l prints again when it re-creates its SERVO, not
#: when it starts. On a SYNCHRONIZATION_FAULT (or a new master) it resets the servo and
#: prints the PI constants, the step thresholds and the frequency limit, then "Switched to
#: /dev/ptpN as PTP clock" — 1118 times in one day's log on GNRd, against one real start,
#: which prints the whole configuration first. Read as a restart, that burst fired
#: daemon_restarted on every master re-selection (the whole of case06 on 10-13 and 10-23)
#: and, as a new generation of the configuration, evicted ``domainNumber`` from the record
#: — so a wire capture finding domain 44 had no configured domain to compare it with.
SERVO_CONFIG_OPTIONS = frozenset({
    "step_threshold", "first_step_threshold", "max_frequency", "servo_offset_threshold",
    "servo_num_offset_values", "step_window", "sanity_freq_limit"})


def servo_option(option: str) -> bool:
    """Whether a printed configuration item is one a servo re-creation prints."""
    return option.startswith(("pi_", "nullf_")) or option in SERVO_CONFIG_OPTIONS


def _tag_of(event: Event) -> str:
    """The instance TAG a line carries. A tag names a configuration and survives a
    restart; a pid names one process and does not, so only the tag may key state that
    has to outlive a restart."""
    return event.instance if event.instance and event.instance != event.pid else ""


def _marker_rank(marker: str) -> int:
    return RESTART_MARKERS.index(marker) if marker in RESTART_MARKERS else -1


def _took_the_role(change: PortChange) -> bool:
    """A port that had no master, leaving on the announce receipt timeout.

    A timeout is a lost master only on a port that had one. A port that may serve starts
    in LISTENING and leaves it on the SAME reason: ``LISTENING to MASTER on
    ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES`` is a grandmaster, or a boundary clock's downstream
    port, taking the master role because nothing better announced, which is its job, and
    PASSIVE leaves for MASTER the same way. A slave-only port stays LISTENING on the same
    event, and linuxptp prints no transition for that. Counted as losses, these timeouts
    put ``reference_lost`` on seven of 44 customer captures: seven stations assuming the
    grand master role at each start, not one of whose timeouts left SLAVE or UNCALIBRATED.
    """
    return (change.reason == "ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES"
            and change.from_state not in FOLLOWING_STATES)


def _same_stamp(queue: Sequence, mono: float):
    """The newest entries of a time-ordered queue written in the same moment as ``mono``."""
    for item in reversed(queue):
        if abs(mono - item.mono_s) > SAME_STAMP_S:
            return
        yield item


class ProcessWindow:
    """One daemon's recent past, trimmed to the detector's window."""

    def __init__(self, profile: ProcessProfile, window_s: float) -> None:
        self.profile = profile
        self.window_s = window_s
        self.first_seen_mono_s: Optional[float] = None
        self.last_seen_mono_s: Optional[float] = None
        #: The line written at ``last_seen_mono_s``, whatever its kind. See ``last_line``.
        self.last_seen_line = ""
        self.last_output_mono_s: Optional[float] = None
        self.last_sample_mono_s: Optional[float] = None
        self.first_lock_mono_s: Optional[float] = None
        #: The first summary line of this process: a summarising servo had updates to
        #: summarise, so it had a master. Not trimmed with ``summaries``.
        self.first_summary_mono_s: Optional[float] = None
        self.last_summary_mono_s: Optional[float] = None
        self.unlocked_since_mono_s: Optional[float] = None
        self.left_slave_mono_s: Optional[float] = None
        self.lock_losses = 0
        #: When each lock loss happened, trimmed with the window: ``lock_losses`` is every
        #: loss since the feed began, and a field that says "in the window" has to count
        #: the window, or an hour-old flap is reported beside a clean two minutes.
        self.lock_loss_times: Deque[float] = deque()
        self.restarts = 0
        #: The newest start marker of the newest restart. See ``RESTART_DEDUPE_S``.
        self.last_marker_mono_s: Optional[float] = None
        #: Every instance of this daemon that wrote in the window: tag or pid -> [first,
        #: last] stamp. See ``Event.instance`` and ``concurrent_instances``.
        self.instance_spans: Dict[str, List[float]] = {}
        #: The newest line each of those wrote, for a question to quote.
        self.instance_lines: Dict[str, str] = {}
        #: Tagged instances that have produced servo output, so that a SECOND instance
        #: starting beside a running one is its own first start and not a restart of it.
        self.output_tags: Set[str] = set()
        #: When each counted restart happened, trimmed with the window. A finding about a
        #: restart is a finding about the window it is in, and the lifetime count next to
        #: it was read as one: "restarts_seen: 3" beside "restarted 12 s ago" became "ptp4l
        #: restarts for the third time" in a report about a single restart. Both numbers
        #: are true, so both are kept — under names that say which is which.
        self.restart_times: Deque[float] = deque()
        self.last_restart_mono_s: Optional[float] = None
        self.restart_line = ""
        self.restart_marker = ""
        self.resumes = 0
        self.last_resume_mono_s: Optional[float] = None
        self.resume_gap_s = 0.0
        self.samples: Deque[Sample] = deque()
        self.summaries: Deque[Sample] = deque()
        self.notices: Deque[Notice] = deque()
        self.port_changes: Deque[PortChange] = deque()
        self.port_state: Dict[PortKey, str] = {}
        #: When each port entered the state ``port_state`` holds, and the line that put it
        #: there. Durable like the state itself: a port that went back to SLAVE three
        #: minutes ago is still back, and whether that happened after a timeout is the one
        #: thing the reference rule needs to know about it.
        self.port_entered: Dict[PortKey, Tuple[float, str]] = {}
        self.interfaces: List[str] = []
        #: When each of those was last named. The list itself is kept for the daemon's
        #: whole lifetime on purpose, and that is exactly what makes an entry in it stale:
        #: a fault that moved ptp4l to another port for four minutes leaves that port's
        #: name here for the rest of the boot. The record must not drop it — the daemon did
        #: say it — but a question about which port PTP belongs on has to be able to put the
        #: freshest sighting first and say how old each one is.
        self.interface_last_mono_s: Dict[str, float] = {}
        self.total_samples = 0
        #: When this daemon wrote ANYTHING, trimmed with the window. Every other queue here
        #: holds one kind of line, and a daemon that stops writing does not stop writing one
        #: kind: it goes quiet. Kept as bare stamps because that is all the measurement
        #: needs, and a stamp is 24 bytes against the line it came from.
        self.line_times: Deque[float] = deque()

    # -- ingest ------------------------------------------------------------
    def observe(self, event: Event) -> None:
        mono = event.mono_s
        if mono is None:
            return
        self.line_times.append(mono)
        # ``is None`` and not ``or``: mono 0.0 is a time, and it is the FIRST time in every
        # replayed file. Read as falsy, the earliest line a log has moves the daemon's first
        # sighting to its second line — which is one interval of every duration measured
        # from it, and one interval of output nothing is charged for.
        if self.first_seen_mono_s is None or mono < self.first_seen_mono_s:
            self.first_seen_mono_s = mono
        if self.last_seen_mono_s is None or mono >= self.last_seen_mono_s:
            self.last_seen_mono_s = mono
            self.last_seen_line = event.line
        if event.instance:
            span = self.instance_spans.setdefault(event.instance, [mono, mono])
            span[1] = max(span[1], mono)
            self.instance_lines[event.instance] = event.line
        tag = _tag_of(event)
        if tag and event.kind in (EventKind.SAMPLE, EventKind.SUMMARY):
            self.output_tags.add(tag)

        if event.kind is EventKind.SAMPLE:
            self._sample(mono, event)
        elif event.kind is EventKind.SUMMARY:
            self.last_output_mono_s = mono
            if self.first_summary_mono_s is None:
                self.first_summary_mono_s = mono
            self.last_summary_mono_s = mono
            self.summaries.append(Sample(
                mono, event.line,
                offset_ns=event.fields.get("rms_ns"),
                freq_ppb=event.fields.get("freq_ppb"),
                delay_ns=event.fields.get("delay_ns")))
        elif event.kind is EventKind.PORT_STATE:
            self._port(mono, event)
            if event.notice:
                self._notice(mono, event)
        elif event.kind is EventKind.NOTICE:
            self._notice(mono, event)
        elif event.kind is EventKind.CONFIG:
            # linuxptp prints its configuration once, as it starts. Printed again after
            # this daemon had already produced servo output, it is the same daemon name
            # attached to a new process — the earliest and most reliable restart marker
            # there is, ahead of the port initialisations by a few hundredths of a second.
            # Except the servo's own items, which a running ptp4l prints again whenever it
            # re-creates its servo: see ``SERVO_CONFIG_OPTIONS``.
            option = str(event.fields.get("key") or "").rsplit(".", 1)[-1]
            if servo_option(option):
                return
            self._restarted(mono, event.line, "printed its configuration again", tag)

    def _notice(self, mono: float, event: Event) -> None:
        """One named event, counted once however many lines the daemon spent on it.

        At ``-l 7`` an announce receipt timeout is two lines — ``port 1 (eth0): announce
        timeout`` and the transition whose reason it is — printed in the same millisecond
        about the same port. Both spellings have to be read, because each is the only one
        in some log, and counting both made one timeout two.

        Neither is counted when the transition is the port taking the master role
        (``_took_the_role``): the reason on that transition, and a debug line printed
        after it; ``_port`` forgets the one printed before it.
        """
        port = event.fields.get("port")
        port = int(port) if isinstance(port, (int, float)) else None
        if event.notice == "announce_timeout" and any(
                _took_the_role(change) and change.instance == _tag_of(event)
                and (port is None or change.port == port)
                for change in _same_stamp(self.port_changes, mono)):
            return
        for seen in reversed(self.notices):
            if mono - seen.mono_s > SAME_STAMP_S:
                break
            if (seen.name == event.notice and seen.instance == _tag_of(event)
                    and (seen.port is None or port is None or seen.port == port)):
                return
        self.notices.append(Notice(mono, event.notice, event.line, port,
                                   _tag_of(event), str(event.fields.get("iface") or "")))

    def _sample(self, mono: float, event: Event) -> None:
        servo = event.fields.get("servo")
        self._maybe_resumed(mono)
        sample = Sample(mono, event.line,
                        offset_ns=event.fields.get("offset_ns"),
                        servo=servo,
                        freq_ppb=event.fields.get("freq_ppb"),
                        delay_ns=event.fields.get("delay_ns"),
                        instance=_tag_of(event))
        self.samples.append(sample)
        self.total_samples += 1
        self.last_output_mono_s = mono
        self.last_sample_mono_s = mono
        if servo == LOCKED_STATE:
            if self.first_lock_mono_s is None:
                self.first_lock_mono_s = mono
            self.unlocked_since_mono_s = None
        elif self.first_lock_mono_s is not None and self.unlocked_since_mono_s is None:
            self.unlocked_since_mono_s = mono
            self.lock_losses += 1
            self.lock_loss_times.append(mono)

    def _port(self, mono: float, event: Event) -> None:
        iface = event.fields.get("iface")
        change = PortChange(mono, int(event.fields.get("port", 0)),
                            str(event.fields.get("from_state", "")),
                            str(event.fields.get("to_state", "")),
                            str(event.fields.get("reason", "")), event.line,
                            iface=str(iface or ""), instance=_tag_of(event))
        # Port 0 is the UDS port, which exists only while the process does: a physical
        # port can be re-initialised by a fault and come back in the same process, this
        # one cannot. Its second startup is a second process. A daemon with two of them —
        # ``/var/run/ptp4l`` and the read-only ``/var/run/ptp4lro`` — initialises both in
        # the same start, and ``_restarted`` folds them into one. BEFORE the state is
        # stored: a restart forgets the old process's ports, and this line is the new one's.
        if change.port == 0 and change.from_state == "INITIALIZING":
            self._restarted(mono, event.line, "re-initialised its management socket",
                            change.instance)
        self.port_changes.append(change)
        # The ``-l 7`` spelling of a timeout that lost nothing. linuxptp prints ``port 1
        # (eth0): announce timeout`` and THEN the transition the timeout causes, in the same
        # millisecond; when that transition is the port taking the master role
        # (``_took_the_role``) the debug line names the same non-event, and it was already
        # counted by the time the transition said what it was. This is how every restart
        # of a grandmaster at ``-l 7`` read as one lost master, before any of this.
        if _took_the_role(change):
            kept = []
            while self.notices and abs(mono - self.notices[-1].mono_s) <= SAME_STAMP_S:
                seen = self.notices.pop()
                if not (seen.name == "announce_timeout" and seen.instance == change.instance
                        and (seen.port is None or seen.port == change.port)):
                    kept.append(seen)
            self.notices.extend(reversed(kept))
        self.port_state[change.key] = change.to_state
        self.port_entered[change.key] = (mono, event.line)
        if change.from_state == "SLAVE":
            self.left_slave_mono_s = mono
        # ptp4l names the UDS ports after their socket PATHS — "port 0
        # (/var/run/ptp4l)" — and this list is what the evidence stage points tcpdump
        # and ethtool at. A path collected here becomes an interface the station does
        # not have, quoted in the record as one of its PTP ports.
        if iface and not str(iface).startswith("/"):
            name = str(iface)
            if name not in self.interfaces:
                self.interfaces.append(name)
            self.interface_last_mono_s[name] = mono

    def _maybe_resumed(self, mono: float) -> None:
        """A servo that had no input for a long time and is producing samples again.

        Not every restart is visible. ``phc2sys`` prints no configuration and has no
        ports, so when this station's daemons are killed together only ``ptp4l`` can be
        seen coming back — and the second process was then graded against the FIRST
        one's settled floor. That is how a textbook pull-in (84 µs, s0, s1, s2, down to
        1 µs in twelve seconds) was reported as a 23 µs time-error breach immediately
        after the operator had fixed the fault.

        Keyed on a long gap and not on the servo state, deliberately. A servo that steps
        also prints s0 again, and treating that as a fresh start would reset the settling
        floor on every step — which is exactly how a station that steps every minute
        would become ungradeable and therefore silent.
        """
        last = self.last_sample_mono_s
        if last is None:
            return
        gap = mono - last
        if gap <= max(self.profile.grace_s, 10 * self.profile.sample_interval_s):
            return
        self.resumes += 1
        self.last_resume_mono_s = mono
        self.resume_gap_s = gap
        self.first_lock_mono_s = None
        self.unlocked_since_mono_s = None

    def _restarted(self, mono: float, line: str, marker: str, tag: str = "") -> None:
        """This daemon started again, so its servo history belongs to another process.

        The lock history is dropped and nothing else is: the samples in the window are
        still what was measured, ``total_samples`` is still what was counted, and the
        silence rules still measure from the last output there was — a daemon that took
        four minutes to come back was quiet for four minutes whoever restarted it.

        A first start is not a restart. Every log begins with one, and a detector that
        reported it would open an incident on every boot and every replay. Nor is a
        tagged instance's first start beside another instance that is already running:
        that is a second process, and it is the other one's history it would erase.
        """
        if self.last_output_mono_s is None:
            return
        if tag and tag not in self.output_tags:
            return
        if (self.last_marker_mono_s is not None
                and 0.0 <= mono - self.last_marker_mono_s <= RESTART_DEDUPE_S):
            # One restart, seen again. Keep the earlier time — it is the earliest
            # evidence of the event — and the better line to quote for it.
            self.last_marker_mono_s = mono
            if _marker_rank(marker) > _marker_rank(self.restart_marker):
                self.restart_line, self.restart_marker = line, marker
            return
        self.last_marker_mono_s = mono
        self.restarts += 1
        self.restart_times.append(mono)
        self.last_restart_mono_s = mono
        self.restart_line = line
        self.restart_marker = marker
        self.first_lock_mono_s = None
        self.first_summary_mono_s = None
        self.unlocked_since_mono_s = None
        self.left_slave_mono_s = None
        for key in [k for k in self.port_state if not tag or k[0] == tag]:
            del self.port_state[key]
            self.port_entered.pop(key, None)

    def trim(self, now: float) -> None:
        cutoff = now - self.window_s
        for queue in (self.samples, self.summaries, self.notices, self.port_changes):
            while queue and queue[0].mono_s < cutoff:
                queue.popleft()
        while self.lock_loss_times and self.lock_loss_times[0] < cutoff:
            self.lock_loss_times.popleft()
        for instance in [i for i, (_, last) in self.instance_spans.items()
                         if last < cutoff]:
            del self.instance_spans[instance]
            self.instance_lines.pop(instance, None)
        # One stamp before the cutoff is kept on purpose: the gap a daemon is IN when the
        # window opens is measured from the last thing it wrote, which is older than the
        # window by definition. Dropping it would date every silence from the window edge
        # and make a daemon that has been quiet for an hour look like one quiet for 120 s.
        while len(self.line_times) > 1 and self.line_times[1] < cutoff:
            self.line_times.popleft()
        # ``last_restart_mono_s`` is deliberately NOT trimmed: it dates this process, and
        # a process older than the window is still this process. Only the count is.
        while self.restart_times and self.restart_times[0] < cutoff:
            self.restart_times.popleft()

    # -- queries -----------------------------------------------------------
    @property
    def locked_now(self) -> bool:
        return self.first_lock_mono_s is not None and self.unlocked_since_mono_s is None

    @property
    def ever_locked(self) -> bool:
        return self.first_lock_mono_s is not None

    @property
    def has_output(self) -> bool:
        return self.last_output_mono_s is not None

    @property
    def epoch_mono_s(self) -> Optional[float]:
        """When what is running NOW began — the anchor for every "for how long".

        Three things can start a daemon's history over: its first line, a restart it
        printed, and its servo producing samples again after a long gap. The newest of
        them wins, because a duration measured from anything older is a statement about a
        process or a servo that no longer exists.
        """
        candidates = [t for t in (self.first_seen_mono_s, self.last_restart_mono_s,
                                  self.last_resume_mono_s) if t is not None]
        return max(candidates) if candidates else None

    @property
    def epoch_reason(self) -> str:
        """What the epoch is, in words a report can print."""
        epoch = self.epoch_mono_s
        if epoch is None:
            return ""
        if self.last_resume_mono_s is not None and epoch == self.last_resume_mono_s:
            return f"its samples resumed after {self.resume_gap_s:.0f} s"
        if self.last_restart_mono_s is not None and epoch == self.last_restart_mono_s:
            return "it restarted"
        return "its first line"

    @property
    def lock_losses_in_window(self) -> int:
        """Lock losses inside the trimmed window — how many now, not how many ever."""
        return len(self.lock_loss_times)

    @property
    def network_port_state(self) -> Dict[PortKey, str]:
        """``port_state`` without the UDS ports, which carry management and never time.

        Port 0 is the management socket: it is initialised to LISTENING with the process
        and stays there, so after any restart every summary of "the port states" read
        LISTENING beside whatever the PTP port was doing — a station following its master
        in UNCALIBRATED was reported "port in LISTENING/UNCALIBRATED".
        """
        return {key: state for key, state in self.port_state.items() if key[1] != 0}

    def concurrent_instances(self) -> Tuple[Tuple[str, str], ...]:
        """The instances of this daemon that wrote AT THE SAME TIME in the window, each
        with the newest line it wrote there.

        Explicit where the lines say who wrote them — a tag or a pid — and only when their
        spans overlap, so that a restart (one pid stops, the next starts) is not two.
        Inferred where the lines do not: port numbers are unique inside one ptp4l process,
        so one port number changing state on two devices since the last restart is two
        processes. The UDS ports are left out of that inference, because ``port 0
        (/var/run/ptp4l)`` and ``port 0 (/var/run/ptp4lro)`` are two sockets of ONE process.

        A measurement for a question, never a verdict: two instances is how a boundary
        clock beside a slave is deployed, and it is also how a stale daemon outlives a
        reconfiguration, and nothing in the log tells those apart.
        """
        spans = sorted(self.instance_spans.items(), key=lambda item: item[1][0])
        overlapping: Set[str] = set()
        for i, (first, (_, first_last)) in enumerate(spans):
            for second, (second_first, _) in spans[i + 1:]:
                if second_first <= first_last:
                    overlapping.update((first, second))
        if overlapping:
            return tuple((name, self.instance_lines.get(name, ""))
                         for name in sorted(overlapping))
        since = self.last_restart_mono_s
        newest: Dict[PortKey, str] = {}
        for change in self.port_changes:
            if (since is None or change.mono_s >= since) and change.iface \
                    and not change.iface.startswith("/"):
                newest[change.key] = change.line
        devices: Dict[Tuple[str, int], List[PortKey]] = {}
        for key in newest:
            devices.setdefault(key[:2], []).append(key)
        return tuple((port_label(key), newest[key])
                     for _, keys in sorted(devices.items()) if len(keys) > 1
                     for key in sorted(keys))

    @property
    def restarts_in_window(self) -> int:
        """Restarts inside the trimmed window — how many times, not how many ever."""
        return len(self.restart_times)

    def cadence(self, now: float) -> Optional[Cadence]:
        """What this daemon owed the window and what it delivered. See ``Cadence``.

        ``None`` for a daemon that wrote nothing at all: an empty window is the absence
        rules measure by name, and a cadence over no lines would state it a second time
        with an invented denominator.
        """
        if not self.line_times:
            return None
        cutoff = now - self.window_s
        interval = self.profile.sample_interval_s
        # A daemon younger than the window owes only the part of it that it existed for.
        # ``is not None`` and not truthiness: a replayed log starts at mono 0.0, and a
        # daemon whose first line is the zero of its own clock would otherwise be charged
        # for the whole window it was not alive for.
        first = self.first_seen_mono_s
        began = max(cutoff, first if first is not None else cutoff)
        covered_s = max(now - began, 0.0)
        due = int(covered_s / interval) if interval and interval > 0 else None

        worst, ended, previous = 0.0, None, None
        for stamp in self.line_times:
            if previous is not None and stamp - previous > worst:
                worst, ended = stamp - previous, stamp
            previous = stamp
        # The silence a daemon is in right now is not a gap between two lines, and it is
        # the one that matters most: a station whose daemons went quiet forty seconds ago
        # is quiet NOW. It wins ties against a closed gap of the same size for the same
        # reason — the open one is still growing.
        if now - self.line_times[-1] >= worst:
            worst, ended = now - self.line_times[-1], None
        # A restart that ENDED the silence is dated just after it: the daemon comes back,
        # prints its configuration, and initialises its ports over a couple of tenths of a
        # second, so the marker this pipeline recognises can be later than the first line
        # that broke the gap. One startup's worth of tolerance — the same span two markers
        # are already treated as one event across — or a killed daemon's own return would
        # read as a daemon that was merely starved.
        broke = ended if ended is not None else now
        spans = any(broke - worst < t <= broke + RESTART_DEDUPE_S
                    for t in self.restart_times)
        return Cadence(lines=sum(1 for t in self.line_times if t >= cutoff),
                       seen=len(self.samples) + len(self.summaries), due=due,
                       longest_silence_s=round(worst, 2),
                       silence_ended_mono_s=ended, silence_spans_restart=spans,
                       notices=self.said(now))

    def said(self, now: float) -> Dict[str, int]:
        """The named non-periodic lines in the window, tallied by kind, busiest first.

        Busiest first because a reader with one line of attention should spend it on the
        thing the daemon said most, and because the tally is read as prose.
        """
        cutoff = now - self.window_s
        said: Dict[str, int] = {}
        for notice in self.notices:
            if notice.mono_s >= cutoff:
                said[notice.name] = said.get(notice.name, 0) + 1
        return dict(sorted(said.items(), key=lambda kv: (-kv[1], kv[0])))

    def restarted_within(self, now: float, window_s: float) -> bool:
        return (self.last_restart_mono_s is not None
                and 0.0 <= now - self.last_restart_mono_s <= window_s)

    def writing_without_output_for(self) -> float:
        """How long this daemon has kept writing since its last servo output.

        The difference between a daemon that died and one that is telling you why it has
        nothing to report. ``phc2sys`` waiting for a ptp4l that will never synchronise
        prints once a second for as long as it lasts, and reporting that as silence is
        how a configuration fault gets read as a crash.
        """
        if self.last_output_mono_s is None or self.last_seen_mono_s is None:
            return 0.0
        return max(0.0, self.last_seen_mono_s - self.last_output_mono_s)

    def silent_for(self, now: float) -> Optional[float]:
        if self.last_output_mono_s is None:
            return None
        return max(0.0, now - self.last_output_mono_s)

    def gradeable(self) -> Tuple[Sample, ...]:
        """Samples taken after the servo had settled from its first lock.

        Grading a servo while it is still pulling in is grading the pull-in, not the
        station: the offsets are large by design and every budget rule would fire on
        a perfectly healthy start.
        """
        if self.first_lock_mono_s is None:
            return ()
        floor = self.first_lock_mono_s + self.profile.settle_s
        return tuple(s for s in self.samples
                     if s.mono_s >= floor and s.offset_ns is not None)

    def current_samples(self) -> Tuple[Sample, ...]:
        """The samples the process running NOW produced.

        A window is 120 s wide and a restart is an instant, so for two minutes
        afterwards the deque holds both processes' work. Any question about the state of
        the daemon — which servo states it has reached, whether it has locked, how many
        measurements it has to its name — is a question about one of them.
        """
        epoch = self.epoch_mono_s
        if epoch is None:
            return tuple(self.samples)
        return tuple(s for s in self.samples if s.mono_s >= epoch)

    def notice_count(self, name: str) -> int:
        return sum(1 for n in self.notices if n.name == name)

    def last_notice(self, *names: str) -> Optional[Notice]:
        for notice in reversed(self.notices):
            if notice.name in names:
                return notice
        return None

    def last_notice_this_run(self, *names: str) -> Optional[Notice]:
        """As ``last_notice``, but nothing the previous PROCESS said counts.

        A process boundary and not the epoch: what a daemon said before its samples
        resumed is still its own account of the gap, and dropping it would throw away
        the 200 lines in which ``phc2sys`` explained what it was waiting for.
        """
        notice = self.last_notice(*names)
        epoch = self.last_restart_mono_s
        if notice is None or epoch is None or notice.mono_s >= epoch:
            return notice
        return None

    def resumed_within(self, now: float, window_s: float) -> bool:
        return (self.last_resume_mono_s is not None
                and 0.0 <= now - self.last_resume_mono_s <= window_s)

    def offsets(self) -> List[float]:
        return [abs(s.offset_ns) for s in self.gradeable() if s.offset_ns is not None]

    def delays(self) -> List[Tuple[float, float, str]]:
        return [(s.mono_s, s.delay_ns, s.line)
                for s in self.samples if s.delay_ns is not None]

    def freqs(self) -> List[Tuple[float, float, str]]:
        return [(s.mono_s, s.freq_ppb, s.line)
                for s in self.samples if s.freq_ppb is not None]

    def last_line(self) -> str:
        """The newest line this daemon wrote, of any kind: the one ``last_seen_mono_s`` dates.

        It was the last entry of whichever of four queues came last in a fixed order, so a
        port change from start-up was quoted as "the last line" beside a stamp two minutes
        newer, and a daemon that wrote only lines no rule grades — a ptp4l printing ``delay
        timeout`` beside a healthy phc2sys — had no last line at all, and the finding that
        falls back on this one to quote something quoted nothing.
        """
        return self.last_seen_line


class Stream:
    """Every daemon in the profile, plus the facts that belong to the station.

    Processes absent from the profile are still parsed and counted — a log carrying a
    daemon nobody declared is a profile error worth seeing — but they are not graded,
    because there is nothing to grade them against.
    """

    def __init__(self, profile: Profile) -> None:
        self.profile = profile
        self.windows: Dict[str, ProcessWindow] = {
            name: ProcessWindow(pp, profile.detector.window_s)
            for name, pp in profile.processes.items()
        }
        #: What every daemon wrote, by the shape of the line, counted for as long as this
        #: stream has been reading. Not one of the windows: a window is what a rule grades
        #: and is trimmed to 120 s, while the question this answers — "is this line normal
        #: HERE?" — can only be answered by the part that is not in the window.
        self.vocab = Vocabulary(profile.detector.window_s, declared=profile.processes)
        self.reported_config: Dict[str, str] = {}
        self.config_changes: Deque[ConfigChange] = deque()
        self.undeclared: Dict[str, int] = {}
        #: The station's DPLLs, from ``pipeline dpll-feed``'s lines in the same feed. Not a
        #: daemon and not graded like one: see ``dpll_state`` and ``rules.dpll_findings``.
        self.dpll = DpllState()
        #: Config sections naming a device the profile does not declare, and how many of
        #: their settings the record is already carrying. Not trimmed with the window: a
        #: configuration line is printed once, at start-up, and the record is meant to
        #: still say which port the daemon was configured for an hour later.
        self.unknown_sections: Dict[str, int] = {}
        #: Every undeclared device a CONFIGURATION line named, with the daemon that printed
        #: it and when it last did. Kept apart from ``unknown_sections``, which is a budget
        #: and stops counting at its cap, because this is a list of names and not a number
        #: of slots — and a device named in a configuration line and nowhere else never
        #: reaches ``interfaces`` at all: the daemon never got as far as opening a port on
        #: it. That is m03, where ``config item bad0.phc_index is -1`` is the only line in
        #: the whole log that names the port both daemons were started on.
        self.unknown_device_seen: Dict[str, UnknownDevice] = {}
        self.counts: Dict[str, int] = {
            "lines": 0, "unparsed": 0, "ungraded": 0, "samples": 0}
        self.first_mono_s: Optional[float] = None
        self.latest_mono_s: Optional[float] = None
        #: ``[second, lines, unparsed]`` per second of the log's clock, trimmed with the
        #: window, for the ingest abstention. ``counts`` is the whole feed, and a fraction
        #: over the whole feed answers "was this file ever readable", not "is it readable
        #: now": an hour of good lines hides a collector that started wrapping every line
        #: in something this parser cannot read, and an hour-old burst of junk keeps a
        #: station that is now perfectly readable flagged as the wrong file. An unparsed
        #: line has no stamp of its own, so it is filed under the newest stamp before it —
        #: which is where it sits in the file. Lines before any stamp are filed under
        #: ``None`` and leave with the first second that ages out.
        self._ingest: Deque[List] = deque()
        #: (daemon, tag) -> the stamp of its newest configuration line, and the keys the
        #: generation that line belongs to printed. See ``_generation``.
        self._generations: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}
        #: Values printed by a generation that has since been replaced, only so that a
        #: restart printing a different value is still reported as a change.
        self._replaced_config: Dict[str, str] = {}

    def observe(self, event: Event) -> None:
        self.counts["lines"] += 1
        if event.kind is EventKind.UNPARSED:
            self.counts["unparsed"] += 1
            self._ingested(unparsed=True)
            return
        if event.mono_s is not None:
            # Explicit, not ``x or default``: 0.0 is a stamp, and read as "none yet" it
            # moved the first line of a log that starts at 0.0 to its second line.
            self.latest_mono_s = (event.mono_s if self.latest_mono_s is None
                                  else max(self.latest_mono_s, event.mono_s))
            self.first_mono_s = (event.mono_s if self.first_mono_s is None
                                 else min(self.first_mono_s, event.mono_s))
        self._ingested(unparsed=False)
        if event.kind is EventKind.OTHER:
            self.counts["ungraded"] += 1
        if event.kind is EventKind.SAMPLE:
            self.counts["samples"] += 1
            self._answer_unknown_devices(event)
        if event.kind is EventKind.CONFIG:
            self.adopt_config(event)
        if event.process == DPLL_FEED:
            self.dpll.observe(event.mono_s, event.line)
            return
        # Before the profile is consulted, on purpose. A daemon the profile does not
        # declare is not graded — there is nothing to grade it against — but what it
        # WROTE is still material, and the one measurement a record can carry about an
        # undeclared daemon should not be the number of lines it was ignored for.
        self.vocab.observe(event)
        window = self.windows.get(event.process)
        if window is None:
            self.undeclared[event.process] = self.undeclared.get(event.process, 0) + 1
            return
        window.observe(event)

    def _answer_unknown_devices(self, event: Event) -> None:
        """The first sample a daemon produced after it named a device this station lacks.

        Recorded here, as the line arrives, and not asked for when a record is built: the
        gap can be minutes and the windows hold two. Only the FIRST one after each naming —
        that is the question ("did this daemon work again?"), and a running count of samples
        since would answer a different one and grow without bound.
        """
        if event.mono_s is None:
            return
        for seen in self.unknown_device_seen.values():
            if (seen.process == event.process and seen.next_sample_mono_s is None
                    and event.mono_s > seen.named_mono_s):
                seen.next_sample_mono_s = event.mono_s

    def _ingested(self, unparsed: bool) -> None:
        second = None if self.latest_mono_s is None else int(self.latest_mono_s // 1)
        if not self._ingest or self._ingest[-1][0] != second:
            self._ingest.append([second, 0, 0])
        self._ingest[-1][1] += 1
        if unparsed:
            self._ingest[-1][2] += 1

    def ingest_in_window(self) -> Tuple[int, int]:
        """Lines read, and lines that carried no daemon and no stamp, within the window."""
        return (sum(bucket[1] for bucket in self._ingest),
                sum(bucket[2] for bucket in self._ingest))

    def carry_config(self, other: "Stream") -> None:
        """Start from another stream's printed configuration, as a baseline.

        For a stream that replaces ``other`` on a new clock — see ``Detector.feed``. The
        configuration is the one thing a daemon says once and not again, and a new boot's
        daemons that print theirs replace it generation by generation; nothing else of
        ``other`` may cross, because everything else is measured on its clock.
        """
        self.reported_config = dict(other.reported_config)
        self._replaced_config = dict(other._replaced_config)
        self._generations = {who: (float("-inf"), keys)
                             for who, (_, keys) in other._generations.items()}

    def _generation(self, event: Event, full: str) -> None:
        """Keep only the configuration a daemon printed at its LATEST start.

        A start prints the whole configuration in one burst; a restart prints it again,
        and it need not print the same keys. Kept as a union, the record went on carrying
        a setting from a start that no longer exists: the per-device items of a port the
        daemon was moved off stayed in ``reported_config`` for the rest of the feed, beside
        the port it had moved to, as if it were configured for both. So a configuration
        line that is not part of the burst before it — more than ``RESTART_DEDUPE_S`` after
        it, the same bound the restart markers use, or earlier than it — begins a new
        generation, and the previous generation's keys leave the record.

        Per daemon and tag: two tagged instances print two configurations, and one of
        them starting must not erase the other's.
        """
        if event.mono_s is None:
            return
        who = (event.process, _tag_of(event))
        last = self._generations.get(who)
        in_burst = last is not None and 0.0 <= event.mono_s - last[0] <= RESTART_DEDUPE_S
        # A servo re-creation reprints a handful of servo items into a running process:
        # updated in place, never the start of a new generation that evicts the rest.
        if not in_burst and last is not None and servo_option(full.rsplit(".", 1)[-1]):
            return
        if not in_burst:
            for key in (last[1] if last is not None else ()):
                if key in self.reported_config:
                    self._replaced_config[key] = self.reported_config.pop(key)
                    self._release_unknown_device_slot(key)
            last = (event.mono_s, [])
        if full not in last[1]:
            last[1].append(full)
        self._generations[who] = (event.mono_s, last[1])

    def _release_unknown_device_slot(self, full: str) -> None:
        """Give back the slot a replaced generation's undeclared-device setting held."""
        key = full.split(".", 1)[1] if "." in full else full
        section = config_section(key, self.profile.interfaces)
        if self._undeclared_device(section) and self.unknown_sections.get(section, 0) > 0:
            self.unknown_sections[section] -= 1

    def adopt_config(self, event: Event, seeding: bool = False) -> bool:
        """One line of a daemon's printed configuration, and nothing else about it.

        Keyed by the daemon as well as by the section it printed, because two daemons on
        one station print the SAME option name and can print different values for it —
        phc2sys started without a domain uses 0 while ptp4l is in 24. Keyed by the option
        alone, whichever logged last would be the whole record of the station's
        configuration, and the disagreement — the fact worth having — would be the part
        that vanished.

        Only the options in ``CARRIED_OPTIONS`` are kept, and the rest are counted: see
        that list for why a record must not be a copy of the configuration file.

        Separate from ``observe`` because a configuration line can be worth taking from a
        log this stream is not reading: see ``Detector.seed_config``. Nothing here counts
        a line, moves a clock, or enters a window.

        ``seeding`` says these lines are a BASELINE and not a timeline. A seed reads a
        whole file to learn what the daemon says it is configured to do, so it walks past
        every restart that file contains; treated as live it would report each of them as
        a change happening now, including changes that were reverted hours ago.
        """
        key, value = event.fields.get("key"), event.fields.get("value")
        if not key or value is None:
            return False
        option = str(key).rsplit(".", 1)[-1]
        section = config_section(str(key), self.profile.interfaces)
        full, new = f"{event.process}.{key}", str(value)
        self._generation(event, full)
        # Before the budget, and whatever the option was: the NAME is the thing here, and
        # a station that prints a dozen settings for a device it does not have must still
        # be able to say which device that was after the sixth of them was only counted.
        if self._undeclared_device(section) and event.mono_s is not None:
            # A fresh naming resets the answer: the daemon printed this device again, so
            # what matters is whether it worked after THIS start, not after the last one.
            self.unknown_device_seen[section] = UnknownDevice(
                event.process, event.mono_s, line=event.line)
        if (option not in CARRIED_OPTIONS and full not in self.reported_config
                and not self._take_unknown_device_slot(section)):
            self.counts["config_other"] = self.counts.get("config_other", 0) + 1
            return False
        was = self.reported_config.get(full, self._replaced_config.get(full))
        self.reported_config[full] = new
        if (not seeding and was is not None and was != new
                and event.mono_s is not None):
            self.config_changes.append(ConfigChange(
                mono_s=event.mono_s, process=event.process, key=str(key),
                option=option, was=was, now=new, line=event.line))
            self.counts["config_changes"] = self.counts.get("config_changes", 0) + 1
        return True

    def _take_unknown_device_slot(self, section: str) -> bool:
        """Whether there is room to carry a setting filed under an undeclared device.

        Takes the slot when it says yes, so that a caller cannot ask twice and get two
        answers for one line. Declared devices and the global section are not this: a
        setting under the port that is supposed to carry PTP is either a carried option or
        one of the hundreds a record has no room for.

        Reads the profile and not the log on purpose. ``Stream.interfaces`` grows as the
        daemons name ports, so a rule written against it would answer differently
        depending on whether the configuration was printed before or after the first port
        line — and a seed file is read before any of them.

        A section that is a PATH is a socket and not a port. linuxptp files the settings of
        its two local management ports under the socket they listen on, so a real ptp4l
        prints ``/var/run/ptp4l.phc_index`` and ``/var/run/ptp4lro.phc_index`` — measured on
        the sweep's m04 log, those two took four of this record's six slots, and the slots
        exist so that a port the station does not have can be named.
        """
        if not self._undeclared_device(section):
            return False
        if sum(self.unknown_sections.values()) >= UNKNOWN_DEVICE_TOTAL:
            return False
        if self.unknown_sections.get(section, 0) >= UNKNOWN_DEVICE_PER_SECTION:
            return False
        self.unknown_sections[section] = self.unknown_sections.get(section, 0) + 1
        self.counts["config_unknown_device"] = (
            self.counts.get("config_unknown_device", 0) + 1)
        return True

    def _undeclared_device(self, section: str) -> bool:
        """Whether a configuration section names a device this station has no such port for.

        The profile and not the log, for the reason in ``_take_unknown_device_slot``: this
        answer must not depend on whether the configuration was printed before or after the
        first port line, and a seed file is read before any of them.
        """
        return bool(section) and not (section in GLOBAL_SECTIONS
                                      or section in self.profile.interfaces
                                      or "/" in section)

    def trim(self, now: float) -> None:
        for window in self.windows.values():
            window.trim(now)
        self.vocab.trim(now)
        cutoff = now - self.profile.detector.window_s
        while self.config_changes and self.config_changes[0].mono_s < cutoff:
            self.config_changes.popleft()
        ingest = self._ingest
        while ingest and (
                (ingest[0][0] is None and len(ingest) > 1
                 and ingest[1][0] is not None and ingest[1][0] < cutoff)
                or (ingest[0][0] is not None and ingest[0][0] < cutoff)):
            ingest.popleft()

    def changes_by(self, process: str) -> Tuple[ConfigChange, ...]:
        return tuple(c for c in self.config_changes if c.process == process)

    def interfaces(self) -> Tuple[str, ...]:
        """Interfaces the daemons named, then those the profile declared.

        Observed first because the log is the only source that can be wrong in a way
        worth knowing about: a station whose profile names one port while ptp4l is
        bound to another is exactly the misconfiguration this pipeline should surface.
        """
        seen: List[str] = []
        for window in self.windows.values():
            for iface in window.interfaces:
                if iface not in seen:
                    seen.append(iface)
        for iface in self.profile.interfaces:
            if iface not in seen:
                seen.append(iface)
        return tuple(seen)

    def freshest(self) -> Optional[Tuple[str, float]]:
        """The declared daemon that wrote most recently, and when it did.

        This is the reference for "that one went quiet". A daemon's silence is only
        evidence about the daemon if something else was still being written; if
        nothing was, then the LOG stopped, which is a different fault — and in a
        replay it is not a fault at all, it is the end of the file.
        """
        best: Optional[Tuple[str, float]] = None
        for name, window in self.windows.items():
            seen = window.last_seen_mono_s
            if seen is None:
                continue
            if best is None or seen > best[1]:
                best = (name, seen)
        return best

    def observed_span(self, now: float) -> Optional[float]:
        """How long this stream has been readable, which bounds every "for how long".

        A rule that says "silent for 90 s" is worthless in the first 90 s of a replay;
        this is how rules tell "nothing happened" from "we have not been watching
        long enough to know".
        """
        if self.first_mono_s is None:
            return None
        return max(0.0, now - self.first_mono_s)

    def unparsed_fraction(self) -> float:
        """Of the lines read within the window, the fraction nothing could be made of."""
        lines, unparsed = self.ingest_in_window()
        return (unparsed / lines) if lines else 0.0


def median(values: Sequence[float]) -> Optional[float]:
    return statistics.median(values) if values else None
