# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The rules: pure functions of a window, each measuring one thing and naming it.

A rule fires or it does not. It does not rank itself against other rules, does not
suggest a cause, and does not decide what to do next — those are the analyst's job and
the planner's job, and a detector that does them destroys its own auditability. What a
rule owes is a severity, the numbers it fired on, and the daemon's own lines as
evidence.

Adding a rule is a decorator and a function. Nothing else in the pipeline changes: the
guide is generated from this registry, the planner keys its tool table off rule ids,
and the report prints whatever fired. That is the whole extension model.

Two disciplines every rule here follows:

*Grade only what settled.* Offsets before the servo has locked and settled describe
the pull-in, not the station, so ``ProcessWindow.gradeable`` is the only sample source
a budget rule may use.

*One fault, one rule.* When a daemon goes silent its servo state also stops being
current, so ``lock_lost`` stands down while ``samples_stopped`` holds — otherwise one
fault arrives as two findings and the report has to guess whether they are related.

*A moment goes in ``since_mono_s``, and only there.* Five rules used to repeat their own
onset inside ``fields`` under a rule-specific name — ``restarted_at_mono_s``,
``last_output_mono_s``, ``changed_at_mono_s``, ``epoch_mono_s``,
``first_departure_mono_s`` — and over the 2026-09-11 sweep every one of those 111 values
equalled the finding's ``since_mono_s`` to the millisecond, by construction: the rules
pass the same variable to both. It was 30 bytes of prompt each, in the one budget that is
paid on every incident, and a second place for the same moment to be wrong. Durations
RELATIVE to now (``restarted_s_ago``, ``silent_for_s``) are not restatements — they
cannot be recovered from a record whose reader does not know when it was captured — and
they stay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts import Abstention, AbstentionCode, Severity
from .profile import NETWORK_ROLES, Profile
from .dpll_state import DPLL_FEED
from .window import (FOLLOWING_STATES, LOCKED_STATE, SAME_STAMP_S, PortChange,
                     ProcessWindow, Sample, Stream, median, port_label)


@dataclass(frozen=True)
class RawFinding:
    """A rule's output, before it is given evidence refs and an incident."""

    rule: str
    severity: Severity
    process: str
    since_mono_s: float
    headline: str
    fields: Mapping[str, Any] = field(default_factory=dict)
    evidence: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Ctx:
    now: float
    profile: Profile
    stream: Stream
    name: str
    window: ProcessWindow
    live: bool = False

    @property
    def pp(self):
        return self.window.profile

    @property
    def det(self):
        return self.profile.detector

    @property
    def log_now(self) -> float:
        """The newest moment there is evidence about — the reference for every "for
        how long" in this module.

        Durations are measured against this and not against ``now``. The two differ
        exactly when the log stops arriving, and then the clock keeps moving while the
        evidence does not: a replay that reaches the end of a file, or a live tail
        whose collector died, would otherwise produce a fault made entirely of the
        fact that nobody is reading. One rule is allowed to compare against the real
        clock — ``station_silent`` — and only when the caller says the clock is real.
        """
        latest = self.stream.latest_mono_s
        return self.now if latest is None else latest


@dataclass(frozen=True)
class RuleSpec:
    id: str
    measures: str
    max_severity: Severity
    question: str
    fn: Callable[[Ctx], Optional[RawFinding]]


RULES: List[RuleSpec] = []

#: How many negative path delays it takes for the count itself to mean anything. One in
#: nine is what a single clock step does to delay arithmetic on the way past it, and on a
#: station locked at 8 ns that one sample opened an incident, held it open through two
#: later faults, and became the headline of a closing report.
NEGATIVE_DELAY_FLOOR = 3

#: How many completed SLAVE → out → SLAVE round trips it takes before the pattern, rather
#: than any one departure, is the measurement. Two of them is a restart and its settling;
#: on the 2026-09-17 contention case the port made 43 in 262 s and no single one of them
#: lasted long enough for any other rule to fire.
FLAP_ROUND_TRIPS_MIN = 3

#: How much movement the correction a servo had in force accounts for, as a multiple of
#: that correction. A frequency correction of f ppb IS f ns per second, so a servo holding
#: −1122 ppb is already moving its clock 1122 ns/s; and because a locked servo's correction
#: is approximately the negative of the drift it cancels, a drift that reversed outright
#: would move the clock at about twice that. Four is those two terms and as much again for
#: the fact that the daemon prints one line per interval and its correction inside the
#: interval is not measured. Anything past it did not come from this daemon's steering.
STEP_STEERING_HEADROOM = 4.0

#: The other floor, for the case where the correction is near zero and multiplying it
#: explains nothing: how many times the error budget the profile states a single movement
#: has to be before it is worth a line. Ten budgets is the same multiple
#: ``offset_out_of_budget`` calls sustained, and it keeps the rule off stations whose
#: timestamps are merely noisy — a 150 ns hop on a 100 ns budget is measurement noise,
#: a 30 µs one in the same second is not.
STEP_BUDGETS_FLOOR = 10.0

#: How many sample intervals apart two samples may be and still bound a movement. Past
#: this the gap is the measurement (``samples_stopped`` has it) and what the clock did
#: inside the gap is not attributable to one interval's correction.
STEP_MAX_INTERVALS = 3.0

#: How much of the window a movement is NEWS for. A movement is an event: it happened at
#: one instant, and where the clock sits afterwards is the budget rule's measurement, not
#: this one's. Reporting it for as long as its two lines stay in the window made it a
#: state, and a state holds an incident open — measured on the 2026-09-11 feed, where the
#: clock was stepped six times in 400 s: one incident stayed open for 681 s, absorbed the
#: NEXT fault injected 55 s later, and closed with a report about the steps. The newest
#: third is the same recency ``path_delay_step`` discriminates on, for the same reason.
STEP_NEWS_FRACTION = 1.0 / 3.0


def rule(rule_id: str, measures: str, max_severity: Severity, question: str):
    """Register a rule and the one-line description the guide will publish.

    ``measures`` is written for a reader of the report, not for a maintainer: it ends
    up verbatim in the agents' system prompt, so it has to say what the number means
    rather than how the code finds it. ``question`` is what the rule leaves OPEN — the
    thing its own evidence cannot settle.
    """
    def register(fn: Callable[[Ctx], Optional[RawFinding]]):
        RULES.append(RuleSpec(rule_id, measures, max_severity, question, fn))
        return fn
    return register


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------

def _silence(c: Ctx) -> Optional[float]:
    """How long this daemon has been quiet, relative to its siblings.

    ``None`` when it never produced anything, which is a different finding.
    """
    last_out = c.window.last_output_mono_s
    if last_out is None:
        return None
    freshest = c.stream.freshest()
    if freshest is None:
        return None
    return max(0.0, freshest[1] - last_out)


@rule("process_absent",
      "a daemon the profile declares wrote nothing at all while its siblings wrote",
      Severity.MAJOR,
      "was the daemon ever started on this boot, or did it exit?")
def _process_absent(c: Ctx) -> Optional[RawFinding]:
    if c.window.first_seen_mono_s is not None:
        return None
    span = c.stream.observed_span(c.log_now)
    if span is None or span < c.pp.settle_s:
        return None
    siblings = sorted(n for n, w in c.stream.windows.items()
                      if n != c.name and w.has_output)
    if not siblings:
        return None          # nothing is being read at all: an ingest fault, not this
    first = c.stream.first_mono_s
    return RawFinding(
        "process_absent", Severity.MAJOR, c.name, c.now if first is None else first,
        f"no lines at all in {span:.0f} s of log while {', '.join(siblings)} kept "
        f"logging",
        {"observed_span_s": round(span, 1), "role": c.pp.role,
         "siblings_logging": len(siblings)})


@rule("samples_stopped",
      "servo output that stopped arriving from one daemon while its siblings kept "
      "writing",
      Severity.CRITICAL,
      "is the daemon still running, and is its input still arriving?")
def _samples_stopped(c: Ctx) -> Optional[RawFinding]:
    """Silence measured against the sibling that is still writing, not the clock.

    Against the clock this rule fires on every station whose log merely stopped
    reaching us — the end of a replayed file, a rotated file, a dead collector — and
    it fires on all daemons at once, which is the signature of a reading problem being
    reported as a station problem. Against the sibling it can only fire when something
    was still being written and this daemon was not part of it.
    """
    silent = _silence(c)
    if silent is None:
        return None
    grace = c.pp.grace_s
    if silent <= grace:
        return None
    last_out = c.window.last_output_mono_s
    if last_out is None:
        last_out = c.log_now     # a stamp of 0.000 is a stamp, not a missing one
    # A daemon that came back after its last servo output has not "stopped": the
    # silence belongs to a process that no longer exists, and the process that does
    # exist is described by daemon_restarted and never_locked. Reported here as well, it
    # arrives as a third sentence about one event, and the one word in it —
    # "stopped" — is the wrong one.
    restart = c.window.last_restart_mono_s
    if restart is not None and restart > last_out:
        return None
    evidence = [c.window.last_line()]
    trailing = c.window.last_notice("fault_detected", "announce_timeout",
                                    "link_change", "tx_timestamp_timeout",
                                    "waiting_for_source", "local_clock_best")
    if trailing is not None and trailing.mono_s >= last_out - 2 * c.pp.sample_interval_s:
        evidence.append(trailing.line)
    last_state = next((s.servo for s in reversed(c.window.samples)
                       if s.servo is not None), None)
    # A daemon that keeps writing after its samples stop has not stopped, and the
    # difference is the diagnosis: "no servo output" plus "still writing" is a daemon
    # that cannot do its job and says so, while "no servo output" alone is one that is
    # gone. Both used to arrive as the same sentence, and the report guessed a crash.
    still_writing_for = c.window.writing_without_output_for()
    alive = still_writing_for > grace
    # What the OTHER daemons produced in the same span, counted. The rule can only fire
    # because something was still being written, and that fact was a gate and nothing
    # more: the record said this daemon stopped and left the reader to work out from
    # separate findings whether the daemon it reads from was working while it was quiet.
    # A daemon waiting on a peer that is producing normally is a different fault from a
    # chain that stopped together, and this is the number that separates them. Empty
    # means the others wrote, but produced no servo output either.
    producing = {name: n for name, n in sorted(
        (name, sum(1 for s in (*w.samples, *w.summaries) if s.mono_s > last_out))
        for name, w in c.stream.windows.items() if name != c.name) if n}
    return RawFinding(
        "samples_stopped",
        Severity.MAJOR if silent < 3 * grace else Severity.CRITICAL,
        c.name,
        # The last moment the daemon was observed working, not the moment the grace
        # ran out: the earliest possible onset is a fact, the grace is policy.
        last_out,
        f"no servo output for {silent:.1f} s (grace {grace:.1f} s)"
        + (f", still writing other lines {still_writing_for:.0f} s later" if alive
           else ", and nothing else from this daemon either"),
        {"silent_for_s": round(silent, 1), "grace_s": round(grace, 3),
         "samples_before": c.window.total_samples,
         "was_locked": c.window.ever_locked,
         "servo_state_at_stop": last_state,
         "writing_without_output_s": round(still_writing_for, 1),
         "restarts_in_window": c.window.restarts_in_window,
         "siblings_producing": producing,
         "wrote_last": (c.stream.freshest() or ("", 0.0))[0]},
        tuple(dict.fromkeys(e for e in evidence if e)))


@rule("station_silent",
      "every declared daemon quiet at once, measured against the real clock",
      Severity.CRITICAL,
      "is the station up, is its log still reaching this detector, and is it still "
      "synchronised? (some deployments stop logging when synchronisation stops)")
def _station_silent(c: Ctx) -> Optional[RawFinding]:
    """The one rule permitted to compare against the clock, and only live.

    It exists because the alternative to "silence is only evidence next to a sibling"
    is a detector that goes blind when everything stops — the worst failure a monitor
    has, since it looks exactly like health. Attributed once, to the daemon that spoke
    last, so a station that died produces one finding and not one per daemon.
    """
    if not c.live:
        return None
    freshest = c.stream.freshest()
    if freshest is None or freshest[0] != c.name:
        return None
    silent = c.now - freshest[1]
    grace = max(w.profile.grace_s for w in c.stream.windows.values())
    if silent <= grace:
        return None
    return RawFinding(
        "station_silent",
        Severity.MAJOR if silent < 3 * grace else Severity.CRITICAL,
        c.name, freshest[1],
        f"no declared daemon has written for {silent:.1f} s (grace {grace:.1f} s)",
        {"silent_for_s": round(silent, 1), "grace_s": round(grace, 3),
         "last_line_mono_s": round(freshest[1], 3),
         "daemons_declared": len(c.stream.windows)},
        (c.window.last_line(),))


# ---------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------

#: ``FOLLOWING_STATES`` — SLAVE and UNCALIBRATED, the states a port holds only while it
#: has a master — lives in the window, which needs it to tell a lost master from a port
#: taking the master role on the same transition reason.


def followed_device(w: ProcessWindow) -> str:
    """The device this daemon follows its master on, where its own lines say which.

    The port in SLAVE or UNCALIBRATED when exactly one is; with none following, the only
    network port there is. Empty when the ports print no device — older linuxptp writes
    ``port 1:`` — or when it could be more than one: the evidence stage points captures
    and counters at a device, and a guess is a measurement of the wrong port.
    """
    ports = w.network_port_state
    devices = ({key[2] for key, state in ports.items() if state in FOLLOWING_STATES}
               or {key[2] for key in ports})
    return next(iter(devices)) if len(devices) == 1 else ""


def iface_field(*names: str) -> Dict[str, str]:
    """``{"iface": name}`` when the lines a finding rests on named one device, else ``{}``.

    Absent rather than empty when unknown: a finding's fields are prompt, and a key that
    says nothing costs as much as one that says something.
    """
    named = {name for name in names if name}
    return {"iface": next(iter(named))} if len(named) == 1 else {}


@rule("never_locked",
      "a daemon that has been running for longer than its settling time without ever "
      "reaching servo state s2",
      Severity.CRITICAL,
      "which side never completed: the port state machine, or the servo?")
def _never_locked(c: Ctx) -> Optional[RawFinding]:
    """Never in the life of the CURRENT process, which a restart resets.

    Asked about the process rather than about the log, because after a restart the two
    are different questions and only the first one is about the station now. A daemon
    that locked before it was restarted and has not locked since is exactly the case
    this rule exists for, and it is the one the old anchor could not see.

    ``has_output`` is deliberately not required. An instance that has produced no
    servo output at all still has an age, a port state and a reason to be graded — and
    on a wrong-domain restart it produces nothing but announce timeouts for as long as
    the fault lasts.

    Nor is a restart required, and that was a hole between two rules with nothing in it.
    ``process_absent`` owns a daemon that wrote NOTHING; this rule owned a daemon that had
    produced servo output or had been seen restarting; and a daemon that writes steadily
    and has never once printed an offset fell between them. That is not an exotic state —
    it is what every fault that stops a servo before this monitor started looks like, so on
    a fresh monitor, a reboot, or a log that begins mid-fault, a station whose network
    servo never ran produced no finding, no record and no report at all. Measured: a ptp4l
    printing delay timeouts beside a healthy phc2sys for three minutes, and the pipeline
    said nothing.
    """
    w = c.window
    if w.ever_locked:
        return None
    epoch = w.epoch_mono_s
    if epoch is None:
        return None
    age = c.log_now - epoch
    if age < c.pp.settle_s:
        return None
    if not w.line_times:
        return None          # process_absent owns a daemon that never wrote anything
    # Only this instance's work: for the first two minutes after a restart the window
    # still holds the dead process's samples, and reporting "never reached s2" beside a
    # list of servo states containing s2 is a record that argues with itself.
    mine = w.current_samples()
    states = sorted({s.servo for s in mine if s.servo is not None})
    ports = sorted({state for state in w.network_port_state.values()})
    told = w.last_notice_this_run("local_clock_best", "waiting_for_source",
                                  "announce_timeout")
    # A servo whose master sends faster than it prints reports one rms/max SUMMARY per
    # summary_interval, and that shape has no column for the servo state at all. So "no
    # s2 in this process's lines" says nothing about the lock when the process has been
    # summarising updates all along: it locked before this monitor's first line, or it
    # would have no updates to summarise. Measured on GNRd at 16 Sync/s: a 2 ns ptp4l
    # called CRITICAL never_locked. Abstained instead (NO_SAMPLES: "summary lines only",
    # NEVER_LOCKED) — unless this run said why it could not have a master BEFORE it had
    # anything to summarise, which no summary outweighs. A notice after the summaries is
    # a master lost later, not one never had: once a servo re-creation stopped counting
    # as a restart (2026-10-23) the epoch stayed at the real start, and a damaged stream's
    # announce timeout 15 min later read as "never reached s2 in the 945 s".
    first = w.first_summary_mono_s
    first = first if first is not None and first >= epoch else None
    if not mine and first is not None and (told is None or told.mono_s > first):
        return None
    evidence = [s.line for s in mine[-2:]]
    if told is not None:
        evidence.append(told.line)
    # A daemon with no samples and no notice this pipeline has a name for still wrote
    # something, and a finding that quotes nothing is a finding a report cannot use.
    if not any(evidence):
        evidence.append(w.last_line())
    return RawFinding(
        "never_locked", Severity.CRITICAL, c.name, epoch,
        f"never reached s2 in the {age:.0f} s since {w.epoch_reason} "
        f"(settling time {c.pp.settle_s:.0f} s)",
        {"age_s": round(age, 1), "settle_s": c.pp.settle_s,
         "servo_states_seen": states, "port_states": ports,
         "samples_seen": len(mine),
         "since": w.epoch_reason, **iface_field(followed_device(w))},
        tuple(dict.fromkeys(e for e in evidence if e)))


@rule("lock_lost",
      "a servo that had locked and is no longer locked, while still producing samples",
      Severity.CRITICAL,
      "did the servo lose its reference, or start rejecting its measurements?")
def _lock_lost(c: Ctx) -> Optional[RawFinding]:
    w = c.window
    if not w.ever_locked or w.locked_now or w.unlocked_since_mono_s is None:
        return None
    silent = _silence(c)
    if silent is not None and silent > c.pp.grace_s:
        return None          # samples_stopped owns a daemon that went quiet
    unlocked_for = c.log_now - w.unlocked_since_mono_s
    if unlocked_for < 2 * c.pp.sample_interval_s:
        return None          # one non-locked sample is a servo working, not a fault
    last = next((s for s in reversed(w.samples) if s.servo is not None), None)
    return RawFinding(
        "lock_lost",
        Severity.MAJOR if unlocked_for < 10 * c.pp.sample_interval_s
        else Severity.CRITICAL,
        c.name, w.unlocked_since_mono_s,
        f"out of lock for {unlocked_for:.1f} s, servo state s{last.servo if last else '?'}",
        {"unlocked_for_s": round(unlocked_for, 1),
         "servo_state": last.servo if last else None,
         "lock_losses_in_window": w.lock_losses_in_window,
         "port_states": sorted(set(w.network_port_state.values())),
         **iface_field(followed_device(w))},
        tuple(s.line for s in list(w.samples)[-2:]))


def flap_trips(changes: Sequence[PortChange]) -> List[Tuple[PortChange, float]]:
    """Each departure from SLAVE, paired with the SAME port's next return to it.

    Only round trips that closed: a departure with no return inside the window is a port
    that is still out, and how long it has been out is what the other lock rules measure.
    Paired from where the evidence starts, so a flap that crosses the window's edge counts.

    Per port of one daemon instance — ``PortChange.key``. Paired with the next return of
    ANY port, one port leaving SLAVE while another took over was a round trip, and so was
    a second ptp4l's port 1 arriving in SLAVE while this one's stayed out: two timelines
    that each moved once were counted as one port that kept coming back.
    """
    changes = list(changes)
    trips: List[Tuple[PortChange, float]] = []
    for at, left in enumerate(changes):
        if left.from_state != "SLAVE":
            continue
        back = next((p.mono_s for p in changes[at + 1:]
                     if p.key == left.key and p.to_state == "SLAVE"), None)
        if back is not None:
            trips.append((left, back - left.mono_s))
    return trips


@rule("lock_flapping",
      "a port that keeps leaving SLAVE and coming straight back, counted over the "
      "window, with the daemon's own reason for each departure",
      Severity.MAJOR,
      "what keeps interrupting a lock that the master's announces never stop "
      "supporting?")
def _lock_flapping(c: Ctx) -> Optional[RawFinding]:
    """The fault that is a pattern rather than a moment.

    Every other lock rule asks about now. ``lock_lost`` needs the servo to be out of
    lock and to stay out for two sample intervals; ``reference_lost`` needs the last
    proof of a master to be stale; ``never_locked`` needs the daemon never to have
    arrived. A port that leaves SLAVE and is back inside a second satisfies none of them
    at any instant, which is how the 2026-09-17 contention case — 87 port transitions
    and 44 unlocked samples in 262 s, every departure on SYNCHRONIZATION_FAULT — was
    measured as two incidents: one of 108 s about a silent phc2sys, and a second one
    160 s later that lasted 0.07 s because it was a single flap caught while the port
    happened to be out. The report on that one could only say "a transient
    synchronisation fault", which is the finding restated.

    Counted in completed round trips, because the pattern is what holds: while the
    flapping continues this finding stays true, so one fault holds one incident open
    instead of opening a new one per cycle.

    The reasons are tallied in the daemon's own words. Which of them means what is not
    this rule's business — but a reader told that 43 departures were all
    SYNCHRONIZATION_FAULT, that the port was back in SLAVE within a second each time,
    and that announce receipt never timed out once, has been shown where to look
    without being told what to conclude.
    """
    w = c.window
    if c.pp.role not in NETWORK_ROLES:
        return None
    changes = list(w.port_changes)
    departures = [p for p in changes if p.from_state == "SLAVE"]
    if len(departures) < FLAP_ROUND_TRIPS_MIN:
        return None
    trips = flap_trips(changes)
    if len(trips) < FLAP_ROUND_TRIPS_MIN:
        return None
    outs = [seconds for _, seconds in trips]
    reasons: Dict[str, int] = {}
    for left, _ in trips:
        reasons[left.reason or "no reason given"] = (
            reasons.get(left.reason or "no reason given", 0) + 1)
    timeouts = [n for n in w.notices if n.name == "announce_timeout"]
    span = max(trips[-1][0].mono_s - trips[0][0].mono_s, 0.0)
    unlocked = sum(1 for s in w.samples
                   if s.servo is not None and s.servo != LOCKED_STATE)
    told = ", ".join(f"{count}× {reason}"
                     for reason, count in sorted(reasons.items(),
                                                 key=lambda kv: -kv[1]))
    return RawFinding(
        "lock_flapping", Severity.MAJOR, c.name, trips[0][0].mono_s,
        f"left SLAVE {len(trips)} time(s) in {span:.0f} s and came back each time "
        f"(median {median(outs) or 0.0:.1f} s out, longest {max(outs):.1f} s): {told}",
        {"round_trips": len(trips),
         "departures_in_window": len(departures),
         "over_s": round(span, 1),
         "median_out_s": round(median(outs) or 0.0, 2),
         "longest_out_s": round(max(outs), 2),
         "reasons": reasons,
         "announce_timeouts": len(timeouts),
         "announce_interval_s": (round(c.profile.announce_interval_s, 4)
                                 if c.profile.announce_interval_s else None),
         "unlocked_samples_in_window": unlocked,
         "in_slave_now": "SLAVE" in set(w.port_state.values()),
         "last_departure_mono_s": round(trips[-1][0].mono_s, 3),
         **iface_field(*(left.iface for left, _ in trips))},
        tuple(dict.fromkeys([trips[0][0].line, trips[-1][0].line]
                            + [t.line for t in timeouts[-1:]])))


# ---------------------------------------------------------------------------
# Configuration and lifecycle
#
# The two facts that a per-record view structurally cannot hold. Every rule above is a
# function of the window's numbers; these two are functions of the difference between
# now and earlier, and if the detector does not take that difference at the moment the
# line arrives then nobody downstream can take it at all. A station whose ptp4l came
# back in a domain the grandmaster does not transmit in produced, before these existed,
# a report whose leading cause was "the daemons crashed" — true, uninteresting, and
# silent about the one line that explained the whole incident.
# ---------------------------------------------------------------------------

@rule("config_changed",
      "a value a daemon printed for its own configuration differing from the value it "
      "printed for the same option earlier in this log",
      Severity.MAJOR,
      "was the new value intended, and does the network carry what the daemon now asks "
      "for?")
def _config_changed(c: Ctx) -> Optional[RawFinding]:
    """The daemon's account of itself changed, quoted in its own words.

    Deliberately says nothing about whether the new value is wrong — the detector cannot
    know that, and a station being reconfigured on purpose prints exactly this. What it
    can know is that the value moved, when, and whether the daemon has managed to lock
    since; the question above is left for a stage that can measure the network.
    """
    changes = c.stream.changes_by(c.name)
    if not changes:
        return None
    w = c.window
    last = changes[-1]
    ago = max(0.0, c.log_now - last.mono_s)
    locked_since = (w.first_lock_mono_s is not None
                    and w.first_lock_mono_s >= last.mono_s)
    moves = [f"{ch.option} {ch.was} -> {ch.now}" for ch in changes]
    evidence = [ch.line for ch in changes[-3:]]
    # What the daemon said AFTER the change, if it said anything a rule names. The
    # config line and the consequence line belong in one finding: apart, they are two
    # unrelated facts in a payload and the reader has to join them; together they are
    # the incident.
    said = w.last_notice_this_run("local_clock_best", "announce_timeout",
                                  "waiting_for_source", "master_selected")
    if said is not None and said.mono_s >= last.mono_s:
        evidence.append(said.line)
    return RawFinding(
        "config_changed",
        Severity.WARNING if locked_since else Severity.MAJOR,
        c.name, last.mono_s,
        f"{last.option} is now {last.now}, and was {last.was} {ago:.0f} s ago"
        + (", locked since" if locked_since
           else ", with no lock since the change"),
        {"option": last.option, "key": last.key, "was": last.was, "now": last.now,
         "changed_s_ago": round(ago, 1),
         "options_changed": moves, "locked_since_change": locked_since,
         "changes_in_window": len(changes)},
        tuple(dict.fromkeys(e for e in evidence if e)))


@rule("daemon_restarted",
      "a daemon that started again inside the window, dated by its own startup lines",
      Severity.MAJOR,
      "what restarted it, and did it come back able to do its job?")
def _daemon_restarted(c: Ctx) -> Optional[RawFinding]:
    """A restart is a process boundary, and the report has to say so.

    Not because a restart is a fault — most are somebody fixing something — but because
    every duration in the record either restarts here or does not, and a reader given
    "out of budget by 267 µs" without being told that the servo is 30 s old will call a
    normal pull-in a time-error fault. That report was written.
    """
    w = c.window
    if not w.restarted_within(c.log_now, c.det.window_s):
        return None
    at = c.log_now if w.last_restart_mono_s is None else w.last_restart_mono_s
    ago = max(0.0, c.log_now - at)
    mine = w.current_samples()
    evidence = [w.restart_line]
    if mine:
        evidence.append(mine[-1].line)
    repeats = w.restarts_in_window
    fields = {"restarted_s_ago": round(ago, 1),
              "marker": w.restart_marker,
              # Two different questions, and one name was answering both: how often is
              # this daemon restarting NOW, and how many starts has this feed seen since
              # it began.
              "restarts_in_window": repeats,
              "locked_since_restart": w.ever_locked,
              "samples_since_restart": len(mine),
              "settle_s": c.pp.settle_s,
              "config_changes_since": len(c.stream.changes_by(c.name))}
    if w.restarts != repeats:
        # Only where the two numbers differ is there a second fact to state, and every
        # field is bytes in a prompt two CPU-served agents read: two daemons restarting
        # together put one record 29 bytes over the cap, carrying "1" twice.
        fields["restarts_since_feed_start"] = w.restarts
    return RawFinding(
        "daemon_restarted",
        Severity.WARNING if w.ever_locked else Severity.MAJOR,
        c.name, at,
        f"restarted {ago:.0f} s ago — it {w.restart_marker} — and has "
        + ("locked since" if w.ever_locked
           else f"produced {len(mine)} servo sample(s) since")
        + (f"; {repeats} restarts in the last {c.det.window_s:.0f} s"
           if repeats > 1 else ""),
        fields,
        tuple(dict.fromkeys(e for e in evidence if e)))


# ---------------------------------------------------------------------------
# Time error
# ---------------------------------------------------------------------------

@rule("offset_out_of_budget",
      "post-lock time error beyond the budget the profile states for this daemon",
      Severity.CRITICAL,
      "is the error at the PHC, or between the PHC and the clock this daemon drives?")
def _offset_out_of_budget(c: Ctx) -> Optional[RawFinding]:
    budget = c.pp.budget_ns
    if budget is None:
        return None          # abstention, not a silent pass
    k, m = c.det.breach_of_last
    recent = c.window.gradeable()[-m:]
    if len(recent) < m:
        return None
    breaching = [s for s in recent if abs(s.offset_ns or 0.0) > budget]
    if len(breaching) < k:
        return None
    worst = max(breaching, key=lambda s: abs(s.offset_ns or 0.0))
    sustained = len(breaching) == m and abs(worst.offset_ns or 0.0) > 10 * budget
    return RawFinding(
        "offset_out_of_budget",
        Severity.CRITICAL if sustained else Severity.MAJOR,
        c.name, breaching[0].mono_s,
        f"{len(breaching)} of the last {m} post-lock samples beyond {budget:.0f} ns, "
        f"worst {worst.offset_ns:+.0f} ns",
        {"budget_ns": budget, "breaching": len(breaching), "of_last": m,
         "worst_offset_ns": worst.offset_ns,
         "worst_at_mono_s": round(worst.mono_s, 3),
         "median_abs_offset_ns": median([abs(s.offset_ns or 0.0) for s in recent])},
        (breaching[0].line, worst.line))


@dataclass(frozen=True)
class OffsetMove:
    """One movement of an offset between two samples, beside what steered it.

    ``moved_ns`` is the distance the offset travelled, not the difference of two
    magnitudes: a clock that goes from −30 µs to +30 µs moved 60 µs, and subtracting
    magnitudes would call that still. ``explained_ns`` is what the correction in force
    over the same interval accounts for, generously — see ``STEP_STEERING_HEADROOM``.
    """

    before: Sample
    after: Sample

    @property
    def over_s(self) -> float:
        return self.after.mono_s - self.before.mono_s

    @property
    def moved_ns(self) -> float:
        return abs((self.after.offset_ns or 0.0) - (self.before.offset_ns or 0.0))

    @property
    def grew(self) -> bool:
        """Did the error get bigger? A servo closing its own gap moves the clock fast on
        purpose, and that is the one direction this rule must never report."""
        return abs(self.after.offset_ns or 0.0) >= abs(self.before.offset_ns or 0.0)

    @property
    def explained_ns(self) -> float:
        return STEP_STEERING_HEADROOM * abs(self.before.freq_ppb or 0.0) * self.over_s

    def beyond(self, floor: float) -> bool:
        return self.grew and self.moved_ns > max(self.explained_ns, floor)


def step_news_since(c: Ctx) -> float:
    """The moment before which a movement has stopped being this rule's business."""
    return c.log_now - STEP_NEWS_FRACTION * c.det.window_s


def offset_moves(c: Ctx) -> Tuple[Tuple[OffsetMove, ...], Optional[float]]:
    """Every post-lock movement of this daemon's offset that is attributable to one
    interval, and the floor a movement is measured against.

    Shared with the trace so that ``-v`` prints the numbers the rule decided on rather
    than a second implementation of them.

    What is excluded here is the whole discipline of the rule. Both ends must be the
    servo's own locked state, and they must be ADJACENT samples: a step the daemon took
    itself prints ``s0``/``s1`` between them, and pairing across it would report the
    daemon's own correction as something done to it. A pair that begins before this
    process started, or inside the settle time the profile grants a restart, is a
    pull-in. A pair further apart than ``STEP_MAX_INTERVALS`` is a gap, and a gap is
    somebody else's finding.
    """
    budget = c.pp.budget_ns
    if budget is None:
        return (), None
    floor = STEP_BUDGETS_FLOOR * budget
    epoch = c.window.epoch_mono_s
    restart = c.window.last_restart_mono_s
    starts = [t for t in (epoch,
                          None if restart is None else restart + c.pp.settle_s)
              if t is not None]
    earliest = max(starts) if starts else None
    span = STEP_MAX_INTERVALS * c.pp.sample_interval_s
    moves: List[OffsetMove] = []
    graded = c.window.gradeable()
    for before, after in zip(graded, graded[1:]):
        if before.servo != LOCKED_STATE or after.servo != LOCKED_STATE:
            continue
        if before.freq_ppb is None:
            continue
        if earliest is not None and before.mono_s < earliest:
            continue
        move = OffsetMove(before, after)
        if not 0.0 < move.over_s <= span:
            continue
        moves.append(move)
    return tuple(moves), floor


@rule("offset_stepped",
      "an offset that moved, between two post-lock samples, further than the frequency "
      "correction this daemon had in force could have moved that clock",
      Severity.MAJOR,
      "what moved this clock, if not the daemon that steers it?")
def _offset_stepped(c: Ctx) -> Optional[RawFinding]:
    """A movement no servo output accounts for.

    Every other rule here grades where the clock IS. This one grades how it GOT there,
    and it is the only measurement in the detector that can separate a servo that is
    failing to hold its clock from a clock being written by something the servo cannot
    see: the daemon prints the correction it applied, that correction is a rate, and a
    rate over an interval is a distance. When the clock moved further than that distance,
    the movement came from outside this loop — and the log cannot say from where, which
    is why the question stays open.

    Measured on the 2026-09-11 sweep, on a station whose system clock was being stepped
    from outside while its PHC was never worse than 1 ns: ``phc offset -5 s2 freq -1122``
    and, one second later, ``offset 30228``. A clock held at −1122 ppb travels 1122 ns in
    that second. Nothing in the record said so, and six reports in a row named the only
    other thing on offer — a link-status line ×9 its usual rate — as the cause.

    Deliberately NOT here: which writer, or whether NTP is installed. That is the
    station agent's errand (``time_sync_status``) and the analyst's conclusion. And
    deliberately not for as long as the evidence is in the window — a movement is an
    event and stops being reported when it stops being news, see ``STEP_NEWS_FRACTION``.
    """
    moves, floor = offset_moves(c)
    if floor is None:
        return None          # abstention, not a silent pass
    since = step_news_since(c)
    beyond = [m for m in moves if m.after.mono_s >= since and m.beyond(floor)]
    if not beyond:
        return None
    worst = max(beyond, key=lambda m: m.moved_ns)
    times = worst.moved_ns / max(worst.explained_ns, 1.0)
    # Not stood down to WARNING while the budget rule is alarming, though "one fault, one
    # alarm" is the discipline ``path_delay_step`` follows and the argument is the same
    # one. It was implemented and measured on the 2026-09-11 feed: standing down on the
    # same test that rule uses — most of the newest ``m`` post-lock samples outside budget
    # — turned 39 records into 43, because that test flips as the samples slide and every
    # flip is a severity change, which is a record. A movement past what the servo output
    # explains is worth an alarm of its own wherever it happens, and the reader is told
    # which daemon it is on; a grade that oscillates between two words on the same
    # measurement is not a stand-down, it is noise with a rationale.
    fields = {"moved_ns": round(worst.moved_ns),
              "over_s": round(worst.over_s, 3),
              "from_offset_ns": worst.before.offset_ns,
              "to_offset_ns": worst.after.offset_ns,
              # The correction in force over that interval, which is the whole reason the
              # movement is attributable: the daemon printed this number itself.
              "freq_ppb": worst.before.freq_ppb,
              "explained_ns": round(worst.explained_ns),
              # One of these is an event; a window full of them is a pattern, and the two
              # want different evidence.
              "moves_beyond_steering": len(beyond),
              "post_lock_moves": len(moves)}
    return RawFinding(
        "offset_stepped", Severity.MAJOR, c.name, beyond[0].before.mono_s,
        f"offset moved {worst.moved_ns:.0f} ns in {worst.over_s:.2f} s, {times:.0f}× "
        f"more than the {worst.before.freq_ppb:+.0f} ppb correction in force could move "
        f"this clock"
        + (f"; {len(beyond)} such movements in the window" if len(beyond) > 1 else ""),
        fields,
        (worst.before.line, worst.after.line))


@rule("frequency_railed",
      "a servo holding its frequency correction against the adjustment limit the "
      "profile states for this clock",
      Severity.MAJOR,
      "what is the local oscillator being asked to follow?")
def _frequency_railed(c: Ctx) -> Optional[RawFinding]:
    limit = c.pp.max_adj_ppb
    if limit is None:
        return None
    _, m = c.det.breach_of_last
    recent = c.window.freqs()[-m:]
    if len(recent) < m:
        return None
    if not all(abs(freq) >= 0.9 * limit for _, freq, _ in recent):
        return None
    worst = max(recent, key=lambda r: abs(r[1]))
    return RawFinding(
        "frequency_railed", Severity.MAJOR, c.name, recent[0][0],
        f"frequency correction held within 10 % of the {limit:.0f} ppb limit for "
        f"{m} samples, worst {worst[1]:+.0f} ppb",
        {"max_adj_ppb": limit, "worst_freq_ppb": worst[1], "samples": m},
        (recent[0][2], worst[2]))


# ---------------------------------------------------------------------------
# Reference and path
# ---------------------------------------------------------------------------

def master_proof(w: ProcessWindow, lost_at: float, instance: Optional[str] = None,
                 port: Optional[int] = None) -> Optional[Tuple[float, str, str]]:
    """Proof, in the daemon's own words, that it follows a master again after ``lost_at``.

    ``(stamp, what, line)`` of the earliest proof, or None. Three facts are proof:

    * a port that has gone BACK to SLAVE or UNCALIBRATED since the loss and is still there
      — or a port of the same instance with another number that is in one, because a port
      that never timed out never lost its master. Back, not merely in: a port that left
      SLAVE for UNCALIBRATED and stayed there, quiet, has chosen a master and is not
      hearing its Sync, and the moment it left is the loss itself;
    * the BMCA selecting a best master (``selected best master clock``) at or after it;
    * a sample in the locked servo state after it, which ptp4l prints only while a port
      is taking Sync from a master.

    ``instance`` is the tag the loss was printed under and a proof must carry the same
    one; None when the loss is not tied to an instance, and then any will do. ``port`` is
    the number of the port that lost its master, where the line named it.
    """
    def ours(tag: str) -> bool:
        return instance is None or tag == instance

    found: List[Tuple[float, str, str]] = []
    for key, state in w.network_port_state.items():
        entered = w.port_entered.get(key)
        if state not in FOLLOWING_STATES or entered is None or not ours(key[0]):
            continue
        if entered[0] > lost_at or (port is not None and key[1] != port):
            found.append((entered[0], f"{port_label(key)} in {state}", entered[1]))
    selected = next((n for n in w.notices if n.name == "master_selected"
                     and n.mono_s >= lost_at and ours(n.instance)), None)
    if selected is not None:
        found.append((selected.mono_s, "a best master selected", selected.line))
    locked = next((s for s in w.samples if s.servo == LOCKED_STATE
                   and s.mono_s > lost_at and ours(s.instance)), None)
    if locked is not None:
        found.append((locked.mono_s, "a locked sample", locked.line))
    return min(found) if found else None


def reference_back(w: ProcessWindow) -> Optional[Tuple[float, str, str]]:
    """The newest of the proofs that every loss of a master has been answered, or None.

    A loss is the newest announce receipt timeout of each instance that printed one — two
    ptp4l processes each have their own master to lose, and one of them getting its back
    says nothing about the other — or, with no timeout left in the window, the newest
    departure from SLAVE. None as well when there is no loss at all.
    """
    timeouts = [n for n in w.notices if n.name == "announce_timeout"]
    if timeouts:
        newest = {n.instance: n for n in timeouts}
        losses = [(n.mono_s, n.instance, n.port) for n in newest.values()]
    elif w.left_slave_mono_s is not None:
        left = next((p for p in reversed(w.port_changes) if p.from_state == "SLAVE"),
                    None)
        losses = [(w.left_slave_mono_s, left.instance if left is not None else None,
                   left.port if left is not None else None)]
    else:
        return None
    proofs = [master_proof(w, *loss) for loss in losses]
    if any(proof is None for proof in proofs):
        return None
    return max(proofs)


@rule("reference_lost",
      "time since the last proof that a master is being followed, counted in announce "
      "cycles rather than in seconds",
      Severity.CRITICAL,
      "is the master still transmitting, and is this host still receiving?")
def _reference_lost(c: Ctx) -> Optional[RawFinding]:
    """Two ways in, because the announce timeouts age out of the window.

    A station that lost its master an hour ago has no timeout lines left in a 120 s
    window, but its port is still not in SLAVE — a durable fact the port state carries.
    Keying only on the timeouts made a long outage decay into "the daemon stopped
    printing", which is a symptom of this and not a description of it.

    The elapsed time is counted from the last POSITIVE evidence of a master, not from
    the last time one was named. A master offset line is proof that Sync arrived, and
    a station that has been running for an hour last "named" its master at boot; the
    difference between those two anchors was 1523 announce cycles and 240 on the same
    log, and only the second means anything.
    """
    w = c.window
    if c.pp.role not in NETWORK_ROLES:
        return None
    timeouts = [n for n in w.notices if n.name == "announce_timeout"]
    port_states = set(w.network_port_state.values())
    in_slave = "SLAVE" in port_states
    left_slave = w.left_slave_mono_s
    if not timeouts and not (left_slave is not None and not in_slave):
        return None

    # A master that is demonstrably followed again: the port back in SLAVE or
    # UNCALIBRATED, the BMCA naming a best master, or the servo sampling locked — any of
    # them after the loss. Measured on the 2026-09-11 station sweep: the port timed out,
    # the BMCA selected the master again 2.8 s later and the port went to UNCALIBRATED in
    # the same millisecond, and the next tick still reported the reference lost, CRITICAL,
    # 0.8 announce cycles after that proof — because the only way down was three quiet
    # announce periods after the timeout, which is a statement about the timeout and not
    # about the master. With no timeout in the window the loss is the departure from
    # SLAVE, and the proof has to come after it: see ``master_proof``.
    if reference_back(w) is not None:
        return None

    named = w.last_notice("master_selected", "foreign_master")
    # A summary is a proof too: a servo that printed one had updates from a master to
    # summarise. Without it a summary-only ptp4l counted "cycles since the last master
    # evidence" from its first line (53220 of them on 2026-10-23).
    proofs = [t for t in (named.mono_s if named else None, w.last_sample_mono_s,
                          w.last_summary_mono_s)
              if t is not None]
    first = w.first_seen_mono_s
    since_proof = max(proofs) if proofs else (c.log_now if first is None else first)
    interval = c.profile.announce_interval_s
    cycles = round((c.log_now - since_proof) / interval, 1) if interval else None

    # A reference that is demonstrably back. The timeouts are still in the window because
    # a window is two minutes long, but every one of them predates the newest proof that
    # this domain's announces are arriving, and nothing has timed out for several announce
    # periods. Keeping the finding alive on the strength of the count reports a recovered
    # station as one that cannot see its master, for as long as it takes the lines to age
    # out — and it did, for 95 s of the capture this was written against.
    #
    # Not gated on the port being in SLAVE: after a restart the port is LISTENING for
    # tens of seconds while it is already hearing a master, and during those ticks this
    # rule fired CRITICAL *because* the port was not in SLAVE yet. That a settling station
    # has not locked is what `never_locked` measures.
    #
    # The quiet interval is what makes this safe on a flapping station, together with the
    # freshness of the proof: an announce receipt timeout is a fixed number of announce
    # periods (``Profile.announce_receipt_timeout``), so a station that keeps losing its
    # master keeps producing them, and the gate closes.
    timeout_s = c.profile.announce_timeout_s
    quiet_for = (c.log_now - timeouts[-1].mono_s) if timeouts else None
    if (timeouts and timeout_s
            and since_proof > timeouts[-1].mono_s
            and cycles is not None and cycles <= 2.0
            and quiet_for >= timeout_s):
        return None

    # A reference that never went anywhere. With no timeout anywhere in the window the
    # daemon has not claimed to have lost its master, and this rule's other way in — "the
    # port left SLAVE and is not back yet" — is true for whichever fraction of a second a
    # tick lands in while a port flaps. So the port has to have been out for at least as
    # long as the timeout the daemon itself would declare before its absence is evidence
    # about the master: a port back inside that was never without its master long enough
    # to have lost it, and whatever took the lock away was on this side of the wire.
    #
    # Measured: on the 2026-09-17 contention case this fired CRITICAL with the newest
    # proof of a master 0.07 s old, opened an incident of its own and closed it on the
    # next tick — a document about a lost master, from a station that was hearing one all
    # along — and on the flapping fixture it escalated and de-escalated every tick for
    # twelve records. ``lock_flapping`` holds the pattern; what stays here is the question
    # this rule can answer, which is a port that stays out.
    if (not timeouts and timeout_s and left_slave is not None and not in_slave
            and c.log_now - left_slave < timeout_s):
        return None

    evidence = [t.line for t in (timeouts[:1] + timeouts[-1:])]
    departure = next((p for p in reversed(w.port_changes) if p.from_state == "SLAVE"), None)
    if departure is not None:
        evidence.append(departure.line)
    # The BMCA ran and picked the local oscillator: the daemon stating in one line that
    # it can see no master at all, which is stronger than any count of timeouts and was
    # being dropped as ungraded prose.
    alone = w.last_notice("local_clock_best", "grandmaster_role")
    if alone is not None and (not timeouts or alone.mono_s >= timeouts[0].mono_s):
        evidence.append(alone.line)
    onset = (timeouts[0].mono_s if timeouts
             else left_slave if left_slave is not None else since_proof)
    return RawFinding(
        "reference_lost",
        Severity.MAJOR if in_slave else Severity.CRITICAL,
        c.name, onset,
        (f"{len(timeouts)} announce receipt timeout(s), " if timeouts else "")
        + (f"{cycles:.0f} announce cycles since the last master evidence"
           if cycles is not None else "no announce period in the profile")
        + ("" if in_slave else f", port in {'/'.join(sorted(port_states)) or '?'}"),
        {"announce_timeouts": len(timeouts),
         "best_master_is_local": alone is not None
         and alone.name == "local_clock_best",
         "cycles_since_master_evidence": cycles,
         "last_master_evidence_mono_s": round(since_proof, 3),
         "announce_interval_s": round(interval, 4) if interval else None,
         # A moment of its own only when it is not the onset. A port leaves SLAVE ON the
         # announce receipt timeout — ``SLAVE to LISTENING on
         # ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES`` is the timeout — so on every real loss of a
         # master this restated ``since_mono_s`` under a second name.
         **({"left_slave_mono_s": round(left_slave, 3)}
            if left_slave is not None and abs(left_slave - onset) > SAME_STAMP_S else {}),
         "port_states": sorted(port_states),
         # The device the loss was declared on: the timeouts name it, and without them the
         # departure from SLAVE does.
         **iface_field(*([n.iface for n in timeouts]
                         or [departure.iface if departure is not None else ""]))},
        tuple(dict.fromkeys(evidence)))


@rule("path_delay_step",
      "a step in measured path delay, or delays that are physically impossible",
      Severity.MAJOR,
      "did the physical path change, or did the timestamps?")
def _path_delay_step(c: Ctx) -> Optional[RawFinding]:
    """Negative or stepped path delay, graded by whether it is still happening.

    Path delay is arithmetic over a pair of timestamps, so anything that moves a clock
    between them — a servo step, a restart's first pull-in, a second writer on
    CLOCK_REALTIME — prints a burst of negative delays that is over by the next samples.
    A timestamping fault, by contrast, keeps producing them. Both are worth a line; only
    one of them is worth MAJOR, and grading them alike is what put "8 of 61 path delays
    negative" in the headline of a closing report about a station that had recovered, and
    kept three separate faults inside one incident for 1235 s.

    The discriminator is recency, not size: negatives in the newest third of the window
    are still arriving, negatives only behind it have stopped. Nothing here decides which
    cause it was — but the fields do say whether the daemon restarted first, because that
    is the coincidence a reader otherwise has to guess at.
    """
    delays = c.window.delays()
    if len(delays) < c.det.min_samples:
        return None
    negative = [d for d in delays if d[1] < 0]
    values = [d[1] for d in delays]
    split = max(1, len(values) * 2 // 3)
    before, after = median(values[:split]), median(values[split:])
    step = abs((after or 0.0) - (before or 0.0))
    stepped = step >= c.det.delay_step_ns
    # How far a delay has to go below zero before the sign means more than the jitter. On a
    # direct fibre the path is 8 ns and timestamp granularity straddles zero, so -12 ns
    # against a +34 ns median is the same measurement twice, not impossible geometry — and
    # it took a closing report's headline once, and then opened an incident of its own on a
    # station that had already recovered. Delays that are ALL negative are exempt: that is
    # not jitter around zero, whatever its size.
    positive = [v for v in values if v >= 0]
    band = max(2.0 * (median(positive) if positive else 0.0), c.det.delay_noise_ns)
    worst_negative = min((d[1] for d in negative), default=0.0)
    substantial = bool(negative) and (not positive or abs(worst_negative) > band)
    if not stepped and not substantial:
        return None
    newest = delays[split:]
    newest_negative = [d for d in newest if d[1] < 0]
    restart = c.window.last_restart_mono_s
    after_restart = bool(restart is not None and negative
                         and negative[0][0] >= restart)
    # A daemon inside its own settle window has just stepped its clock on purpose, and the
    # delay arithmetic runs across that step: both the burst of negatives and the median
    # moving by hundreds of microseconds are the pull-in. The profile already says how long
    # a pull-in may take, so this is the one place the two facts can be put together
    # without guessing — the finding is still made, it just does not raise an alarm.
    settling = restart is not None and (c.log_now - restart) <= c.pp.settle_s
    # linuxptp keeps printing s2 while it corrects a large offset, so the servo state does
    # not say whether the station is steady — the offsets do. A daemon whose own offsets are
    # outside budget is actively steering, the delay filter moves with it (792 854 ns to
    # 10 476 ns in four seconds, measured), and that is one event with one severity: the
    # offset rule's. Reporting the delays too is right; alarming twice is not.
    budget = c.pp.budget_ns
    graded = c.window.gradeable()[-len(newest):]
    correcting = bool(budget and graded
                      and sum(1 for s in graded
                              if abs(s.offset_ns or 0.0) > budget) * 2 > len(graded))
    # No gradeable sample at all is the strongest form of "not steady": the servo has not
    # been locked long enough for any offset here to mean anything, so neither does a delay
    # measured beside it.
    steady = bool(graded) and not correcting and not settling
    ongoing = (len(newest_negative) >= NEGATIVE_DELAY_FLOOR
               and len(newest_negative) * 2 > len(newest)
               and substantial)
    since = negative[0][0] if negative else delays[split][0]
    quoted = (newest_negative or negative or [delays[split]])[-1]
    evidence = list(dict.fromkeys([negative[0][2] if negative else delays[split][2],
                                   quoted[2]]))
    settled_note = ((f", within the {c.pp.settle_s:.0f} s settle window of a restart "
                     f"{c.log_now - restart:.0f} s ago" if settling else "")
                    + (", while this daemon's own offsets are outside budget"
                       if correcting else "")
                    + (", and no sample here is old enough past a lock to be graded"
                       if not graded else ""))
    if negative:
        age = c.log_now - negative[-1][0]
        summary = (f"{len(negative)} of {len(delays)} path delays negative, worst "
                   f"{worst_negative:.0f} ns, newest {age:.0f} s ago"
                   + (f" ({len(newest_negative)} in the newest third of the window)"
                      if newest_negative else ", none in the newest third")
                   + ("" if substantial else
                      f", none of them past the {band:.0f} ns band the positive delays "
                      f"here sit in")
                   + (", all after this daemon restarted" if after_restart else "")
                   + settled_note)
    else:
        summary = (f"path delay moved {step:.0f} ns "
                   f"({before:.0f} -> {after:.0f} ns) within the window" + settled_note)
    return RawFinding(
        "path_delay_step",
        Severity.MAJOR if (stepped or ongoing) and steady else Severity.WARNING,
        c.name, since, summary,
        {"negative_delays": len(negative), "delays_seen": len(delays),
         "negative_in_newest_third": len(newest_negative),
         "delays_in_newest_third": len(newest),
         "worst_negative_ns": worst_negative if negative else None,
         "noise_band_ns": round(band, 1),
         "steady_state": steady,
         "newest_negative_s_ago": (round(c.log_now - negative[-1][0], 1)
                                   if negative else None),
         "all_negatives_after_restart": bool(after_restart),
         "inside_settle_window": settling,
         "offsets_outside_budget_now": correcting,
         "median_before_ns": before, "median_after_ns": after,
         "step_ns": round(step, 1), "step_threshold_ns": c.det.delay_step_ns,
         **iface_field(followed_device(c.window))},
        tuple(evidence))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

#: Abstentions that mean the detector cannot grade the station AT ALL. They are worth
#: a record on their own, with no finding beside them: a detector that reads the wrong
#: file reports nothing wrong, and silence is indistinguishable from health.
BLOCKING = (AbstentionCode.UNRECOGNISED_FORMAT,)

#: Abstentions that a finding about the same daemon already states. Suppressed there,
#: because a second copy of the same fact is bytes in a prompt somebody pays for.
#:
#: NEVER_LOCKED is deliberately NOT in this list even though a ``never_locked`` finding
#: usually accompanies it. The finding says the servo never reached s2; the abstention
#: says the consequence — that every budget number in this record is absent rather than
#: met — and a reader who has only the finding may still report the offsets as fine.
_GRADING_GAP = (AbstentionCode.NO_SAMPLES, AbstentionCode.BASELINE_TOO_SHORT)


# ---------------------------------------------------------------------------
# The clock tree under the daemons
# ---------------------------------------------------------------------------

#: How long after a daemon (re)start a DPLL leaving its normal state is the station's own
#: start-up sequence and not news: on GNRd start_ptp_ref.sh disconnects the pps DPLL's input
#: ten seconds into every PTP start and re-arms the 1 PPS that feeds it 55 s later.
DPLL_AFTER_RESTART_S = 120.0
#: A feed that wrote every minute and has been silent for three is no longer watching.
DPLL_FEED_SILENT_S = 180.0


@rule("dpll_lock_changed",
      "one of this station's DPLLs (the profile's dpll.clock_ids) is out of the lock "
      "state the profile declares normal for it, from the DPLL feed",
      Severity.WARNING,
      "did the DPLL lose its input on its own, or because what feeds it moved?")
def _dpll_lock_changed(c: Ctx) -> Optional[RawFinding]:
    """Registered for the guide; evaluated for the station once, by ``dpll_findings``."""
    return None


def dpll_findings(now: float, profile: Profile, stream: Stream,
                  others: Sequence[RawFinding]) -> List[RawFinding]:
    """The station's DPLLs that are out of their normal state, graded by what explains it.

    WARNING when nothing on the PTP side does: no finding of WARNING or above, and no
    daemon restart within ``DPLL_AFTER_RESTART_S`` of it, on either side (a start script
    may move the DPLL's input before the daemon prints its first line: m12 on GNRd lost
    1PPS_IN0 6 s before ptp4l's restart, and the analyst read that order as cause and
    effect) — the m13 case, a DPLL in
    holdover under a servo still in budget, which no daemon's line can show. INFO, as
    context of the incident those findings already opened, when they do: on a station
    whose DPLL follows its own PHC (``dpll.inputs_from_phc``) a timing fault shakes that
    input, and the 2026-10-23 sweep read the resulting holdover as the cause three times.
    After a restart and nothing else, no finding at all: that is the start-up sequence.

    Only on a station whose profile names its DPLLs; a DPLL nobody declared has no normal
    state to be out of.
    """
    if not profile.dpll_clock_ids:
        return []
    explained = [f for f in others if f.severity.rank >= Severity.WARNING.rank]
    restarts = [(name, w.last_restart_mono_s) for name, w in stream.windows.items()
                if w.last_restart_mono_s is not None]
    out: List[RawFinding] = []
    for dev in stream.dpll.devices.values():
        if dev.clock_id not in profile.dpll_clock_ids:
            continue
        normal = tuple(profile.dpll_normal.get(dev.type) or ("locked", "locked-ho-acq"))
        if dev.lock in normal:
            continue
        near = sorted(((abs(dev.since_mono_s - t), name, dev.since_mono_s - t)
                       for name, t in restarts
                       if abs(dev.since_mono_s - t) <= DPLL_AFTER_RESTART_S))
        after_restart = bool(near)
        if after_restart and not explained:
            continue
        lost = stream.dpll.last_input.get(dev.id, "")
        source = profile.dpll_inputs_from_phc.get(lost, "")
        downstream = bool(explained) or after_restart
        fields: Dict[str, Any] = {
            "device": dev.id, "type": dev.type, "module": dev.module,
            "lock_status": dev.lock, "normal": "/".join(normal),
            "input_lost": lost or "none known",
            "for_s": round(max(0.0, now - dev.since_mono_s), 1)}
        if source:
            fields["input_fed_by"] = source
        fields["downstream_of_ptp"] = downstream
        if near:
            # Signed, DPLL change minus restart: negative = the DPLL moved first.
            fields["restart_of"] = near[0][1]
            fields["s_from_restart"] = round(near[0][2], 1)
        why = (f", the input it followed ({lost}) being {source}" if source
               else f", having followed {lost}" if lost else "")
        headline = (f"DPLL {dev.id} ({dev.module} {dev.type}) is {dev.lock}, not its normal "
                    f"{'/'.join(normal)}, for {fields['for_s']:.0f} s{why}"
                    + (f"; {abs(near[0][2]):.0f} s {'before' if near[0][2] < 0 else 'after'} "
                       f"{near[0][1]} restarted: part of that restart" if near else
                       "; the PTP findings beside it come first in the chain"
                       if downstream and source else
                       "; nothing on the PTP side explains it" if not downstream else ""))
        out.append(RawFinding(
            "dpll_lock_changed", Severity.INFO if downstream else Severity.WARNING,
            DPLL_FEED, dev.since_mono_s, headline, fields,
            (dev.line,) + stream.dpll.recent_pin_lines(dev.since_mono_s - 5.0)))
    return out


def evaluate(now: float, profile: Profile, stream: Stream,
             live: bool = False) -> Tuple[List[RawFinding], List[Abstention]]:
    """Every rule against every declared daemon, plus what could not be graded.

    ``live`` tells the rules whether ``now`` is a real clock reading or a position in
    a replay. Only ``station_silent`` cares, and it is the difference between noticing
    that a station died and inventing that the file ended.
    """
    findings: List[RawFinding] = []
    for name, window in stream.windows.items():
        ctx = Ctx(now, profile, stream, name, window, live=live)
        for spec in RULES:
            found = spec.fn(ctx)
            if found is not None:
                findings.append(found)
    findings += dpll_findings(now, profile, stream, findings)
    findings.sort(key=lambda f: (-f.severity.rank, f.since_mono_s))
    return findings, abstentions(profile, stream, findings)


def abstentions(profile: Profile, stream: Stream,
                findings: Sequence[RawFinding] = ()) -> List[Abstention]:
    """What the detector could not assess, as codes a table can act on.

    This is the most useful part of the payload for the stage after it. "No announce
    evidence in the window" is not a complaint about the log; it is the reason to go
    and look at the wire, and the only stage that can look is the one on the station.
    """
    out: List[Abstention] = []
    det = profile.detector
    # Over the window and not the feed: see ``Stream._ingest``.
    lines, unparsed = stream.ingest_in_window()
    if lines >= 20 and stream.unparsed_fraction() > det.unparsed_fraction:
        out.append(Abstention(
            AbstentionCode.UNRECOGNISED_FORMAT, "ingest",
            f"{unparsed} of {lines} lines in the window carried "
            f"no daemon and no monotonic stamp"))

    for name, w in stream.windows.items():
        pp = w.profile
        if w.first_seen_mono_s is None:
            continue                        # process_absent already states this
        # A daemon that only summarises has no per-update line to grade, ever: its
        # NO_SAMPLES and NEVER_LOCKED are how it logs, not what is happening to it.
        summary_only = not w.samples and bool(w.summaries)
        if not w.samples:
            out.append(Abstention(
                AbstentionCode.NO_SAMPLES, name,
                "summary lines only, which carry no servo state"
                if w.summaries else "lines but no servo output", standing=summary_only))
        if pp.budget_ns is None:
            out.append(Abstention(
                AbstentionCode.SIGNAL_NOT_IN_PROFILE, f"{name}.budget_ns",
                "no time-error budget declared, so offsets were not graded"))
        if pp.max_adj_ppb is None:
            out.append(Abstention(
                AbstentionCode.SIGNAL_NOT_IN_PROFILE, f"{name}.max_adj_ppb",
                "frequency headroom unknown, so railing was not graded"))
        # Why there is no baseline matters as much as that there is none. "8 settled
        # samples needed, 3 present" invites a reader to treat the window as unknown;
        # "…, the servo having restarted 12 s ago" says the numbers in this record are a
        # pull-in and will be gradeable shortly, which is a different report.
        since = f", {w.epoch_reason}" if (w.restarts or w.resumes) else ""
        if not w.ever_locked and w.has_output:
            out.append(Abstention(
                AbstentionCode.NEVER_LOCKED, name,
                f"no post-lock statistics exist for this window{since}",
                standing=summary_only))
        elif w.ever_locked and len(w.gradeable()) < det.min_samples:
            out.append(Abstention(
                AbstentionCode.BASELINE_TOO_SHORT, name,
                f"{len(w.gradeable())} settled samples, {det.min_samples} needed"
                f"{since}"))
        if pp.role in NETWORK_ROLES and not _following_master(w):
            out.append(Abstention(
                AbstentionCode.NO_ANNOUNCE_DATA, name,
                "no master line, no port in SLAVE and nothing locked in this window"))
        if profile.announce_interval_s is None and pp.role in NETWORK_ROLES:
            out.append(Abstention(
                AbstentionCode.SIGNAL_NOT_IN_PROFILE, "announce_interval_s",
                "announce period unknown, so reference loss was counted in events "
                "and not in cycles"))

    # A DPLL feed that has spoken and gone quiet: the clock tree is unwatched, which is not
    # the same as healthy. Never raised for a station that runs no feed at all.
    last = stream.dpll.last_mono_s
    if (profile.dpll_clock_ids and last is not None and stream.latest_mono_s is not None
            and stream.latest_mono_s - last > DPLL_FEED_SILENT_S):
        out.append(Abstention(
            AbstentionCode.DPLL_FEED_SILENT, DPLL_FEED,
            f"the DPLL feed wrote nothing for {stream.latest_mono_s - last:.0f} s; it "
            f"writes a heartbeat every minute"))
    explained = {f.process for f in findings}
    return [a for a in out
            if not (a.code in _GRADING_GAP and a.subject in explained)]


def _following_master(w: ProcessWindow) -> bool:
    """Positive evidence, in this window, that a master is being followed.

    Asked this way round on purpose. linuxptp does not log the announces it receives,
    so "no announce lines" is the NORMAL state of a healthy slave, and an abstention
    keyed on their absence fires forever on a perfectly locked station and teaches the
    stage after it to run a packet capture every five seconds. What is worth
    abstaining about is the absence of any positive sign at all.

    Positive for THIS process. A daemon restarted into a domain nobody transmits in has
    a window full of the previous instance's locked samples, and counting those as
    evidence of a master delays the one abstention that sends somebody to look at the
    wire by a whole window — which is what happened: the wire capture that found the
    fault was ordered 208 s after the daemon went blind.
    """
    if LOCKED_STATE in {s.servo for s in w.current_samples()}:
        return True
    if "SLAVE" in set(w.port_state.values()):
        return True
    return w.last_notice_this_run("master_selected", "foreign_master") is not None


def spec_for(rule_id: str) -> Optional[RuleSpec]:
    return next((s for s in RULES if s.id == rule_id), None)


def open_questions(observation) -> Tuple[str, ...]:
    """Every question a record leaves open: its own first, then its rules'.

    The rules' questions are not in the record. They are the same sentence in every
    record that fires the same rule, both agents already carry all of them in the guide's
    rule table, and a record's ``questions`` has one job that the table cannot do: the
    disagreement only this station is in, with the name and the age in it. Six generic
    sentences beside it cost 350 bytes of a prompt that has 8 KB and buried the one that
    was measured — in the two largest closing records of the 2026-09-11 sweep the whole
    block went over the analyst's budget and was dropped, stray port name and all.

    Everyone who reads a record inside this process joins the two back together here,
    where it is free. A human reading the report has no rule table, so the join is what
    the report prints.

    Deduplicated, first sighting kept. A record stored before the questions were split
    still carries its rules' sentences in ``questions``, and joining the table back on top
    printed the same step twice under "Do this next" (inc-f7ef79e7c29c).
    """
    findings = observation.findings or observation.cleared
    return tuple(dict.fromkeys((*observation.questions,
                                *questions_for([f.rule for f in findings]))))


def questions_for(rule_ids) -> Tuple[str, ...]:
    """The open questions of whichever rules fired, in the order they fired.

    Questions and not hypotheses. The detector is entitled to say what its evidence
    cannot settle; it is not entitled to guess the answer, and the moment it does the
    stages after it start agreeing with it instead of measuring.
    """
    seen: List[str] = []
    for rule_id in rule_ids:
        spec = spec_for(rule_id)
        if spec and spec.question not in seen:
            seen.append(spec.question)
    return tuple(seen)


# Rules graded against the daemon's own past, registered after the ones above so this
# table is unchanged; ``drift`` says why they keep memory the window does not.
from . import drift as _drift  # noqa: E402  (importing it registers its rules)

_profile_abstentions = abstentions


def abstentions(profile: Profile, stream: Stream,  # noqa: F811
                findings: Sequence[RawFinding] = ()) -> List[Abstention]:
    """The profile's abstentions, then the baseline's: see ``drift.abstentions``."""
    out = _profile_abstentions(profile, stream, findings)
    return out + _drift.abstentions(profile, stream, findings, out)
