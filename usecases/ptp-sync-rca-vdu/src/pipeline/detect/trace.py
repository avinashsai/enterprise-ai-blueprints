# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""What the detector did on one tick, for a human watching it work.

The detector is deliberately quiet: it emits a record when its finding set CHANGES and
says nothing otherwise. That is right for a pipeline and wrong for an operator, who
watches a healthy station and cannot tell "graded, nothing wrong" from "reading the
wrong file", "no samples yet" or "process crashed twenty minutes ago". This module is
the second output nobody ships: every tick, what was read, what each rule measured,
and which of the six decisions the detector took.

It prints in two shapes, for two different questions. The STREAM (``stream_lines``) is
one line per measurement — the offset, the frequency, the delay, and one word for
whether the detector considers the station clean — and is what somebody watching a
station wants. The MATRIX (``lines``) is every rule against every daemon with the
numbers and thresholds it compared, and is what somebody who disagrees with a grade
wants. The stream is a view of the matrix, never a second opinion about it.

THREE RULES THIS MODULE OBEYS, and they are what make it safe to trust.

*It never re-decides.* A measurement line here reports numbers and the thresholds in
force beside them. It does not say "did not fire because" — the rule already answered
that by returning nothing, and a second implementation of the same judgement would
drift from the first and then lie with authority.

*It reads the same accessors the rules read.* Nothing here computes a value its own
way. If a number appears in a trace and in a finding, it came from one place.

*It costs nothing when nobody is watching.* The detector builds a view only when a
sink is attached, so a station running without ``--verbose`` does the work it did
before this module existed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ..contracts import Abstention, LineShape, Severity, worst
from .profile import NETWORK_ROLES
from .ptp_log import Event, EventKind
from .rules import (FLAP_ROUND_TRIPS_MIN, RULES, Ctx, RawFinding, flap_trips,
                    offset_moves, reference_back, step_news_since)
from .vocab import departure_of
from .window import LOCKED_STATE, ProcessWindow, Stream, median, port_label

#: The six things a tick can decide. Four of them already have names in the contract
#: (``Emit``); these are the three that do not, because they produce no document — and
#: they are exactly the ones an operator cannot otherwise see.
HELD = "held"        # something is wrong and we have already said so, unchanged
QUIET = "quiet"      # nothing fired and nothing was blocked
RESIDUE = "residue"  # mild, still true, and the tail of an incident already closed

#: The tag on a measurement line. Three words, because an operator reading a stream of
#: offsets needs to know which of three things is true, and the third one is the
#: dangerous one: CLEAN is graded and within budget, DIRTY is graded and not, and BLIND
#: is not graded at all — the detector could not read the log well enough to have an
#: opinion, which is the failure that otherwise looks exactly like health.
CLEAN = "CLEAN"
DIRTY = "DIRTY"
BLIND = "BLIND"


@dataclass(frozen=True)
class RuleView:
    """One rule against one daemon: whether it fired, and what it was looking at."""

    rule: str
    process: str
    fired: bool
    severity: Optional[Severity]
    measured: str


@dataclass(frozen=True)
class ProcessView:
    """One daemon's window as the rules found it."""

    name: str
    role: str
    first_seen_mono_s: Optional[float]
    last_output_mono_s: Optional[float]
    behind_freshest_s: Optional[float]
    grace_s: float
    samples_in_window: int
    samples_total: int
    summaries_in_window: int
    notices_in_window: int
    #: What those notices were, busiest first: the same tally the record carries.
    notices_said: Mapping[str, int]
    servo_state: Optional[int]
    ever_locked: bool
    locked_now: bool
    gradeable: int
    median_abs_offset_ns: Optional[float]
    budget_ns: Optional[float]
    last_delay_ns: Optional[float]
    last_freq_ppb: Optional[float]
    port_states: Tuple[str, ...]
    rules: Tuple[RuleView, ...] = ()

    def digest(self) -> str:
        """The one-line form that goes on a tick header.

        A daemon that stopped writing is described as silent and not by its last servo
        state. The state is still true of the last sample and says nothing about now:
        "locked" beside a daemon that went quiet ten seconds ago is the one reading of
        this line that would reassure somebody who should be worried.
        """
        if self.first_seen_mono_s is None:
            return f"{self.name}: nothing logged"
        stale = (self.behind_freshest_s is not None
                 and self.behind_freshest_s > self.grace_s)
        state = (f"SILENT {self.behind_freshest_s:.0f} s" if stale
                 else "locked" if self.locked_now
                 else f"s{self.servo_state}" if self.servo_state is not None
                 else "no servo state")
        parts = [state, f"{self.samples_in_window} samples"]
        if self.median_abs_offset_ns is not None:
            parts.append(f"med |offset| {self.median_abs_offset_ns:.0f} ns")
        elif self.summaries_in_window:
            parts.append(f"{self.summaries_in_window} summaries")
        if self.behind_freshest_s:
            parts.append(f"{self.behind_freshest_s:.0f} s behind")
        return f"{self.name}: " + ", ".join(parts)


@dataclass(frozen=True)
class TickView:
    """One evaluation of every rule against every daemon, and what came of it."""

    now_mono_s: float
    log_now_mono_s: Optional[float]
    decision: str                    # an ``Emit`` value, or HELD/QUIET/RESIDUE
    why: str
    signature: str
    counts: Mapping[str, int]
    processes: Tuple[ProcessView, ...]
    findings: Tuple[RawFinding, ...] = ()
    abstentions: Tuple[Abstention, ...] = ()
    blocking: Tuple[Abstention, ...] = ()
    incident_id: Optional[str] = None
    record_seq: Optional[int] = None
    severity: Optional[Severity] = None
    #: Daemons the log carries and the profile does not declare — a profile error, and
    #: invisible in a record because nothing about them is graded.
    undeclared: Optional[Mapping[str, int]] = None
    #: What the daemons wrote that no rule reads, as the record would carry it. Here so
    #: that somebody watching a station sees the material at the tick it was measured on,
    #: which is the one thing a record cannot show: a record only exists when a finding
    #: changed, and the shapes move on ticks where nothing fires.
    wrote: Tuple[LineShape, ...] = ()


# ---------------------------------------------------------------------------
# What each rule was looking at
# ---------------------------------------------------------------------------
# One function per rule id, reading the same window accessors the rule reads. Each
# reports measurements and the threshold beside them, in that order, and stops there.

def _m_process_absent(c: Ctx) -> str:
    span = c.stream.observed_span(c.log_now)
    siblings = [n for n, w in c.stream.windows.items() if n != c.name and w.has_output]
    first = c.window.first_seen_mono_s
    return (f"first line {'never' if first is None else f'{first:.1f} s'}, "
            f"log readable for {span:.0f} s (settle {c.pp.settle_s:.0f} s), "
            f"{len(siblings)} sibling(s) logging")


def _m_samples_stopped(c: Ctx) -> str:
    freshest = c.stream.freshest()
    last_out = c.window.last_output_mono_s
    if last_out is None:
        return f"no output at all yet, grace {c.pp.grace_s:.1f} s"
    behind = 0.0 if freshest is None else max(0.0, freshest[1] - last_out)
    return (f"last output {last_out:.1f} s, {behind:.1f} s behind "
            f"{freshest[0] if freshest else 'nothing'}, grace {c.pp.grace_s:.1f} s")


def _m_station_silent(c: Ctx) -> str:
    if not c.live:
        return "replay: this rule needs a real clock and is not evaluated"
    freshest = c.stream.freshest()
    if freshest is None:
        return "no declared daemon has written anything yet"
    grace = max(w.profile.grace_s for w in c.stream.windows.values())
    return (f"clock {c.now:.1f} s, freshest daemon {freshest[0]} at {freshest[1]:.1f} s "
            f"({c.now - freshest[1]:.1f} s ago), grace {grace:.1f} s")


def _m_never_locked(c: Ctx) -> str:
    w = c.window
    if w.first_seen_mono_s is None:
        return "no lines, so nothing to settle"
    age = c.log_now - w.first_seen_mono_s
    lock = w.first_lock_mono_s
    return (f"ever locked {'yes at ' + f'{lock:.1f} s' if lock is not None else 'no'}, "
            f"{age:.0f} s of output (settle {c.pp.settle_s:.0f} s), "
            f"{_states(w)}")


def _m_lock_lost(c: Ctx) -> str:
    w = c.window
    if not w.ever_locked:
        return "never locked, so a lock cannot have been lost"
    unlocked = w.unlocked_since_mono_s
    floor = 2 * c.pp.sample_interval_s
    if unlocked is None:
        return f"locked now, {w.lock_losses_in_window} loss(es) in the window"
    return (f"out of lock since {unlocked:.1f} s "
            f"({c.log_now - unlocked:.1f} s, needs {floor:.1f} s), "
            f"{w.lock_losses_in_window} loss(es) in the window")


def _m_lock_flapping(c: Ctx) -> str:
    changes = list(c.window.port_changes)
    left = [p for p in changes if p.from_state == "SLAVE"]
    trips = flap_trips(changes)
    return (f"{len(left)} departure(s) from SLAVE in the window, {len(trips)} of them "
            f"back in SLAVE on the same port (fires at {FLAP_ROUND_TRIPS_MIN}), "
            f"{_states(c.window)}")


def _m_offset_out_of_budget(c: Ctx) -> str:
    budget = c.pp.budget_ns
    if budget is None:
        return "no budget_ns in the profile: offsets are not graded, and it abstains"
    k, m = c.det.breach_of_last
    recent = c.window.gradeable()[-m:]
    over = [s for s in recent if abs(s.offset_ns or 0.0) > budget]
    med = median([abs(s.offset_ns or 0.0) for s in recent])
    return (f"budget {budget:.0f} ns, {len(recent)} of the last {m} post-lock samples "
            f"available, {len(over)} over budget (fires at {k}), "
            f"median |offset| {'n/a' if med is None else f'{med:.0f} ns'}")


def _m_offset_stepped(c: Ctx) -> str:
    moves, floor = offset_moves(c)
    if floor is None:
        return "no budget_ns in the profile: movements are not graded, and it abstains"
    if not moves:
        return ("no pair of adjacent locked post-lock samples close enough together to "
                "attribute a movement to one interval")
    worst = max(moves, key=lambda m: m.moved_ns)
    beyond = [m for m in moves if m.beyond(floor)]
    since = step_news_since(c)
    news = [m for m in beyond if m.after.mono_s >= since]
    return (f"{len(moves)} post-lock movement(s), worst {worst.moved_ns:.0f} ns in "
            f"{worst.over_s:.2f} s at {worst.before.freq_ppb:+.0f} ppb "
            f"(steering explains {worst.explained_ns:.0f} ns, floor {floor:.0f} ns), "
            f"{len(beyond)} beyond steering, {len(news)} of them since "
            f"{since:.1f} s (reports those)")


def _m_frequency_railed(c: Ctx) -> str:
    limit = c.pp.max_adj_ppb
    if limit is None:
        return "no max_adj_ppb in the profile: railing is not graded, and it abstains"
    _, m = c.det.breach_of_last
    recent = c.window.freqs()[-m:]
    worst = max((abs(f) for _, f, _ in recent), default=None)
    return (f"limit {limit:.0f} ppb (rail at {0.9 * limit:.0f}), {len(recent)} of {m} "
            f"frequency samples, worst "
            f"{'n/a' if worst is None else f'{worst:.0f} ppb'}")


def _m_reference_lost(c: Ctx) -> str:
    w = c.window
    if c.pp.role not in NETWORK_ROLES:
        return f"role {c.pp.role}: takes no time from the wire, so not evaluated"
    timeouts = w.notice_count("announce_timeout")
    named = w.last_notice("master_selected", "foreign_master")
    proofs = [t for t in (named.mono_s if named else None, w.last_sample_mono_s)
              if t is not None]
    interval = c.profile.announce_interval_s
    since = max(proofs) if proofs else None
    cycles = (None if since is None or not interval
              else (c.log_now - since) / interval)
    newest = w.last_notice("announce_timeout")
    back = reference_back(w)
    return (f"{timeouts} announce timeout(s)"
            + (f", newest {c.log_now - newest.mono_s:.0f} s ago" if newest else "")
            + f", last master evidence "
            f"{'none' if since is None else f'{since:.1f} s'}"
            + (f" ({cycles:.0f} announce cycles ago)" if cycles is not None else
               ", announce interval not in the profile")
            + (f", followed again since {back[0]:.1f} s ({back[1]})" if back else "")
            + f", {_states(c.window)}")


def _m_path_delay_step(c: Ctx) -> str:
    delays = c.window.delays()
    if len(delays) < c.det.min_samples:
        return (f"{len(delays)} path delay samples, {c.det.min_samples} needed "
                f"before a step can be measured")
    values = [d[1] for d in delays]
    split = max(1, len(values) * 2 // 3)
    before, after = median(values[:split]), median(values[split:])
    step = abs((after or 0.0) - (before or 0.0))
    negative = [d for d in delays if d[1] < 0]
    recent = sum(1 for d in delays[split:] if d[1] < 0)
    return (f"{len(delays)} delays, {len(negative)} negative "
            f"({recent} in the newest third"
            + (f", newest {c.log_now - negative[-1][0]:.0f} s ago" if negative else "")
            + f"), median {before:.0f} -> {after:.0f} ns = step {step:.0f} ns "
            f"(threshold {c.det.delay_step_ns:.0f} ns)")


def _m_config_changed(c: Ctx) -> str:
    changes = c.stream.changes_by(c.name)
    if not changes:
        return ("no option this daemon printed for itself differs from an earlier print "
                "of the same option in this log")
    last = changes[-1]
    moves = ", ".join(f"{ch.option} {ch.was}->{ch.now}" for ch in changes[-3:])
    return (f"{len(changes)} change(s), newest at {last.mono_s:.1f} s: {moves}"
            f"; locked since then: {'yes' if c.window.locked_now else 'no'}")


def _m_daemon_restarted(c: Ctx) -> str:
    w = c.window
    if w.last_restart_mono_s is None:
        return f"{w.restarts} restart(s): nothing in this window dates a start-up"
    age = c.log_now - w.last_restart_mono_s
    return (f"{w.restarts_in_window} restart(s) in the window, {w.restarts} since this "
            f"feed began, newest {age:.0f} s ago at "
            f"{w.last_restart_mono_s:.1f} s (reports within {c.det.window_s:.0f} s), "
            f"{len(w.current_samples())} sample(s) since, locked since: "
            f"{'yes' if w.locked_now else 'no'}")


def _m_dpll_lock_changed(c: Ctx) -> str:
    """Graded for the station, not per daemon: what the DPLL feed has said so far."""
    if not c.profile.dpll_clock_ids:
        return "not graded: this station's profile names no DPLL (dpll.clock_ids)"
    mine = [d for d in c.stream.dpll.devices.values()
            if d.clock_id in c.profile.dpll_clock_ids]
    if not mine:
        return "graded for the station from the DPLL feed; no line from it yet"
    return "graded for the station from the DPLL feed: " + "; ".join(
        f"dpll {d.id} {d.type} {d.lock}" for d in mine)


MEASURES: Dict[str, Callable[[Ctx], str]] = {
    "dpll_lock_changed": _m_dpll_lock_changed,
    "process_absent": _m_process_absent,
    "samples_stopped": _m_samples_stopped,
    "station_silent": _m_station_silent,
    "never_locked": _m_never_locked,
    "lock_lost": _m_lock_lost,
    "lock_flapping": _m_lock_flapping,
    "config_changed": _m_config_changed,
    "daemon_restarted": _m_daemon_restarted,
    "offset_out_of_budget": _m_offset_out_of_budget,
    "offset_stepped": _m_offset_stepped,
    "frequency_railed": _m_frequency_railed,
    "reference_lost": _m_reference_lost,
    "path_delay_step": _m_path_delay_step,
}


def _states(w: ProcessWindow) -> str:
    ports = ", ".join(f"{port_label(p)}={s}" for p, s in sorted(w.port_state.items()))
    return ports or "no port state seen"


def _measured(rule_id: str, ctx: Ctx) -> str:
    """What this rule was looking at, or an honest admission that nobody wrote it.

    A rule with no measurement function gets a sentence saying so rather than a
    plausible one: a trace that invents an explanation for a rule it does not know is
    worse than a trace with a gap in it.
    """
    fn = MEASURES.get(rule_id)
    if fn is None:
        return "no measurement published for this rule"
    try:
        return fn(ctx)
    except Exception as exc:                # a trace must never take a detector down
        return f"measurement unavailable ({type(exc).__name__}: {exc})"


# ---------------------------------------------------------------------------
# Building a view
# ---------------------------------------------------------------------------

def build(now: float, profile, stream: Stream, findings, abstentions, blocking,
          signature: str, decision: str, why: str, live: bool = False,
          incident_id: Optional[str] = None, record_seq: Optional[int] = None,
          severity: Optional[Severity] = None) -> TickView:
    """One tick's view. Called only when somebody is watching."""
    fired = {(f.rule, f.process): f for f in findings}
    processes: List[ProcessView] = []
    for name, window in stream.windows.items():
        ctx = Ctx(now, profile, stream, name, window, live=live)
        views = tuple(
            RuleView(spec.id, name, (spec.id, name) in fired,
                     fired[(spec.id, name)].severity if (spec.id, name) in fired
                     else None,
                     _measured(spec.id, ctx))
            for spec in RULES)
        processes.append(_process_view(ctx, window, views))
    return TickView(
        now_mono_s=round(now, 3),
        log_now_mono_s=stream.latest_mono_s,
        decision=decision, why=why, signature=signature,
        # The vocabulary's own counts alongside the ingest's, the same way a record
        # carries them: "4 of 23 shapes" is the sentence that stops four lines of
        # material reading as the whole of what the station said.
        counts={**dict(stream.counts), **stream.vocab.counts()},
        processes=tuple(processes),
        findings=tuple(findings), abstentions=tuple(abstentions),
        blocking=tuple(blocking), incident_id=incident_id, record_seq=record_seq,
        severity=severity, undeclared=dict(stream.undeclared),
        wrote=stream.vocab.digest(now))


def _process_view(ctx: Ctx, w: ProcessWindow, rules: Tuple[RuleView, ...]) -> ProcessView:
    freshest = ctx.stream.freshest()
    behind = (None if freshest is None or w.last_output_mono_s is None
              else max(0.0, freshest[1] - w.last_output_mono_s))
    servo = next((s.servo for s in reversed(w.samples) if s.servo is not None), None)
    offsets = w.offsets()
    delays, freqs = w.delays(), w.freqs()
    return ProcessView(
        name=ctx.name, role=w.profile.role,
        first_seen_mono_s=w.first_seen_mono_s,
        last_output_mono_s=w.last_output_mono_s,
        behind_freshest_s=behind, grace_s=w.profile.grace_s,
        samples_in_window=len(w.samples), samples_total=w.total_samples,
        summaries_in_window=len(w.summaries), notices_in_window=len(w.notices),
        notices_said=w.said(ctx.log_now),
        servo_state=servo, ever_locked=w.ever_locked, locked_now=w.locked_now,
        gradeable=len(w.gradeable()),
        median_abs_offset_ns=median(offsets) if offsets else None,
        budget_ns=w.profile.budget_ns,
        last_delay_ns=delays[-1][1] if delays else None,
        last_freq_ppb=freqs[-1][1] if freqs else None,
        port_states=tuple(f"{port_label(p)}={s}" for p, s in sorted(w.port_state.items())),
        rules=rules)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def lines(view: TickView, level: int = 1) -> List[str]:
    """The trace as text. Level 1 is one line a tick; level 2 adds every rule."""
    out = [_header(view)]
    for finding in view.findings:
        out.append(f"    FIRED {finding.rule}@{finding.process} "
                   f"{finding.severity.value} since {finding.since_mono_s:.1f} s: "
                   f"{finding.headline}")
    for abstention in (view.abstentions if level >= 2 else view.blocking):
        out.append(f"    abstain {abstention.code.value} on {abstention.subject}: "
                   f"{abstention.detail}")
    if level < 2:
        return out
    for process in view.processes:
        out.extend(_process_lines(process))
    if view.undeclared:
        out.append("    daemons in the log the profile does not declare: "
                   + ", ".join(f"{n} ({c} lines)"
                               for n, c in sorted(view.undeclared.items())))
    out.extend(_wrote_lines(view))
    return out


def _wrote_lines(view: TickView) -> List[str]:
    """The material, one line each, marked W so it cannot be read as a rule firing.

    Nothing here is graded, so nothing here gets CLEAN or DIRTY. What it answers for
    somebody watching is the question the matrix above cannot: the rules all passed and
    the station is still wrong — what is it saying?
    """
    if not view.wrote:
        return []
    tracked = view.counts.get("shapes_tracked")
    out = [f"    wrote (not graded, {len(view.wrote)} of "
           f"{tracked if tracked is not None else '?'} shapes):"]
    for entry in view.wrote:
        times = (f" x{departure_of(entry):.3g}"
                 if entry.versus_baseline in ("faster", "slower") else "")
        base = ("no baseline" if not entry.baseline_per_s
                else f"base {entry.baseline_per_s:.4g}/s over "
                     f"{entry.baseline_span_s:.0f} s")
        out.append(f"      W {entry.process[:8]:8} {entry.versus_baseline:14}"
                   f"{times:>8}  n={entry.in_window:<4} {entry.per_s:.4g}/s  "
                   f"{base}  | {entry.shape}")
        # Indented under their row, because they are not separate departures: they are the
        # same utterance, and a watcher counting W lines should count this row once.
        for companion in entry.with_lines:
            out.append(f"        + {companion}")
    return out


def _header(view: TickView) -> str:
    digests = " · ".join(p.digest() for p in view.processes)
    counts = view.counts
    ingest = (f"{counts.get('lines', 0)} lines / {counts.get('unparsed', 0)} unparsed "
              f"/ {counts.get('ungraded', 0)} ungraded")
    return (f"[tick {view.now_mono_s:.1f}] {_decision(view)} · {digests} · {ingest}")


def _decision(view: TickView) -> str:
    if view.decision == QUIET:
        return "quiet — nothing fired, nothing blocked"
    if view.decision == HELD:
        return f"held — {view.why}"
    if view.decision == RESIDUE:
        return f"residue — {view.why}"
    seq = f"#{view.record_seq}" if view.record_seq else ""
    severity = view.severity.value.upper() if view.severity else "?"
    return (f"EMITTED {view.decision} {severity} {view.incident_id or '?'}{seq} — "
            f"{view.why}")


def _process_lines(p: ProcessView) -> List[str]:
    if p.first_seen_mono_s is None:
        head = f"  {p.name} ({p.role}): nothing in the log at all"
    else:
        head = (f"  {p.name} ({p.role}): first {p.first_seen_mono_s:.1f} s, "
                f"last output "
                f"{'never' if p.last_output_mono_s is None else f'{p.last_output_mono_s:.1f} s'}"
                + (f" ({p.behind_freshest_s:.1f} s behind the freshest daemon)"
                   if p.behind_freshest_s else "")
                + f", grace {p.grace_s:.1f} s")
    second = (f"      {p.samples_in_window} samples in window "
              f"({p.samples_total} since start), {p.summaries_in_window} summaries, "
              f"{p.notices_in_window} notices"
              + (" (" + ", ".join(f"{k} ×{n}" for k, n in p.notices_said.items()) + ")"
                 if p.notices_said else "")
              + ", "
              f"{'locked' if p.locked_now else 'not locked'}"
              f"{'' if p.ever_locked else ' (never locked)'}, "
              f"{p.gradeable} gradeable")
    if p.budget_ns is not None:
        second += f", budget {p.budget_ns:.0f} ns"
    if p.port_states:
        second += f", ports {', '.join(p.port_states)}"
    out = [head, second]
    for rule in p.rules:
        mark = "FIRED" if rule.fired else "  -  "
        out.append(f"      {mark} {rule.rule:22} {rule.measured}")
    return out


# ---------------------------------------------------------------------------
# The readable stream: measurements, with the tick's own verdict beside them
# ---------------------------------------------------------------------------
# The rule matrix above answers "why did it decide that". This answers the question an
# operator actually asks while watching a station: what were the numbers, and were they
# fine. One line per measurement the detector read, one word for the grade.
#
# The verdict on a line is the verdict of the TICK THAT GRADED IT, taken from the tick's
# own answer — never recomputed here (see the third rule in this module's docstring). It
# is a statement about the window the sample fell in, not about that sample alone: a
# single offset over budget in a healthy window is CLEAN, because the detector needs
# several before it will say anything, and a line claiming otherwise would contradict the
# record.

def verdict(view: TickView) -> Tuple[str, str]:
    """The tag, and the reason to put beside it. Reads the tick, decides nothing."""
    if view.findings:
        rules = ", ".join(sorted({f"{f.rule}@{f.process}" for f in view.findings}))
        return DIRTY, f"{worst(f.severity for f in view.findings).value.upper()} {rules}"
    if view.blocking:
        return BLIND, ", ".join(sorted({f"{a.code.value} on {a.subject}"
                                       for a in view.blocking}))
    return CLEAN, ""


def stream_lines(view: TickView, events: Iterable[Event]) -> List[str]:
    """The measurements one tick graded, tagged with what that tick decided.

    ``events`` are the parsed lines that arrived since the previous tick, in order. A
    tick that graded nothing new still prints when it is not clean, or when its verdict
    has just changed — silence is the state an operator most needs told, and a daemon
    that stopped writing produces no lines to hang a tag on.
    """
    tag, why = verdict(view)
    out: List[str] = []
    for event in events:
        text = _measurement_text(event)
        if text is not None:
            out.append(f"[detect] {_stamp(event)} {_who(event):<16} {text}  {tag}"
                       + (f"  {why}" if why else ""))
            continue
        text = _happening_text(event)
        if text is not None:
            out.append(f"[detect] {_stamp(event)} {_who(event):<16} * {text}")
    return out


def tick_line(view: TickView) -> str:
    """One line for a tick with no new measurement in it: the tag and every daemon."""
    tag, why = verdict(view)
    return (f"[detect] {view.now_mono_s:9.1f} {'(no samples)':<16} "
            f"{'':32}  {tag}" + (f"  {why}" if why else "")
            + "  " + " · ".join(p.digest() for p in view.processes))


def decision_line(view: TickView) -> Optional[str]:
    """The line for a tick that produced a document, or ``None`` for the quiet ones."""
    if view.decision in (QUIET, HELD, RESIDUE):
        return None
    return f"[detect] {view.now_mono_s:9.1f} {_decision(view)}"


def _measurement_text(event: Event) -> Optional[str]:
    """A servo sample or an interval summary, in columns; ``None`` for anything else."""
    f = event.fields
    if event.kind is EventKind.SAMPLE:
        servo = f.get("servo")
        return (f"offset {_num(f.get('offset_ns'), 9)} ns  "
                f"freq {_num(f.get('freq_ppb'), 8, sign=True)} ppb  "
                f"delay {_num(f.get('delay_ns'), 7)} ns  "
                f"s{servo if servo is not None else '?'}"
                f"{' locked' if servo == LOCKED_STATE else '       '}")
    if event.kind is EventKind.SUMMARY:
        return (f"rms    {_num(f.get('rms_ns'), 9)} ns  "
                f"freq {_num(f.get('freq_ppb'), 8, sign=True)} ppb  "
                f"max   {_num(f.get('max_ns'), 7)} ns  summary")
    return None


def _happening_text(event: Event) -> Optional[str]:
    """The non-numeric lines worth seeing at the quietest level, and only those.

    A port transition and a named notice are what turn a column of offsets into a story;
    an unparsed line is the one ingest failure that looks like health. Everything else a
    daemon says is ``OTHER`` and waits for the level that shows ingest.
    """
    if event.kind is EventKind.PORT_STATE:
        f = event.fields
        return (f"port {f.get('port')} {f.get('from_state')} -> {f.get('to_state')} "
                f"on {f.get('reason')}")
    if event.kind is EventKind.NOTICE:
        return event.notice
    if event.kind is EventKind.UNPARSED:
        return f"unparsed: {event.line[:100]}"
    return None


def only_at_ingest(event: Event) -> bool:
    """True for a line the stream does not show, so the ingest level can show it.

    Derived from the two formatters above rather than from a second list of kinds: a
    hand-kept list is how a line ends up printed twice, or not at all.
    """
    return _measurement_text(event) is None and _happening_text(event) is None


def _stamp(event: Event) -> str:
    return "        ?" if event.mono_s is None else f"{event.mono_s:9.1f}"


def _who(event: Event) -> str:
    """The daemon, and the clock it was steering when it says which one.

    ``phc2sys`` reports one clock per line and a station has two timebases; a stream of
    offsets that does not say which clock each belongs to invites reading the system
    clock's error as the PHC's.
    """
    clock = event.fields.get("clock")
    if not clock or event.kind is not EventKind.SAMPLE:
        return event.process[:16]
    # CLOCK_REALTIME loses its prefix: every clock linuxptp names here carries it, so it
    # distinguishes nothing and costs the six columns that keep the line one line.
    short = str(clock)
    short = short[6:] if short.startswith("CLOCK_") else short
    return f"{event.process}/{short}"[:16]


def _num(value, width: int, sign: bool = False) -> str:
    if value is None:
        return "-".rjust(width)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)[:width].rjust(width)
    return f"{number:+.0f}".rjust(width) if sign else f"{number:.0f}".rjust(width)


def event_line(event: Event) -> str:
    """One parsed line, for the level that shows ingest.

    The unparsed lines are the point of this level. A log whose format the parser does
    not recognise is the failure mode that looks exactly like health, and the only way
    to see it before the abstention fires is to watch what ingest is doing.
    """
    if event.kind is EventKind.UNPARSED:
        return f"[line]  ---- unparsed: {event.line[:120]}"
    stamp = "?" if event.mono_s is None else f"{event.mono_s:.3f}"
    extra = ""
    if event.kind is EventKind.SAMPLE:
        servo = event.fields.get("servo")
        extra = (f" offset {event.fields.get('offset_ns')} ns, s{servo}"
                 f"{'' if servo != LOCKED_STATE else ' (locked)'}"
                 f", delay {event.fields.get('delay_ns')} ns")
    elif event.kind is EventKind.NOTICE:
        extra = f" {event.notice}"
    elif event.kind is EventKind.PORT_STATE:
        extra = (f" port {event.fields.get('port')} "
                 f"{event.fields.get('from_state')} -> {event.fields.get('to_state')} "
                 f"on {event.fields.get('reason')}")
    elif event.kind is EventKind.CONFIG:
        extra = f" {event.fields.get('key')}={event.fields.get('value')}"
    return f"[line] {stamp} {event.process} {event.kind.value}{extra}"


from . import drift as _drift  # noqa: E402  (the baseline rules publish their own)
MEASURES.update(_drift.MEASURES)
