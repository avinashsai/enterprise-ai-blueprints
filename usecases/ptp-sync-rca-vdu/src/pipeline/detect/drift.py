# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Subtle degradations: each daemon graded against its own recent past.

Every rule in ``rules.py`` grades a window against what the PROFILE permits: a budget, an
adjustment limit, a grace. That catches a station that has left its bounds, and nothing
that is still inside them, and most faults start inside them. A PHC whose offsets went
from 3 ns to 40 ns on a 100 ns budget, a system clock whose correction moved 400 ppb in a
minute, a path delay that started swinging by 60 ns, a daemon that began printing every
second and a half: each of those is a station that CHANGED, and none of them is a breach.

So the rules here grade a daemon's window against the same daemon's BASELINE: the
windows before it, in the same epoch, each reduced to one number. Four disciplines, and
each is there because leaving it out is a false alarm:

*Same daemon, same epoch.* The baseline is dropped the moment the epoch moves (a
restart, or samples resuming after a gap), because a new servo run has statistics of its
own and the old run's describe nobody. The price is that nothing here grades the first
minutes after a start, and the record says so: ``BASELINE_TOO_SHORT`` on
``<daemon>.baseline``.

*Settled, locked samples only.* A sample inside ``settle_s`` of the epoch, or of the last
sample that was not locked, belongs to a pull-in, and a pull-in is large by design. The
lock rules own those moments; these rules own the steady state. The same holds one link
up the chain: ``phc2sys`` follows a PHC that ``ptp4l`` (or ``ts2phc``) steers, so while
that daemon is pulling in, or silent past its grace and leaving the PHC to run free, the
follower's numbers are the leader's transient, and a baseline drawn from them compares
the recovery with the outage.

*A factor AND a floor.* A ratio alone fires on a daemon whose baseline is 2 ns and whose
window is 7; a floor alone fires on a noisy daemon that is exactly as noisy as it always
was. The factor is against the baseline, and the floor is a share of the budget the
profile states, so what counts as "grew" scales with what the site said matters.

*Hysteresis.* A rule fires on the full threshold and holds on half of it, against the
baseline FROZEN when it fired. Otherwise a degradation that lasts becomes its own
baseline and the finding clears while nothing has recovered. A change that has held for
the whole baseline horizon is adopted: past that point it is how the station is, and an
incident held open by it would swallow the next real fault.

Severity is the distance from what the profile permits, so everything here that is still
inside the budget is a WARNING and the budget rules grade what is outside it. No rule
here stands down for another. ``offset_stepped`` measured what that costs on the
2026-09-11 feed: a stand-down keyed on a test that flips as samples slide is a severity
change on every flip, and every severity change is a record.

These rules keep memory the window does not have (a window is two minutes and a baseline
fifteen), so unlike the rules in ``rules.py`` they are not pure functions of the window.
The memory is keyed by the window object and fed from the window's own deques at each
evaluation, which is why nothing in ingest had to change for it.
"""
from __future__ import annotations

import bisect
import math
import re
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from ..contracts import Abstention, AbstentionCode, Severity
from . import ptp_log
from .profile import ROLE_SYSTEM_CLOCK
from .rules import Ctx, RawFinding, rule, step_news_since
from .window import LOCKED_STATE, Notice, PortChange, ProcessWindow, Sample, median

#: How much of the daemon's own past a baseline is drawn from. Long enough to hold
#: several independent windows, so that one bad minute cannot be the baseline on its
#: own; short enough that an oscillator's slow thermal wander is not averaged into a
#: level it has already left. Profile key ``detector.baseline_s``.
BASELINE_S = 900.0

#: How many settled windows make a baseline. The statistic of one window is that
#: window; two already span four minutes of the daemon's own behaviour, and the median
#: of more is used as soon as there are more. Profile key ``detector.baseline_min_blocks``.
BASELINE_MIN_BLOCKS = 2

#: How many times its baseline a statistic must reach to be a change, rather than the
#: variation a steady servo shows from one window to the next: the 95th percentile of
#: 120 samples of the same noise moves by tens of percent between windows, and three
#: times is well clear of that. Profile key ``detector.drift_factor``.
DRIFT_FACTOR = 3.0

#: The floor under every "grew", as a share of the budget the profile states. A quarter
#: of the budget is the smallest change that spends a real part of what the site allows.
#: Frequency takes the same floor as a rate: f ppb IS f ns per second, so a frequency
#: change of a quarter-budget per sample interval moves the clock by a quarter of its
#: budget before the servo's next correction (the interval the daemon keeps, see
#: ``_correction_interval``). Profile key ``detector.drift_floor_fraction``.
DRIFT_FLOOR_FRACTION = 0.25

#: How late the 95th-percentile sample interval must be, in multiples of the interval
#: the profile states, before the cadence is irregular. At one and a half intervals a
#: daemon has visibly missed its slot; below that is the jitter any loaded host shows.
#: Profile key ``detector.cadence_late_factor``.
CADENCE_LATE_FACTOR = 1.5

#: How much of a window's expected samples must be settled before a statistic of it is
#: graded. Below half, the window is mostly pull-in or silence, which the lock and
#: liveness rules own, and a percentile of what is left describes the gaps between them.
COVERAGE = 0.5

#: The fewest intervals for which a 95th percentile is something other than the largest
#: one. A single late sample is jitter; this rule is about a pattern.
MIN_INTERVALS = 20

#: What a firing rule holds on, as a share of the distance it fired on: fired at 3x,
#: cleared under 2x. A statistic sitting on its threshold must not open and close an
#: incident every tick.
HOLD_SHARE = 0.5

#: How close to a port transition or a clock jump a servo excursion may be and still
#: belong to it, in sample intervals. linuxptp resets its servo on the transition itself,
#: and the first unlocked sample is printed one interval later.
EXPLAINED_WITHIN_INTERVALS = 2.0

#: The daemon's own sentence for the master it chose, taken from the parser's
#: vocabulary so that there is one definition of it; the literal is a fallback for a
#: parser that renamed its table, not a second opinion.
_SELECTED = dict(getattr(ptp_log, "_NOTICES", ())).get("master_selected") or re.compile(
    r"selected best master clock\s+(?P<master>[\w.]+)")
_PORT_LINE = getattr(ptp_log, "_PORT_STATE", None) or re.compile(
    r"port\s+(?P<port>\d+)(?:\s+\((?P<iface>[^)]+)\))?:")


def _knob(c: Ctx, key: str, default: float) -> float:
    """A detector threshold from the profile, or the default here when it is absent.

    Read by name because ``DetectorProfile`` does not declare these keys: a profile that
    grows one takes effect with no change to this module.
    """
    value = getattr(c.det, key, None)
    return default if value is None else float(value)


def _floor(c: Ctx) -> Optional[float]:
    budget = c.pp.budget_ns
    if budget is None:
        return None
    return _knob(c, "drift_floor_fraction", DRIFT_FLOOR_FRACTION) * budget


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank quantile. Interpolating between two samples would report a number
    the daemon never printed."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))]


def _spread(values: Sequence[float]) -> Optional[float]:
    """5th to 95th percentile: the width of what the daemon measured, without the
    one-sample outliers that the step rules (``offset_stepped``, ``path_delay_step``)
    already grade, and that would make a standard deviation a count of steps."""
    lo, hi = _quantile(values, 0.05), _quantile(values, 0.95)
    return None if lo is None or hi is None else hi - lo


def _locked(sample: Sample) -> bool:
    return sample.servo is not None and sample.servo >= LOCKED_STATE


def _iface(w: ProcessWindow) -> Optional[str]:
    """The one interface this daemon runs on, when it runs on exactly one."""
    return w.interfaces[0] if len(w.interfaces) == 1 else None


def _leaders_unsteady(c: Ctx) -> List[Tuple[float, float]]:
    """When a clock this daemon follows was not steady, as sorted, merged spans.

    Only a daemon whose role is to follow a local clock has a leader: ``phc2sys``
    disciplines its clock from a PHC the station's other daemons steer, and they do not
    follow it back. Each leader is judged by its own profile, the way it judges itself:
    unsteady before its first line and for ``settle_s`` after it, for ``settle_s`` after a
    restart or a sample that reports s0/s1 (from one interval before it, since the reset
    that sample reports came first), and from ``grace_s`` into a silence to ``settle_s``
    after it ends, because a silent leader has left its PHC running free and its first
    corrections afterwards are a pull-in.
    """
    if c.pp.role != ROLE_SYSTEM_CLOCK:
        return []
    spans: List[Tuple[float, float]] = []
    for w in c.stream.windows.values():
        pp = w.profile
        if w is c.window or pp.role == ROLE_SYSTEM_CLOCK or w.first_seen_mono_s is None:
            continue
        settle, grace = pp.settle_s, pp.grace_s
        spans.append((-math.inf, w.first_seen_mono_s + settle))
        spans += [(t, t + settle) for t in (*w.restart_times, w.last_restart_mono_s)
                  if t is not None]
        if w.last_resume_mono_s is not None:
            spans.append((w.last_resume_mono_s - w.resume_gap_s + grace,
                          w.last_resume_mono_s + settle))
        prev = None
        for s in w.samples:
            if s.servo is not None and not _locked(s):
                spans.append((s.mono_s - pp.sample_interval_s, s.mono_s + settle))
            if prev is not None and s.mono_s - prev > grace:
                spans.append((prev + grace, s.mono_s + settle))
            prev = s.mono_s
        last = w.last_sample_mono_s
        if last is not None and c.log_now - last > grace:
            spans.append((last + grace, math.inf))
    merged: List[Tuple[float, float]] = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _inside(spans: Sequence[Tuple[float, float]], t: float) -> bool:
    i = bisect.bisect_right(spans, (t, math.inf)) - 1
    return i >= 0 and spans[i][0] <= t <= spans[i][1]


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Block:
    """One ``window_s`` slice of a daemon's samples, reduced to what the rules compare.

    The raw values are dropped when the slice closes: a baseline is one number per
    window for fifteen minutes, not fifteen minutes of samples.
    """

    start: float
    settled: int
    p95_abs_offset_ns: Optional[float]
    freq_median_ppb: Optional[float]
    freq_spread_ppb: Optional[float]
    delay_median_ns: Optional[float]
    delay_spread_ns: Optional[float]
    p95_interval_s: Optional[float]


@dataclass
class _Hold:
    """A rule that fired, and the baseline it fired against, frozen at that moment."""

    since: float
    base: Dict[str, float]
    severity: Severity = Severity.WARNING


@dataclass
class _Episode:
    """One excursion of a locked servo out of lock, and back if it came back."""

    left: float
    back: Optional[float]
    states: Dict[int, int]
    worst_abs_offset_ns: float
    first_line: str
    last_line: str = ""


@dataclass(frozen=True)
class _Change:
    """The best master this process selected, becoming a different clock."""

    at: float
    was: str
    now: str
    held_s: float            # how long ``was`` had been the choice
    lines: Tuple[str, str]   # the selection of ``was``, and of ``now``


class _Run:
    """What one PROCESS has said about its port and its master, which outlives an epoch.

    Kept across a resume, because a gap in the samples is still the same process: its
    choice of master before the gap is what a choice after it is compared with, and a
    port it faulted before the gap is still that port. Dropped on a restart, because a
    new process's first choice is a first choice.
    """

    def __init__(self) -> None:
        self.master: Optional[Tuple[str, float, str]] = None   # id, chosen at, line
        self.changes: Deque[_Change] = deque()
        self.change_count = 0
        #: Keyed as ``window`` keys ports: a number is unique only inside one daemon
        #: process, and a boundary clock beside a slave runs two port 1s.
        self.faulty: Dict[Tuple[str, int, str], PortChange] = {}


#: Settled sample, as the rules read it: when, |offset|, frequency, path delay.
_Row = Tuple[float, float, Optional[float], Optional[float]]


class _Memory:
    """What one daemon's epoch has shown so far, beyond the reach of its window."""

    def __init__(self, epoch: Optional[float], process: Optional[float]) -> None:
        self.epoch = epoch
        self.process = process               # last_restart_mono_s: which PROCESS
        self.seen_to: Optional[float] = None
        #: The newest summary line taken, for a daemon whose only output is summaries.
        self.summaries_to: Optional[float] = None
        self.notices_to: Optional[float] = None
        self.ports_to: Optional[float] = None
        self.last_mono: Optional[float] = None
        self.unsettled_at: Optional[float] = None
        self.first_lock: Optional[float] = None
        self.prev_locked = False
        self.block: Optional[int] = None
        self.rows: List[_Row] = []
        self.intervals: List[float] = []
        self.count = 0
        self.blocks: Deque[_Block] = deque()
        self.recent: Deque[_Row] = deque()
        self.gaps: Deque[Tuple[float, float]] = deque()
        self.holds: Dict[str, _Hold] = {}
        self.rebase: Dict[str, float] = {}
        self.episodes: Deque[_Episode] = deque()
        self.episode: Optional[_Episode] = None
        self.run = _Run()

    # -- feeding -----------------------------------------------------------
    def ingest(self, c: Ctx) -> None:
        w = c.window
        width = c.det.window_s
        if w.samples and (self.seen_to is None or w.samples[-1].mono_s > self.seen_to):
            unsteady = _leaders_unsteady(c)
            for s in w.samples:
                if self.seen_to is not None and s.mono_s <= self.seen_to:
                    continue
                self.seen_to = s.mono_s
                if self.epoch is None or s.mono_s >= self.epoch:
                    self._take(c, s, unsteady)
        # A daemon that only summarises (ptp4l at a high Sync rate) still prints on a cadence:
        # one line per summary_interval while it has updates. Those intervals are the only
        # timing such a daemon gives, and a Sync stream with a quarter of its sequenceIds
        # corrupted showed only there — 25 % fewer summaries, no breach, no timeout (case07,
        # undetected on 10-05, 10-13 and 10-23). So they feed the cadence the same way.
        if not w.samples and w.summaries and (
                self.summaries_to is None or w.summaries[-1].mono_s > self.summaries_to):
            for s in w.summaries:
                if self.summaries_to is not None and s.mono_s <= self.summaries_to:
                    continue
                self.summaries_to = s.mono_s
                if self.epoch is None or s.mono_s >= self.epoch:
                    self._interval(c, s.mono_s)
        if w.notices and (self.notices_to is None
                          or w.notices[-1].mono_s > self.notices_to):
            for n in w.notices:
                if self.notices_to is not None and n.mono_s <= self.notices_to:
                    continue
                self.notices_to = n.mono_s
                self._notice(n)
        if w.port_changes and (self.ports_to is None
                               or w.port_changes[-1].mono_s > self.ports_to):
            for p in w.port_changes:
                if self.ports_to is not None and p.mono_s <= self.ports_to:
                    continue
                self.ports_to = p.mono_s
                if p.to_state == "FAULTY" and self._this_process(p.mono_s):
                    self.run.faulty[p.key] = p
        while self.run.changes and self.run.changes[0].at < c.log_now - width:
            self.run.changes.popleft()
        newest = max((t for t in (self.seen_to, self.summaries_to) if t is not None),
                     default=None)
        if newest is None:
            return
        horizon = _knob(c, "baseline_s", BASELINE_S) + 2 * width
        for queue in (self.recent, self.gaps):
            while queue and queue[0][0] < newest - width:
                queue.popleft()
        while self.blocks and self.blocks[0].start < newest - horizon:
            self.blocks.popleft()
        while self.episodes and (self.episodes[0].back or newest) < newest - width:
            self.episodes.popleft()

    def _interval(self, c: Ctx, mono_s: float) -> None:
        """One more line on the daemon's cadence: the interval since the previous one."""
        gap = None if self.last_mono is None else mono_s - self.last_mono
        self.last_mono = mono_s
        index = math.floor(mono_s / c.det.window_s)
        if self.block != index:
            self._close(c)
            self.block, self.rows, self.intervals, self.count = index, [], [], 0
        self.count += 1
        if gap is not None:
            self.gaps.append((mono_s, gap))
            self.intervals.append(gap)

    def _take(self, c: Ctx, s: Sample, unsteady: Sequence[Tuple[float, float]]) -> None:
        width, settle = c.det.window_s, c.pp.settle_s
        gap = None if self.last_mono is None else s.mono_s - self.last_mono
        self.last_mono = s.mono_s
        index = math.floor(s.mono_s / width)
        if self.block != index:
            self._close(c)
            self.block, self.rows, self.intervals, self.count = index, [], [], 0
        self.count += 1
        if gap is not None:
            self.gaps.append((s.mono_s, gap))
            self.intervals.append(gap)
        locked = _locked(s)
        self._episode(c, s, locked)
        if not locked:
            self.unsettled_at = s.mono_s
        elif self.first_lock is None:
            self.first_lock = s.mono_s
        self.prev_locked = locked
        if (locked and s.offset_ns is not None
                and (self.epoch is None or s.mono_s >= self.epoch + settle)
                and (self.unsettled_at is None or s.mono_s >= self.unsettled_at + settle)
                and not _inside(unsteady, s.mono_s)):
            row = (s.mono_s, abs(s.offset_ns), s.freq_ppb, s.delay_ns)
            self.rows.append(row)
            self.recent.append(row)

    def _close(self, c: Ctx) -> None:
        """Reduce the slice that just ended, if enough of it was measured to mean it."""
        if self.block is None:
            return
        expected = c.det.window_s / c.pp.sample_interval_s
        if self.count < COVERAGE * expected:
            return
        enough = max(c.det.min_samples, COVERAGE * expected)
        freqs = [r[2] for r in self.rows if r[2] is not None]
        delays = [r[3] for r in self.rows if r[3] is not None]
        freqs_ok, delays_ok = len(freqs) >= enough, len(delays) >= enough
        self.blocks.append(_Block(
            start=self.block * c.det.window_s,
            settled=len(self.rows),
            p95_abs_offset_ns=(_quantile([r[1] for r in self.rows], 0.95)
                               if len(self.rows) >= enough else None),
            freq_median_ppb=median(freqs) if freqs_ok else None,
            freq_spread_ppb=_spread(freqs) if freqs_ok else None,
            delay_median_ns=median(delays) if delays_ok else None,
            delay_spread_ns=_spread(delays) if delays_ok else None,
            p95_interval_s=(_quantile(self.intervals, 0.95)
                            if len(self.intervals) >= MIN_INTERVALS else None)))

    def _episode(self, c: Ctx, s: Sample, locked: bool) -> None:
        """Track the servo leaving lock and coming back, once it has locked at all."""
        offset = abs(s.offset_ns or 0.0)
        if locked:
            if self.episode is not None:
                self.episode.back = s.mono_s
                self.episodes.append(self.episode)
                self.episode = None
            return
        if self.episode is not None:
            self.episode.states[s.servo] = self.episode.states.get(s.servo, 0) + 1
            self.episode.worst_abs_offset_ns = max(self.episode.worst_abs_offset_ns, offset)
            self.episode.last_line = s.line
        elif (self.prev_locked and self.first_lock is not None
              and s.mono_s >= self.first_lock + c.pp.settle_s):
            self.episode = _Episode(s.mono_s, None, {s.servo: 1}, offset, s.line, s.line)

    def _this_process(self, mono: float) -> bool:
        """Whether a line was written by the process running now. The high-water marks
        carry across a restart, so the batch that holds the restart can still hold the
        old process's last words, and those belong to the run that ended."""
        return self.process is None or mono >= self.process

    def _notice(self, n: Notice) -> None:
        """Follow the master this process selects. linuxptp prints the selection at every
        state decision, so the same identity again is the algorithm re-deciding what it
        had decided, and only a different one is a change."""
        if n.name != "master_selected" or not self._this_process(n.mono_s):
            return
        m = _SELECTED.search(n.line)
        if not (m and m.groupdict().get("master")):
            return
        ident, run = m.group("master"), self.run
        if run.master is not None and run.master[0] != ident:
            run.changes.append(_Change(n.mono_s, run.master[0], ident,
                                       n.mono_s - run.master[1], (run.master[2], n.line)))
            run.change_count += 1
        if run.master is None or run.master[0] != ident:
            run.master = (ident, n.mono_s, n.line)

    # -- reading -----------------------------------------------------------
    def window_rows(self, c: Ctx) -> List[_Row]:
        lo = c.log_now - c.det.window_s
        return [r for r in self.recent if r[0] >= lo]

    def baseline(self, c: Ctx, attr: str, rule_id: str = "") -> List[float]:
        """The statistic ``attr`` of every usable block wholly before this window."""
        width = c.det.window_s
        hi = c.log_now - width
        lo = hi - _knob(c, "baseline_s", BASELINE_S)
        floor = self.rebase.get(rule_id, -math.inf)
        values = []
        for b in self.blocks:
            value = getattr(b, attr)
            if value is not None and b.start >= max(lo, floor) and b.start + width <= hi:
                values.append(value)
        return values

    def covered(self, c: Ctx, n: int) -> bool:
        expected = c.det.window_s / c.pp.sample_interval_s
        return n >= max(c.det.min_samples, COVERAGE * expected)


_MEMORY: "weakref.WeakKeyDictionary[ProcessWindow, _Memory]" = weakref.WeakKeyDictionary()


def _memory(c: Ctx) -> _Memory:
    """This daemon's memory, fed up to now, and started over if the epoch moved.

    A resume keeps what the process said (``_Run``); a restart keeps nothing.
    """
    w = c.window
    mem = _MEMORY.get(w)
    if mem is None or mem.epoch != w.epoch_mono_s:
        fresh = _Memory(w.epoch_mono_s, w.last_restart_mono_s)
        if mem is not None:
            fresh.notices_to, fresh.ports_to = mem.notices_to, mem.ports_to
            if mem.process == w.last_restart_mono_s:
                fresh.run = mem.run
        mem = _MEMORY[w] = fresh
    mem.ingest(c)
    return mem


def _peek(c: Ctx) -> Optional[_Memory]:
    """The memory as the last evaluation left it, for readers that must not feed it."""
    mem = _MEMORY.get(c.window)
    return mem if mem is not None and mem.epoch == c.window.epoch_mono_s else None


def _decide(c: Ctx, mem: _Memory, rule_id: str, base: Optional[Dict[str, float]],
            fires: Callable[[Dict[str, float]], bool],
            holds: Callable[[Dict[str, float]], bool],
            onset: Callable[[Dict[str, float]], float]) -> Optional[_Hold]:
    """Fire on the full threshold, hold on the relaxed one, adopt after the horizon."""
    hold = mem.holds.get(rule_id)
    if hold is None:
        if base is None or not fires(base):
            return None
        hold = mem.holds[rule_id] = _Hold(onset(base), dict(base))
        return hold
    if not holds(hold.base):
        del mem.holds[rule_id]
        return None
    if c.log_now - hold.since > _knob(c, "baseline_s", BASELINE_S):
        # Held for the whole horizon: this is how the daemon is now, and the blocks
        # measured since the onset are its baseline from here on.
        del mem.holds[rule_id]
        mem.rebase[rule_id] = hold.since
        return None
    return hold


def _base(c: Ctx, mem: _Memory, attr: str, rule_id: str) -> Optional[Tuple[float, int]]:
    """Median of the baseline statistic and how many windows it came from, or None."""
    values = mem.baseline(c, attr, rule_id)
    if len(values) < _need(c):
        return None
    return median(values), len(values)


def _need(c: Ctx) -> int:
    return max(1, int(_knob(c, "baseline_min_blocks", BASELINE_MIN_BLOCKS)))


def _level(c: Ctx, mem: _Memory, level_attr: str, spread_attr: str,
           rule_id: str) -> Optional[Dict[str, float]]:
    """Where a quantity sat in the baseline, how far it wandered there, and its spread.

    A level is held against its WANDER as well as the floor, because a level that is
    healthy is not a constant: an oscillator follows its temperature, and the system
    clock's correction on the 2026-09-11 station sat anywhere between -1005 and -934 ppb
    in its healthy windows. A window has moved only when it is further from the level
    than the baseline itself ever went, by at least the floor.
    """
    levels = mem.baseline(c, level_attr, rule_id)
    if len(levels) < _need(c):
        return None
    level = median(levels)
    spreads = mem.baseline(c, spread_attr, rule_id)
    return {"level": level, "wander": max(abs(v - level) for v in levels),
            "spread": median(spreads) if spreads else 0.0, "windows": len(levels)}


def _moved(level: float, spread: float, floor: float, factor: float,
           share: float) -> Callable[[Dict[str, float]], bool]:
    """The test both level rules apply: at full strength to fire (``share`` 1), and at
    ``HOLD_SHARE`` of the distance to hold. Either half is enough: a level that moved,
    or a spread that grew by the factor AND the floor."""
    def test(b: Dict[str, float]) -> bool:
        shifted = abs(level - b["level"]) >= share * floor + b["wander"]
        noisier = (spread >= (1 + (factor - 1) * share) * b["spread"]
                   and spread - b["spread"] >= share * floor)
        return shifted or noisier
    return test


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

@rule("offset_spread_grew",
      "95th-percentile settled |offset| in this window against the same daemon's own "
      "recent windows, in ns",
      Severity.WARNING,
      "did the reference get noisier, or this daemon's measurements of it?")
def _offset_spread_grew(c: Ctx) -> Optional[RawFinding]:
    """A clock that got noisier, whether or not it has left its budget yet.

    The case it exists for is the one inside the budget, which nothing else sees; past
    the budget it keeps firing beside ``offset_out_of_budget`` rather than standing down
    for it (the module docstring says why), and stays a WARNING, because the distance
    from the budget is that rule's to grade. The 95th percentile and not the mean: a
    servo holds its mean near zero whatever the noise does, and what degrades first is
    the tail. Settled samples only: a relock is the lock rules' moment.
    """
    mem = _memory(c)
    floor = _floor(c)
    if floor is None:
        return None          # SIGNAL_NOT_IN_PROFILE on budget_ns already says so
    rows = mem.window_rows(c)
    if not mem.covered(c, len(rows)):
        return None
    now = _quantile([r[1] for r in rows], 0.95) or 0.0
    factor = _knob(c, "drift_factor", DRIFT_FACTOR)
    base = _base(c, mem, "p95_abs_offset_ns", "offset_spread_grew")
    hold = _decide(
        c, mem, "offset_spread_grew",
        None if base is None else {"p95": base[0], "windows": base[1]},
        lambda b: now >= factor * b["p95"] and now - b["p95"] >= floor,
        lambda b: (now >= (1 + (factor - 1) * HOLD_SHARE) * b["p95"]
                   and now - b["p95"] >= HOLD_SHARE * floor),
        lambda b: next((r[0] for r in rows
                        if r[1] >= max(factor * b["p95"], b["p95"] + floor)), rows[0][0]))
    if hold is None:
        return None
    was = hold.base["p95"]
    worst = max(rows, key=lambda r: r[1])
    fields = {"p95_ns": round(now, 1), "baseline_p95_ns": round(was, 1),
              "factor": round(now / was, 1) if was > 0 else None,
              "budget_ns": c.pp.budget_ns, "settled": len(rows),
              "baseline_windows": int(hold.base["windows"])}
    if _iface(c.window):
        fields["iface"] = _iface(c.window)
    return RawFinding(
        "offset_spread_grew", Severity.WARNING, c.name, hold.since,
        f"95th-percentile |offset| {now:.0f} ns over {len(rows)} settled samples, "
        f"against {was:.0f} ns in its previous {int(hold.base['windows'])} windows; "
        f"budget {c.pp.budget_ns:.0f} ns",
        fields, _lines(c, [worst[0]]))


@rule("frequency_changed",
      "the median and 5th-95th percentile spread of this daemon's frequency correction, "
      "against its own recent windows, in ppb",
      Severity.WARNING,
      "did this oscillator's frequency move, or the frequency of what it follows?")
def _frequency_changed(c: Ctx) -> Optional[RawFinding]:
    """A servo steering somewhere other than where it was, or less steadily.

    ``frequency_railed`` holds the correction against what the hardware can apply; this
    holds it against where the same daemon kept it. A correction that moved by 50 ppb is
    the servo's own account of a frequency that changed — its oscillator's, or its
    reference's — and the offsets can stay inside their budget while it happens, because
    absorbing it is exactly what a servo is for. The floor is a rate: f ppb is f ns per
    second, so the budget's floor per sample interval.
    """
    return _level_finding(c, "frequency_changed", _FREQ, "frequency correction", "ppb")


@rule("path_delay_changed",
      "the median and 5th-95th percentile spread of the delay this daemon measured, "
      "against its own recent windows, in ns",
      Severity.WARNING,
      "what changed on the path, or in how its timestamps are taken?")
def _path_delay_changed(c: Ctx) -> Optional[RawFinding]:
    """A path that got longer, shorter or less steady, by far less than a step.

    ``path_delay_step`` grades one jump between adjacent samples against a threshold
    in microseconds; this grades the window's level and width against the same daemon's
    past. The delay is where an asymmetry hides: the servo takes half the round trip as
    each direction, so a change in one direction only moves the offset by half of it and
    the offsets alone understate it. For ``phc2sys`` the delay it prints is its own
    reading of the PHC, and the same test asks the same question of that reading.
    """
    return _level_finding(c, "path_delay_changed", _DELAY, "delay", "ns")


@rule("cadence_irregular",
      "the 95th-percentile interval between this daemon's samples, against the interval "
      "the profile states and its own recent windows",
      Severity.MAJOR,
      "are the samples late at the source, or is this daemon late to run?")
def _cadence_irregular(c: Ctx) -> Optional[RawFinding]:
    """A daemon that still samples, but not on time.

    ``samples_stopped`` needs a silence longer than the grace to be under way at a tick.
    A daemon that is two seconds late on one sample in ten never is, at any tick, and a
    late sample is a servo that ran on old information: its output is still in budget,
    and the reason it may not stay there is in the gaps between its lines.

    Held against two references at once: the interval the profile states, because a
    daemon sampling every one and a half intervals has missed its slot whatever it did
    before; and its own past, because a station that is simply configured slower than
    its profile says would otherwise report it on every window. MAJOR once the 95th
    percentile reaches the grace, when one interval in twenty is a silence longer than
    the profile permits — and kept MAJOR for as long as the finding holds, so that a
    percentile crossing the grace back and forth is one record, not one per crossing.
    """
    mem = _memory(c)
    lo = c.log_now - c.det.window_s
    gaps = [(t, g) for t, g in mem.gaps if t >= lo]
    if len(gaps) < MIN_INTERVALS:
        return None
    interval = c.pp.sample_interval_s
    late = _knob(c, "cadence_late_factor", CADENCE_LATE_FACTOR)
    relaxed = 1 + (late - 1) * HOLD_SHARE
    now = _quantile([g for _, g in gaps], 0.95) or 0.0
    rid = "cadence_irregular"
    base = _base(c, mem, "p95_interval_s", rid)
    hold = _decide(c, mem, rid,
                   None if base is None else {"p95": base[0], "windows": base[1]},
                   lambda b: now >= late * max(interval, b["p95"]),
                   lambda b: now >= relaxed * max(interval, b["p95"]),
                   lambda b: _late_run_start(gaps, late * interval, interval))
    if hold is None:
        return None
    if now >= c.pp.grace_s:
        hold.severity = Severity.MAJOR
    longest = max(gaps, key=lambda tg: tg[1])
    tardy = sum(1 for _, g in gaps if g >= late * interval)
    fields = {"p95_interval_s": round(now, 3),
              "baseline_p95_interval_s": round(hold.base["p95"], 3),
              "max_interval_s": round(longest[1], 3), "late_intervals": tardy,
              "intervals": len(gaps), "sample_interval_s": interval,
              "grace_s": round(c.pp.grace_s, 3),
              "baseline_windows": int(hold.base["windows"])}
    return RawFinding(
        rid, hold.severity, c.name, hold.since,
        f"95th-percentile interval {now:.2f} s over {len(gaps)} intervals ({tardy} of them "
        f"{late * interval:.1f} s or longer, the longest {longest[1]:.1f} s), against "
        f"{hold.base['p95']:.2f} s in its previous {int(hold.base['windows'])} windows; "
        f"the profile states {interval:g} s",
        fields, _pair(c, longest[0]))


def _late_run_start(gaps: Sequence[Tuple[float, float]], late_s: float,
                    interval: float) -> float:
    """Where the run of late intervals that put the percentile over began.

    Walked back from the newest late interval, stopping at a pause longer than twenty
    intervals: a 95th percentile is one in twenty, so a late interval further apart
    than that from the next is the odd one a healthy daemon has, not the start of this.
    A summarising ptp4l has a 1.8 s summary on a healthy day, and case07 on 2026-10-23
    was dated 58 s before its injection by one of them.
    """
    starts = [t - g for t, g in gaps if g >= late_s]
    if not starts:
        return gaps[0][0]
    first = starts[-1]
    for earlier in reversed(starts[:-1]):
        if first - earlier > 20 * interval:
            break
        first = earlier
    return first


def _pair(c: Ctx, t: float) -> Tuple[str, ...]:
    """The sample at ``t`` and the one before it: the two ends of an interval."""
    samples = list(c.window.samples) or list(c.window.summaries)
    for i, s in enumerate(samples):
        if s.mono_s == t:
            return tuple(x.line for x in samples[max(0, i - 1):i + 1])
    return ()


#: (row column, block level, block spread, floor is a rate) for the two level rules.
_FREQ = (2, "freq_median_ppb", "freq_spread_ppb", True)
_DELAY = (3, "delay_median_ns", "delay_spread_ns", False)


def _correction_interval(c: Ctx, mem: _Memory) -> float:
    """How often this daemon corrects its clock, as its own window shows it.

    A frequency floor is a rate per correction, and a servo corrects once per sample it
    takes — which is what the log shows, and not always what the profile says: a daemon
    printing every Sync at 16 a second absorbs a change sixteen times as large between
    two corrections as one printing once a second, and graded on the profile's one
    second it reports a PHC's ordinary thermal wander as a change. The median, so one
    late sample does not move the floor; the profile's interval until there are enough
    intervals to take a median of.
    """
    lo = c.log_now - c.det.window_s
    gaps = [g for t, g in mem.gaps if t >= lo and g > 0]
    return median(gaps) if len(gaps) >= MIN_INTERVALS else c.pp.sample_interval_s


def _level_finding(c: Ctx, rid: str, what: Tuple[int, str, str, bool], noun: str,
                   unit: str) -> Optional[RawFinding]:
    """Grade one column of the settled samples as a level and a spread (see ``_level``)."""
    column, level_attr, spread_attr, rate = what
    mem = _memory(c)
    floor = _floor(c)
    if floor is None:
        return None          # SIGNAL_NOT_IN_PROFILE on budget_ns already says so
    if rate:
        floor /= _correction_interval(c, mem)
    rows = [r for r in mem.window_rows(c) if r[column] is not None]
    if not mem.covered(c, len(rows)):
        return None
    values = [r[column] for r in rows]
    now, spread = median(values) or 0.0, _spread(values) or 0.0
    factor = _knob(c, "drift_factor", DRIFT_FACTOR)
    hold = _decide(c, mem, rid, _level(c, mem, level_attr, spread_attr, rid),
                   _moved(now, spread, floor, factor, 1.0),
                   _moved(now, spread, floor, factor, HOLD_SHARE),
                   lambda b: next((r[0] for r in rows
                                   if abs(r[column] - b["level"]) >= floor + b["wander"]),
                                  rows[0][0]))
    if hold is None:
        return None
    b = hold.base
    furthest = max(rows, key=lambda r: abs(r[column] - b["level"]))
    fields = {f"median_{unit}": round(now, 1), f"baseline_median_{unit}": round(b["level"], 1),
              f"shift_{unit}": round(now - b["level"], 1),
              f"baseline_wander_{unit}": round(b["wander"], 1),
              f"spread_{unit}": round(spread, 1),
              f"baseline_spread_{unit}": round(b["spread"], 1),
              f"floor_{unit}": round(floor, 1), "settled": len(rows),
              "baseline_windows": int(b["windows"])}
    if _iface(c.window):
        fields["iface"] = _iface(c.window)
    return RawFinding(
        rid, Severity.WARNING, c.name, hold.since,
        f"{noun} median {now:+.0f} {unit}, spread {spread:.0f} {unit} over {len(rows)} "
        f"settled samples, against {b['level']:+.0f} {unit} (spread {b['spread']:.0f}, "
        f"wander {b['wander']:.0f}) in its previous {int(b['windows'])} windows",
        fields, _lines(c, [furthest[0]]))


def _lines(c: Ctx, times: Sequence[float]) -> Tuple[str, ...]:
    """The daemon's own lines at the given moments, for the evidence ledger."""
    wanted = set(times)
    return tuple(dict.fromkeys(s.line for s in c.window.samples if s.mono_s in wanted))


# ---------------------------------------------------------------------------
# Events: things a daemon said once, that no rule above it grades
#
# The rules above compare numbers with their own past. These read single lines, and
# each exists because its line was either ungraded or only ever quoted as evidence for
# another rule's finding: a transmit-timestamp timeout was evidence for
# ``samples_stopped`` and nothing when the samples kept coming; a port that went FAULTY
# and was back inside three announce periods was nobody's; a changed grandmaster was
# proof that A master was followed, and nothing asked whether it was the same one.
#
# An event is news for the newest third of the window (``step_news_since``), the
# recency ``offset_stepped`` reports a movement for and for its reason: an event
# reported for as long as its line stays in the window is a state, and a state holds an
# incident open through whatever happens next. Severity is decided once per hold and
# only raised, so a finding that is MAJOR while a port is FAULTY does not become a second
# record by turning WARNING the moment the port comes back.
# ---------------------------------------------------------------------------

def _sticky(mem: _Memory, rule_id: str, firing: bool, since: float,
            severity: Severity) -> Optional[_Hold]:
    """Hold an event rule for as long as it keeps firing: raised, never lowered, and
    forgotten on the first tick it does not fire."""
    if not firing:
        mem.holds.pop(rule_id, None)
        return None
    hold = mem.holds.get(rule_id)
    if hold is None:
        hold = mem.holds[rule_id] = _Hold(since, {}, severity)
    elif severity.rank > hold.severity.rank:
        hold.severity = severity
    return hold


def _with_iface(c: Ctx, fields: Dict[str, object], line: str = "") -> Dict[str, object]:
    """``iface`` from the line's own ``port N (iface):`` prefix, else the daemon's one."""
    m = _PORT_LINE.search(line) if line else None
    iface = (m.groupdict().get("iface") if m else None) or _iface(c.window)
    if iface and not str(iface).startswith("/"):
        fields["iface"] = iface
    return fields


def _disturbed(c: Ctx, lo: float, hi: float) -> bool:
    """Whether anything on the station between ``lo`` and ``hi`` resets a servo by design.

    A port transition (linuxptp resets the servo on it), a clock jump the daemon
    reported, or any daemon starting or resuming — for its whole settling time, because a
    restart pulls the chain behind it in as well: ``phc2sys`` follows the PHC that
    ``ptp4l`` is stepping. Asked of every daemon on the station and not only this one,
    since the question the servo rule leaves open is about a reset nothing explains. For a
    follower, its leader pulling in or falling silent explains it too (``_leaders_unsteady``):
    the PHC it follows moved, which is the leader's finding and not a second one.
    """
    if any(a <= hi and lo <= b for a, b in _leaders_unsteady(c)):
        return True
    for w in c.stream.windows.values():
        if any(lo <= p.mono_s <= hi for p in w.port_changes):
            return True
        if any(n.name == "clock_step" and lo <= n.mono_s <= hi for n in w.notices):
            return True
        starts = [*w.restart_times, *(t for t in (w.first_seen_mono_s,
                                                   w.last_resume_mono_s) if t is not None)]
        if any(t <= hi and lo <= t + w.profile.settle_s for t in starts):
            return True
    return False


@rule("master_changed",
      "the grandmaster identity this daemon's best master clock algorithm selected, "
      "changing to a different clock within one process",
      Severity.WARNING,
      "what made the best master clock algorithm prefer another grandmaster?")
def _master_changed(c: Ctx) -> Optional[RawFinding]:
    """A daemon following a different grandmaster than it did, lock or no lock.

    The identity linuxptp prints in ``selected best master clock`` is the grandmaster's,
    from the announce it chose, so the same line repeated is the algorithm re-deciding
    and a different identity is the choice changing. That can happen with no lock lost
    and every offset in budget: the port re-enters UNCALIBRATED, the servo pulls in onto
    the new master in seconds, and every rule about time sees a station that is fine.
    WARNING, because nothing the profile bounds has moved; what it follows has.
    """
    mem = _memory(c)
    run, since = mem.run, step_news_since(c)
    news = [ch for ch in run.changes if ch.at >= since]
    hold = _sticky(mem, "master_changed", bool(news), news[0].at if news else 0.0,
                   Severity.WARNING)
    if hold is None:
        return None
    newest = news[-1]
    interval = c.pp.sample_interval_s
    ports = sum(1 for p in c.window.port_changes if p.mono_s >= newest.at - interval)
    unlocked = sum(1 for s in c.window.samples
                   if s.mono_s >= newest.at and s.servo is not None and not _locked(s))
    fields = {"changes_in_window": len(run.changes),
              "changes_this_run": run.change_count,
              "changed_s_ago": round(c.log_now - newest.at, 1),
              "previous_held_s": round(newest.held_s, 1),
              "port_changes_since": ports, "unlocked_samples_since": unlocked}
    return RawFinding(
        "master_changed", Severity.WARNING, c.name, hold.since,
        f"best master changed from {newest.was} to {newest.now} "
        f"{c.log_now - newest.at:.0f} s ago, after {newest.held_s:.0f} s on the previous "
        f"one; {ports} port state change(s) and {unlocked} unlocked sample(s) since"
        + (f"; {len(run.changes)} changes in the window" if len(run.changes) > 1 else ""),
        _with_iface(c, fields), newest.lines)


@rule("servo_downgraded",
      "a locked servo dropping to s0 or s1 and relocking, with no port state change, "
      "clock jump or restart on the station beside it",
      Severity.MAJOR,
      "what reset this servo while its port and its reference stayed put?")
def _servo_downgraded(c: Ctx) -> Optional[RawFinding]:
    """A servo that reset itself and came straight back.

    A locked linuxptp servo resets on a port transition, on a clock jump, on a restart —
    each of which has a rule and a line of its own — and on the things that print no line
    this detector grades: an offset past ``step_threshold``, or a frequency its sanity
    check refused. One s0 sample and it is locked again, which is shorter than the two
    intervals ``lock_lost`` needs and never lands on a tick. Counted only when it has
    closed and nothing that resets a servo by design was within
    ``EXPLAINED_WITHIN_INTERVALS`` of either end (see ``_disturbed``), and only once the
    servo had been locked for its settling time, since a pull-in wobbles by design.

    MAJOR when an offset during it left the budget, WARNING when none did.
    """
    mem = _memory(c)
    near = EXPLAINED_WITHIN_INTERVALS * c.pp.sample_interval_s
    closed = [e for e in mem.episodes
              if e.back is not None and e.back + near <= c.log_now]
    alone = [e for e in closed if not _disturbed(c, e.left - near, e.back + near)]
    news = [e for e in alone if e.back >= step_news_since(c)]
    budget = c.pp.budget_ns
    worst = max((e.worst_abs_offset_ns for e in alone), default=0.0)
    hold = _sticky(mem, "servo_downgraded", bool(news), news[0].left if news else 0.0,
                   Severity.MAJOR if budget is not None and worst > budget
                   else Severity.WARNING)
    if hold is None:
        return None
    states: Dict[int, int] = {}
    for e in alone:
        for state, n in e.states.items():
            states[state] = states.get(state, 0) + n
    longest = max(e.back - e.left for e in alone)
    newest = news[-1]
    fields = {"downgrades_in_window": len(alone),
              "beside_a_transition": len(closed) - len(alone),
              "s0_samples": states.get(0, 0), "s1_samples": states.get(1, 0),
              "longest_s": round(longest, 2),
              "worst_abs_offset_ns": round(worst, 1), "budget_ns": budget,
              "newest_s_ago": round(c.log_now - newest.back, 1)}
    told = ", ".join(f"s{state} x{n}" for state, n in sorted(states.items()))
    return RawFinding(
        "servo_downgraded", hold.severity, c.name, hold.since,
        f"left lock {len(alone)} time(s) and relocked ({told}, longest {longest:.1f} s, "
        f"worst |offset| {worst:.0f} ns"
        + (f", budget {budget:.0f} ns" if budget is not None else "")
        + ") with no port state change, clock jump or restart beside it",
        _with_iface(c, fields), _pair(c, newest.left))


@rule("tx_timestamp_timeout",
      "the daemon reporting that the NIC's transmit timestamp for a message it sent did "
      "not arrive in time",
      Severity.WARNING,
      "did the NIC fail to timestamp the message, or the host fail to collect it?")
def _tx_timestamp_timeout(c: Ctx) -> Optional[RawFinding]:
    """A message whose hardware transmit timestamp never came back.

    linuxptp waits ``tx_timestamp_timeout`` for the NIC's record of when each event
    message left and, past it, says so and faults the port. The port is usually back
    after ``fault_reset_interval``, so a station losing one timestamp a minute can show
    every sample in budget and no port FAULTY at any tick, and the line that says what is
    happening was graded only when the samples had already stopped. One is a WARNING:
    a healthy NIC does not miss them.
    """
    w = c.window
    mem = _memory(c)
    timeouts = [n for n in w.notices if n.name == "tx_timestamp_timeout"]
    news = [n for n in timeouts if n.mono_s >= step_news_since(c)]
    hold = _sticky(mem, "tx_timestamp_timeout", bool(news),
                   news[0].mono_s if news else 0.0, Severity.WARNING)
    if hold is None:
        return None
    faulted = [p for p in w.port_changes if p.to_state == "FAULTY"]
    fields = {"timeouts_in_window": len(timeouts),
              "newest_s_ago": round(c.log_now - timeouts[-1].mono_s, 1),
              "faulty_entries_in_window": len(faulted)}
    after = next((p for p in faulted if p.mono_s >= news[-1].mono_s), None)
    return RawFinding(
        "tx_timestamp_timeout", Severity.WARNING, c.name, hold.since,
        f"{len(timeouts)} transmit timestamp timeout(s) in the window, the newest "
        f"{c.log_now - timeouts[-1].mono_s:.0f} s ago; {len(faulted)} FAULTY port "
        f"entr{'y' if len(faulted) == 1 else 'ies'} in the window",
        _with_iface(c, fields, after.line if after else ""),
        tuple(dict.fromkeys(x for x in (news[-1].line, after.line if after else "") if x)))


@rule("clock_jumped",
      "the daemon reporting that the clock it steers jumped or ran off the rate it set, "
      "after its own start",
      Severity.WARNING,
      "what else is writing to this clock, or changed its rate that fast?")
def _clock_jumped(c: Ctx) -> Optional[RawFinding]:
    """linuxptp's sanity check, in the daemon's own words.

    The daemon knows every adjustment it made, and says so when its clock moved in a way
    none of them explains ("clock jumped forward or running faster than expected"),
    resetting its servo on it: the claim ``offset_stepped`` infers from numbers, made in
    words, and it arrives when the numbers do not show it — a jump the servo absorbed
    between two samples. Not counted inside the daemon's own settling time after its
    epoch, when it is the one setting the clock.
    """
    w = c.window
    mem = _memory(c)
    start = w.epoch_mono_s
    jumps = [n for n in w.notices if n.name == "clock_step"
             and (start is None or n.mono_s >= start + c.pp.settle_s)]
    news = [n for n in jumps if n.mono_s >= step_news_since(c)]
    hold = _sticky(mem, "clock_jumped", bool(news), news[0].mono_s if news else 0.0,
                   Severity.WARNING)
    if hold is None:
        return None
    unlocked = sum(1 for s in w.samples if s.mono_s >= jumps[0].mono_s
                   and s.servo is not None and not _locked(s))
    fields = {"jumps_in_window": len(jumps),
              "newest_s_ago": round(c.log_now - jumps[-1].mono_s, 1),
              "unlocked_samples_since": unlocked}
    return RawFinding(
        "clock_jumped", Severity.WARNING, c.name, hold.since,
        f"{len(jumps)} clock jump(s) reported in the window, the newest "
        f"{c.log_now - jumps[-1].mono_s:.0f} s ago; {unlocked} unlocked sample(s) since",
        _with_iface(c, fields), tuple(dict.fromkeys(n.line for n in (jumps[0], jumps[-1]))))


@rule("port_faulty",
      "a port entering FAULTY, how long it stayed, and whether it is there now",
      Severity.MAJOR,
      "what fault did the port detect, and is its cause still present?")
def _port_faulty(c: Ctx) -> Optional[RawFinding]:
    """A port the daemon took out of service itself.

    FAULTY is linuxptp's own verdict on a port — a send that failed, a timestamp that
    never came — and a port in it does no PTP at all. With a short
    ``fault_reset_interval`` it is back before the three announce periods
    ``reference_lost`` waits and before most ticks see an unlocked servo, and a boundary
    clock's MASTER port can fault with its slave side untouched, which no rule about this
    station's own time can see. MAJOR while a port the profile declares is FAULTY: it is
    delivering nothing, as far from a budget as a port can be. WARNING once it has left,
    for as long as the entry is news, unless the hold began MAJOR; and WARNING throughout
    for a port the profile does not declare, because a port listed in the daemon's
    configuration with no cable in it sits in FAULTY for as long as the link is down, and
    a station whose declared ports are fine would otherwise hold a MAJOR open forever.
    """
    w = c.window
    mem = _memory(c)
    now_faulty = sorted(key for key, state in w.network_port_state.items()
                        if state == "FAULTY")
    entries = [p for p in w.port_changes if p.to_state == "FAULTY"]
    news = [p for p in entries if p.mono_s >= step_news_since(c)]
    known = [mem.run.faulty[p] for p in now_faulty if p in mem.run.faulty]
    candidates = known + news
    declared = set(c.profile.interfaces)

    def carries_ptp(p: PortChange) -> bool:
        """A port the profile says carries PTP, or one nothing can place."""
        iface = p.iface
        if not iface:
            m = _PORT_LINE.search(p.line)
            iface = m.groupdict().get("iface") if m else None
        return not declared or not iface or iface in declared

    hold = _sticky(mem, "port_faulty", bool(candidates),
                   min((p.mono_s for p in candidates), default=c.log_now),
                   Severity.MAJOR if any(carries_ptp(p) for p in known)
                   else Severity.WARNING)
    if hold is None:
        return None
    entry = max(candidates, key=lambda p: p.mono_s)
    left = next((p for p in w.port_changes
                 if p.key == entry.key and p.mono_s > entry.mono_s), None)
    stayed = (left.mono_s if left else c.log_now) - entry.mono_s
    fields = {"faulty_entries_in_window": len(entries), "ports_faulty_now": len(now_faulty),
              "entered_s_ago": round(c.log_now - entry.mono_s, 1),
              "faulty_for_s": round(stayed, 1)}
    if entry.iface and not entry.iface.startswith("/"):
        fields["iface"] = entry.iface
    return RawFinding(
        "port_faulty", hold.severity, c.name, hold.since,
        f"port {entry.port} went {entry.from_state} to FAULTY on {entry.reason or '?'} "
        f"{c.log_now - entry.mono_s:.0f} s ago"
        + (f" and left it for {left.to_state} after {stayed:.1f} s" if left
           else " and is still FAULTY")
        + (f"; {len(entries)} FAULTY entries in the window" if len(entries) > 1 else ""),
        _with_iface(c, fields, entry.line),
        tuple(dict.fromkeys(x.line for x in (entry, left) if x is not None)))


# ---------------------------------------------------------------------------
# What each rule was looking at, for the trace (read-only: never feeds the memory)
# ---------------------------------------------------------------------------

def _m_offset_spread_grew(c: Ctx) -> str:
    mem, floor = _peek(c), _floor(c)
    if floor is None:
        return "no budget_ns in the profile: spread is not graded"
    if mem is None:
        return "nothing ingested for this epoch yet"
    rows = mem.window_rows(c)
    now = _quantile([r[1] for r in rows], 0.95)
    base = mem.baseline(c, "p95_abs_offset_ns", "offset_spread_grew")
    return (f"p95 |offset| {'n/a' if now is None else f'{now:.0f} ns'} over {len(rows)} "
            f"settled samples, baseline "
            f"{'n/a' if not base else f'{median(base):.0f} ns'} from {len(base)} window(s) "
            f"(fires at {_knob(c, 'drift_factor', DRIFT_FACTOR):.0f}x and +{floor:.0f} ns)"
            + (", holding" if "offset_spread_grew" in mem.holds else ""))


def _m_level(rule_id: str, what: Tuple[int, str, str, bool],
             unit: str) -> Callable[[Ctx], str]:
    """The trace line for a level rule: where the window sits, and where the past did."""
    column, level_attr, spread_attr, rate = what

    def measure(c: Ctx) -> str:
        mem, floor = _peek(c), _floor(c)
        if floor is None:
            return "no budget_ns in the profile: not graded"
        if mem is None:
            return "nothing ingested for this epoch yet"
        if rate:
            floor /= _correction_interval(c, mem)
        values = [r[column] for r in mem.window_rows(c) if r[column] is not None]
        now, spread = median(values), _spread(values)
        levels = mem.baseline(c, level_attr, rule_id)
        spreads = mem.baseline(c, spread_attr, rule_id)
        base = (f"{median(levels):+.0f} {unit}, wander "
                f"{max(abs(v - median(levels)) for v in levels):.0f}, spread "
                f"{median(spreads) if spreads else 0.0:.0f}") if levels else "n/a"
        return (f"median {'n/a' if now is None else f'{now:+.0f} {unit}'}, spread "
                f"{'n/a' if spread is None else f'{spread:.0f}'} over {len(values)} settled "
                f"samples; baseline {base} from {len(levels)} window(s) (fires beyond "
                f"wander +{floor:.0f} {unit}, or spread "
                f"{_knob(c, 'drift_factor', DRIFT_FACTOR):.0f}x and +{floor:.0f})"
                + (", holding" if rule_id in mem.holds else ""))
    return measure


def _m_cadence_irregular(c: Ctx) -> str:
    mem = _peek(c)
    if mem is None:
        return "nothing ingested for this epoch yet"
    lo = c.log_now - c.det.window_s
    gaps = [g for t, g in mem.gaps if t >= lo]
    now = _quantile(gaps, 0.95)
    base = mem.baseline(c, "p95_interval_s", "cadence_irregular")
    return (f"p95 interval {'n/a' if now is None else f'{now:.2f} s'} over {len(gaps)} "
            f"intervals, baseline {'n/a' if not base else f'{median(base):.2f} s'} from "
            f"{len(base)} window(s) (fires at "
            f"{_knob(c, 'cadence_late_factor', CADENCE_LATE_FACTOR):g}x the larger of "
            f"{c.pp.sample_interval_s:g} s and the baseline)"
            + (", holding" if "cadence_irregular" in mem.holds else ""))


def _holding(mem: _Memory, rule_id: str) -> str:
    return ", holding" if rule_id in mem.holds else ""


def _m_master_changed(c: Ctx) -> str:
    mem = _peek(c)
    if mem is None:
        return "nothing ingested for this epoch yet"
    run = mem.run
    if run.master is None:
        return "no best master selected by this process"
    return (f"best master {run.master[0]} for {c.log_now - run.master[1]:.0f} s; "
            f"{run.change_count} change(s) this process, {len(run.changes)} in the window"
            + _holding(mem, "master_changed"))


def _m_servo_downgraded(c: Ctx) -> str:
    mem = _peek(c)
    if mem is None:
        return "nothing ingested for this epoch yet"
    near = EXPLAINED_WITHIN_INTERVALS * c.pp.sample_interval_s
    closed = [e for e in mem.episodes
              if e.back is not None and e.back + near <= c.log_now]
    alone = [e for e in closed if not _disturbed(c, e.left - near, e.back + near)]
    return (f"{len(closed)} closed excursion(s) from lock in the window, {len(alone)} "
            f"with no port change, clock jump or start within {near:g} s"
            + (", one still open" if mem.episode is not None else "")
            + _holding(mem, "servo_downgraded"))


def _m_tx_timestamp_timeout(c: Ctx) -> str:
    n = sum(1 for x in c.window.notices if x.name == "tx_timestamp_timeout")
    mem = _peek(c)
    return (f"{n} transmit timestamp timeout(s) in the window"
            + (_holding(mem, "tx_timestamp_timeout") if mem else ""))


def _m_clock_jumped(c: Ctx) -> str:
    start = c.window.epoch_mono_s
    said = [x for x in c.window.notices if x.name == "clock_step"]
    late = [x for x in said if start is None or x.mono_s >= start + c.pp.settle_s]
    mem = _peek(c)
    return (f"{len(said)} clock jump notice(s) in the window, {len(late)} after the "
            f"{c.pp.settle_s:.0f} s settling time" + (_holding(mem, "clock_jumped") if mem else ""))


def _m_port_faulty(c: Ctx) -> str:
    w = c.window
    entries = sum(1 for p in w.port_changes if p.to_state == "FAULTY")
    now = sum(1 for state in w.network_port_state.values() if state == "FAULTY")
    mem = _peek(c)
    return (f"{entries} FAULTY entr{'y' if entries == 1 else 'ies'} in the window, {now} "
            f"port(s) FAULTY now" + (_holding(mem, "port_faulty") if mem else ""))


MEASURES: Dict[str, Callable[[Ctx], str]] = {
    "cadence_irregular": _m_cadence_irregular,
    "offset_spread_grew": _m_offset_spread_grew,
    "frequency_changed": _m_level("frequency_changed", _FREQ, "ppb"),
    "path_delay_changed": _m_level("path_delay_changed", _DELAY, "ns"),
    "master_changed": _m_master_changed,
    "servo_downgraded": _m_servo_downgraded,
    "tx_timestamp_timeout": _m_tx_timestamp_timeout,
    "clock_jumped": _m_clock_jumped,
    "port_faulty": _m_port_faulty,
}


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------

_ALREADY_UNGRADED = (AbstentionCode.NEVER_LOCKED, AbstentionCode.NO_SAMPLES,
                     AbstentionCode.BASELINE_TOO_SHORT)


def abstentions(profile, stream, findings: Sequence[RawFinding] = (),
                existing: Sequence[Abstention] = ()) -> List[Abstention]:
    """``BASELINE_TOO_SHORT`` for a daemon these rules could not compare with its past.

    Only for a daemon that has a gradeable window right now: one that is still pulling
    in, silent, or never locked is already described by the record, and a second line
    saying that it therefore has no baseline is bytes somebody pays for. Suppressed, too,
    for a daemon with a finding, for the reason ``rules._GRADING_GAP`` gives.
    """
    explained = {f.process for f in findings}
    ungraded = {a.subject for a in existing if a.code in _ALREADY_UNGRADED}
    latest = stream.latest_mono_s
    out: List[Abstention] = []
    for name, w in stream.windows.items():
        if name in explained or name in ungraded:
            continue
        c = Ctx(latest or 0.0, profile, stream, name, w)
        mem = _peek(c)
        if mem is None or not mem.covered(c, len(mem.window_rows(c))):
            continue
        have = len(mem.baseline(c, "p95_abs_offset_ns"))
        need = max(1, int(_knob(c, "baseline_min_blocks", BASELINE_MIN_BLOCKS)))
        if have >= need:
            continue
        since = f", {w.epoch_reason}" if (w.restarts or w.resumes) else ""
        out.append(Abstention(
            AbstentionCode.BASELINE_TOO_SHORT, f"{name}.baseline",
            f"{have} of {need} settled {c.det.window_s:.0f} s windows before this one, "
            f"so it was not compared with its own past{since}"))
    return out
