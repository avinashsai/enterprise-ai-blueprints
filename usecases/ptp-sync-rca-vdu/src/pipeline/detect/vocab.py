# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""What the daemons wrote, counted by shape and compared with their own past.

Every rule in this package measures something a human wrote a rule for. This module
measures the rest — and the rest is where an anomaly nobody has met yet arrives. On the
2026-09-11 station feed, 20 509 lines, the detector graded the samples and the port
transitions and left 9 272 lines counted as ``other``: a number in the record and nothing
else. Clustered by shape those 9 272 lines are **23 distinct templates**, two of which
(``port N (...): delay timeout`` and ``delay filtered N raw N``, 8 561 lines between them)
are the delay-request state machine ticking on a HEALTHY station. The other 21 are rare,
and the rare ones are the faults:

===============================  =========================================================
what was injected                what only this module can see
===============================  =========================================================
wrong phc2sys domain             ``Waiting for ptp4l...`` at 629× its own baseline rate
wrong ptp4l domain               ``announce timeout`` at 235×
NTP writing the same clock       ``negative delay`` / ``t3 - t2`` / ``rr =`` at 25× — the
                                 only trace of that fault anywhere in the log
wrong port                       ``LISTENING to FAULTY on FAULT_DETECTED``, ``waiting 2^N
                                 seconds to clear fault``, ``interface index N is down``,
                                 none of them ever written before
CPU contention                   ``have FOLLOW_UP N, expecting FOLLOW_UP but got SYNC N,
                                 dropping`` — a starved daemon dropping messages
port that does not exist         the mirror image: every shape the daemon normally writes
                                 goes to zero
===============================  =========================================================

So the point of this module is NOT to decide which of those is a problem. It is not a
rule, it fires on nothing, and it has no severity: a shape being new is a fact about a
log, not a fault, and the one time this pipeline let line-shapes imply menace it would
have reported a fault hardest on the healthiest station — see the note on what is
deliberately not a notice in ``ptp_log``. What this produces is the material the next two
readers need: the station agent chooses which tools to run from it, and the analyst reads
it to name a cause. Both of them are allowed to interpret. This is not.

Two disciplines follow from that.

*Compared with the station's own past, never with a threshold.* A shape is reported as
new, stopped, faster or slower relative to the same daemon's baseline in the same log.
There is no list of interesting words here, and adding one would make this module a
weaker copy of the rules.

*Bounded, because it shares a prompt with the measurements.* A record is 8 KB for two
CPU-served models, so the digest carries a handful of shapes and names how it chose them.
"""
from __future__ import annotations

import dataclasses
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from ..contracts import LineShape
from .ptp_log import Event, EventKind, body_of

#: Which kinds of line have a shape worth counting, and why the other three do not.
#:
#: ``NOTICE`` and ``PORT_STATE`` are read by rules, and are here anyway: a rule reads the
#: ones it knows by name, and the count beside the finding is what says whether this is the
#: rate at which this station always says it. ``OTHER`` is the reason the module exists —
#: 9 272 lines of the measured feed that nothing else looks at.
#:
#: ``SAMPLE`` and ``SUMMARY`` are excluded because the rules measure them exactly: their
#: rate, their gaps and their absence are graded findings, and a second and coarser account
#: of the same thing would spend the digest's slots restating the record. ``CONFIG`` is
#: excluded because 207 configuration lines are 207 distinct shapes, all of them new at the
#: first restart — they would fill both the cap and the digest, and they have their own
#: carrier in ``reported_config`` and ``config_changes``. ``UNPARSED`` has no shape worth
#: keeping: it is text this parser did not recognise, and its count is the measurement.
SHAPED_KINDS = (EventKind.NOTICE, EventKind.PORT_STATE, EventKind.OTHER)

#: A PTP clock identity — ``001094.fffe.0d1f2c-1`` — collapsed whole. A record already
#: carries which master was selected as a field on that notice, and left to the number
#: rules below an identity would become a different shape per master: a station that saw
#: three grandmasters would report three new shapes and no relation between them.
_CLOCK_ID = re.compile(r"\b[0-9a-fA-F]{6}\.[0-9a-fA-F]{4}\.[0-9a-fA-F]{6}(?:-\d+)?\b")
_HEX = re.compile(r"\b0[xX][0-9a-fA-F]+\b")
_FLOAT = re.compile(r"[-+]?\d+\.\d+")
_INT = re.compile(r"[-+]?\d+")
_SPACES = re.compile(r"\s+")

#: Ceilings on the two strings this module puts in a record. The shape is a key and is
#: quoted in the digest; the example is one whole line, the only place a reader sees the
#: real device names and numbers the shape replaced.
SHAPE_MAX_CHARS = 96
EXAMPLE_MAX_CHARS = 140

#: How many distinct shapes one daemon may be tracked with. A real station's whole
#: vocabulary is 23; a log this parser has never met could be anything, and a dict keyed
#: by unbounded text is how a monitor runs a station out of memory. Shapes past the cap
#: are counted, not kept, and the count is published so nobody reads a bounded vocabulary
#: as a complete one.
MAX_SHAPES_TRACKED = 400

#: How many UNDECLARED daemons may be tracked. They are counted here as well as in
#: ``Stream.undeclared`` — a daemon nobody declared writing on the station is material, and
#: dropping it because the profile is incomplete is how the profile's gap becomes a blind
#: spot — but the number of them a merged journald feed can contain is not bounded by
#: anything this module controls, and the per-daemon cap above is only a cap if the number
#: of daemons is one too. The declared daemons are outside it: the profile bounds them, and
#: counted in, eight undeclared idents writing first would have left phc2sys untracked on the
#: day it first printed ``Waiting for ptp4l``.
MAX_PROCESSES = 8

#: How much of its own past a daemon needs before "it has never written this before" is
#: a statement about the station rather than about when the monitor started. Measured: the
#: first injected fault of the 2026-09-11 feed had 16 s of log behind it, and 26 shapes —
#: every line a restart prints — were new against that. A monitor started five minutes ago
#: knows nothing about what is normal here, and should say so instead of inventing news.
NEW_BASELINE_MIN_S = 600.0

#: How far a shape's rate has to move before the move is worth a slot. Measured on the
#: 2026-09-11 feed: the real departures were 3.9×, 4.8×, 24.8×, 235× and 629×, while
#: neither of the two high-volume healthy shapes moved by 3× in any window. So this
#: separates the faults from the chatter on that corpus with room on both sides.
RATE_SHIFT_FACTOR = 3.0

#: Below this many lines a ratio is arithmetic on noise: one line against a 120 s window
#: is a 60× departure from a baseline of one an hour, and means nothing.
RATE_MIN_LINES = 3

#: How many lines of a shape the baseline says to expect in this window before its absence
#: is worth reporting. Anything rarer is absent from most windows of a healthy station.
CEASED_MIN_EXPECTED = 5.0

#: How many shapes a record carries. Six fits the byte budget beside the findings and the
#: evidence, and is enough for the two departures a real incident has plus what normal
#: looks like next to them.
DIGEST_LIMIT = 6

#: How close in time two lines have to be for the daemon to have written them in one
#: breath. linuxptp stamps the whole of one delay calculation with a single timestamp —
#: measured on the 2026-09-11 feed, ``delay timeout``, ``negative delay``,
#: ``delay = (t2 - t3) * rr + (t4 - t1)``, ``t2 - t3``, ``t4 - t1``, ``rr =`` and
#: ``delay filtered`` all at 172353.964 — so this is a millisecond's grace, not a window
#: within which two events might be related.
FOLD_WITHIN_S = 0.05

#: How much of a shape's own output must fall inside another's moments before it is part of
#: it. Asymmetric, and the direction is what makes it safe: a rare shape whose every
#: sighting coincides with a once-a-second one belongs to that utterance, while the
#: once-a-second one does NOT belong to the rare one — only a quarter of its lines are
#: anywhere near it. Read the other way round this would fold a fault's own signature into
#: the healthiest line in the log, which is the failure ``_spread`` exists to prevent.
FOLD_MIN_OVERLAP = 0.8

#: How many companions one entry names before the rest are only counted. Naming them all
#: would spend on one utterance the bytes that folding it saved.
FOLD_MAX_NAMED = 3

#: How the last companion entry says there were more than it named. A prefix, and not just
#: a sentence, because the readers of ``with_lines`` format the entries — the report puts a
#: shape in backticks so that ``delay = (t2 - t3) * rr + (t4 - t1)`` survives markdown —
#: and this is how they tell prose from something the daemon wrote.
FOLD_MORE_PREFIX = "and "


def shape_of(line: str) -> str:
    """One line reduced to its shape: the words kept, the numbers replaced.

    The daemon's name and stamp come off first, because they are the two parts of a line
    that differ on every copy of it and between two collectors reading the same station.

    Runs of spaces are collapsed, and that is not cosmetic — linuxptp aligns its debug
    output with padding (``delay   filtered   412   raw   470``), so a shape built without
    collapsing them differs whenever a number changes width, and the same line arrives as
    a dozen shapes.
    """
    body = _CLOCK_ID.sub("ID", body_of(line))
    body = _HEX.sub("H", body)
    body = _FLOAT.sub("F", body)
    body = _INT.sub("N", body)
    body = _SPACES.sub(" ", body).strip()
    return body[:SHAPE_MAX_CHARS]


@dataclass
class ShapeStat:
    """One shape, everything this module knows about it, and one line as written.

    TWO lines as written, because the first copy of a shape and the newest copy of it are
    each the right quote in a different record, and a tracker holding one of them makes the
    other unquotable. Which of the two a digest uses is decided in ``digest`` — that is a
    question about the window it is reporting, not about what this tracker remembers.
    """

    kind: str
    count: int = 0
    first_mono_s: float = 0.0
    last_mono_s: float = 0.0
    example: str = ""
    #: The newest copy of this shape, whenever it was written. Held beside the first one
    #: rather than replacing it: the memory is one string per shape, capped by
    #: ``MAX_SHAPES_TRACKED`` per daemon, and keeping the window's own lines in the deque
    #: instead would multiply what a 120 s window of a real station costs.
    newest_example: str = ""


@dataclass
class _ProcessVocab:
    first_mono_s: Optional[float] = None
    shapes: Dict[str, ShapeStat] = field(default_factory=dict)
    dropped: int = 0


class Vocabulary:
    """Every daemon's line shapes: all of them since the feed began, and this window's.

    Two counts per shape, because one of them alone answers nothing. The lifetime count
    is the baseline — what this station normally says — and the windowed count is what it
    is saying now. A monitor holding only the second has no idea whether 237 copies of a
    line are a fault or a Tuesday.
    """

    def __init__(self, window_s: float, declared: Iterable[str] = ()) -> None:
        self.window_s = window_s
        #: The daemons the profile declares: never refused a tracker, and never left out of
        #: a digest of a window they wrote in. See ``MAX_PROCESSES`` and ``digest``.
        self.declared: Tuple[str, ...] = tuple(declared)
        self.by_process: Dict[str, _ProcessVocab] = {}
        #: (mono_s, process, shape) for the current window only, so a windowed count is a
        #: count and not an estimate. Trimmed with everything else.
        self.recent: Deque[Tuple[float, str, str]] = deque()

    # -- ingest ------------------------------------------------------------
    def observe(self, event: Event) -> None:
        if (event.kind not in SHAPED_KINDS or event.mono_s is None
                or not event.process):
            return
        mono_s, process = event.mono_s, event.process
        vocab = self.by_process.get(process)
        if vocab is None:
            undeclared = sum(1 for name in self.by_process if name not in self.declared)
            if process not in self.declared and undeclared >= MAX_PROCESSES:
                return
            vocab = self.by_process.setdefault(process, _ProcessVocab())
        if vocab.first_mono_s is None or mono_s < vocab.first_mono_s:
            vocab.first_mono_s = mono_s
        key = shape_of(event.line)
        if not key:
            return
        written = event.line.strip()[:EXAMPLE_MAX_CHARS]
        stat = vocab.shapes.get(key)
        if stat is None:
            if len(vocab.shapes) >= MAX_SHAPES_TRACKED:
                vocab.dropped += 1
                return
            stat = ShapeStat(kind=event.kind.value, first_mono_s=mono_s,
                             last_mono_s=mono_s, example=written)
            vocab.shapes[key] = stat
        stat.count += 1
        # By the stamp, not by arrival. A merged feed is allowed to be a few seconds out of
        # step between its files — two ptp4l instances logging to two files write the same
        # shapes — and "the newest copy" taken as "the last one read" quoted a line older
        # than the one ``last_mono_s`` dated, in the same entry.
        if mono_s >= stat.last_mono_s:
            stat.last_mono_s = mono_s
            stat.newest_example = written
        if mono_s < stat.first_mono_s:
            stat.first_mono_s, stat.example = mono_s, written
        self.recent.append((mono_s, process, key))

    def trim(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.recent and self.recent[0][0] < cutoff:
            self.recent.popleft()

    # -- queries -----------------------------------------------------------
    def windowed(self) -> Dict[Tuple[str, str], int]:
        counts: Dict[Tuple[str, str], int] = {}
        for _, process, key in self.recent:
            counts[(process, key)] = counts.get((process, key), 0) + 1
        return counts

    def moments(self) -> Dict[Tuple[str, str], List[float]]:
        """When each shape was written in this window, in order. Sorted because the deque
        is: the times come out of one merged feed, read forward."""
        when: Dict[Tuple[str, str], List[float]] = {}
        for mono_s, process, key in self.recent:
            when.setdefault((process, key), []).append(mono_s)
        return when

    def digest(self, now: float, limit: int = DIGEST_LIMIT) -> Tuple[LineShape, ...]:
        """The shapes worth a slot in one record, the biggest departure first.

        The window is this tracker's own — ``now`` back one ``window_s`` — and deliberately
        not the record's ``scope`` window, which stretches back to the incident's onset and
        can be an hour wide. Counting a 120 s deque over an hour's span would divide a real
        count by a made-up number and report every rate as a fortieth of itself.

        Ranked and not filtered: something is always returned for a DECLARED daemon that
        wrote anything in the window, because "nothing unusual in what it wrote" is itself
        worth one line in a record whose findings are about silence. That was this
        docstring's claim before it was the code's: a declared daemon whose only lines in
        the window were one or two of a shape with no rate got no row, and one crowded out
        by louder undeclared idents got none either. Its best-ranked shape now takes a slot
        ``_worth_a_slot`` would not have given it, and ``_spread`` seats it first.
        """
        window_from = now - self.window_s
        span = max(self.window_s, 1e-6)
        counts = self.windowed()
        reports: List[LineShape] = []
        unseated: Dict[str, LineShape] = {}
        for process, vocab in self.by_process.items():
            baseline_span = max(0.0, window_from - (vocab.first_mono_s
                                                    if vocab.first_mono_s is not None
                                                    else window_from))
            for key, stat in vocab.shapes.items():
                in_window = counts.get((process, key), 0)
                before = stat.count - in_window
                baseline_rate = (before / baseline_span) if baseline_span > 0 else None
                rate = in_window / span
                verdict = _compare(in_window, before, rate, baseline_rate,
                                   baseline_span, span)
                worth = _worth_a_slot(verdict, in_window, baseline_span, span)
                if not worth and not (in_window and process in self.declared):
                    continue
                shape = LineShape(
                    process=process, kind=stat.kind, shape=key,
                    in_window=in_window, per_s=round(rate, 4),
                    baseline_per_s=(None if baseline_rate is None
                                    else round(baseline_rate, 4)),
                    baseline_span_s=round(baseline_span, 1),
                    versus_baseline=verdict,
                    example=_quotable(stat, before),
                    # When this shape was FIRST written, for the two verdicts where that
                    # is the onset of something rather than the start of the log.
                    first_mono_s=(round(stat.first_mono_s, 3)
                                  if verdict in ("new", "unseen_before") else None),
                    # When it was last written, always. An entry with no time on it is one
                    # a later reader cannot place, and these entries do travel: a closing
                    # record carries the most departed sighting of each shape, which was
                    # measured in a window that has since scrolled past.
                    last_mono_s=round(stat.last_mono_s, 3))
                if verdict in ("faster", "slower"):
                    # How far, not just which way. One decimal, from the one formula the
                    # ranking sorts on, so no reader is told ×24 about the entry a digest
                    # ranked fourth.
                    shape = dataclasses.replace(
                        shape, times_baseline=round(departure_of(shape), 1))
                if worth:
                    reports.append(shape)
                elif (process not in unseated
                      or rank_of(shape) < rank_of(unseated[process])):
                    unseated[process] = shape
        seated = {shape.process for shape in reports}
        reports.extend(shape for process, shape in unseated.items() if process not in seated)
        return choose(fold(reports, self.moments()), limit, keep=self.declared)

    def counts(self) -> Dict[str, int]:
        """What the digest is a selection FROM, so nobody reads six shapes as all of them."""
        tracked = sum(len(v.shapes) for v in self.by_process.values())
        out = {"shapes_tracked": tracked}
        dropped = sum(v.dropped for v in self.by_process.values())
        if dropped:
            out["shapes_over_cap"] = dropped
        return out


def fold(shapes: Iterable[LineShape],
         moments: Dict[Tuple[str, str], List[float]]) -> List[LineShape]:
    """One utterance, one slot: shapes a daemon wrote at the same moments as another.

    linuxptp prints a delay calculation as seven lines under one timestamp, which is seven
    shapes rising and falling together. Ranked individually they are seven separate
    departures, and on the 2026-09-11 feed four of them took four of a record's six slots —
    four rows to say one thing, while the rest of what the station wrote did not fit. The
    slots exist to carry DIFFERENT things.

    So the best-ranked of a group keeps the slot and names the others with their own counts.
    Nothing is lost that a reader needs: the companion's text is there, its count is there,
    and past ``FOLD_MAX_NAMED`` the rest are counted rather than named.

    Two shapes are one utterance when the moments of the lower-ranked one are, almost all of
    them, moments of the higher-ranked one — see ``FOLD_MIN_OVERLAP`` for why that test has
    a direction. A shape with no sighting in this window (``stopped``, ``absent``) has no
    moments to compare and is never folded: whether it used to be written together with
    something else is a question about a window that has gone.
    """
    kept: List[LineShape] = []
    unnamed: Dict[int, int] = {}
    for shape in sorted(shapes, key=rank_of):
        mine = moments.get((shape.process, shape.shape)) or ()
        into = None
        if mine:
            for index, rep in enumerate(kept):
                if rep.process != shape.process:
                    continue
                theirs = moments.get((rep.process, rep.shape)) or ()
                if theirs and _inside(mine, theirs) >= FOLD_MIN_OVERLAP:
                    into = index
                    break
        if into is None:
            kept.append(shape)
        elif len(kept[into].with_lines) < FOLD_MAX_NAMED:
            kept[into] = dataclasses.replace(
                kept[into], with_lines=kept[into].with_lines + (_companion(shape),))
        else:
            unnamed[into] = unnamed.get(into, 0) + 1
    for index, more in unnamed.items():
        kept[index] = dataclasses.replace(
            kept[index], with_lines=kept[index].with_lines
            + (f"{FOLD_MORE_PREFIX}{more} more at the same moments",))
    return kept


def refold(shapes: Iterable[LineShape]) -> List[LineShape]:
    """The same discipline for a collection whose entries come from different windows.

    An incident keeps the most departed sighting of every shape it has seen, and those
    sightings were measured minutes apart: there are no shared moments left to compare, so
    ``fold`` cannot run again. What does survive from each entry's own window is the folding
    DECISION — an entry says which shapes it stood for — and that is enough to stop the same
    utterance taking two rows.

    Measured on the 2026-09-11 feed, this is not hypothetical: 11 rows across the 14 closing
    records were a shape that a better-ranked row already named, each of the pair naming the
    other. The closing record is the one document an operator opens, and it was the one
    spending two of its six rows to say one thing twice.

    The cost is stated: the sighting that loses its row was the most departed one, and the
    count that survives is the one measured in the window the pair were folded in. A shape
    the winning row only COUNTED rather than named keeps its own row, because a count with
    no text is not a mention.

    The pairing can also arrive the other way round — the row that names a companion ranks
    BELOW it, because the two were folded in a window where the ranking was reversed. Then
    both keep their rows and the mention loses its count: one shape with two different counts
    in one document reads as two things, while the bare mention still says the two were one
    utterance, which is the part worth keeping.
    """
    kept: List[LineShape] = []
    has_a_row: set = set()
    named: set = set()
    for shape in sorted(shapes, key=rank_of):
        if (shape.process, shape.shape) in named:
            continue
        here: List[str] = []
        for item in shape.with_lines:
            companion, _ = split_companion(item)
            if not companion:
                here.append(item)                     # the overflow note, counted only
                continue
            here.append(companion if (shape.process, companion) in has_a_row else item)
            named.add((shape.process, companion))
        kept.append(dataclasses.replace(shape, with_lines=tuple(here)))
        has_a_row.add((shape.process, shape.shape))
    return kept


def _companion(shape: LineShape) -> str:
    """How a folded entry names one of the shapes it stood for."""
    return f"{shape.shape} (n={shape.in_window})"


def split_companion(item: str) -> Tuple[str, Optional[int]]:
    """A ``with_lines`` entry taken apart: the shape, and the count this pipeline added.

    One place knows the form because three readers need it apart. The report puts the shape
    in a code span and the count outside it, so that a cell copied into ``grep`` is what the
    daemon wrote; ``refold`` has to recognise a shape a row already named. The overflow note
    is prose and comes back as no shape at all.
    """
    if item.startswith(FOLD_MORE_PREFIX):
        return "", None
    shape, marker, count = item.rpartition(" (n=")
    if not marker or not count.endswith(")") or not count[:-1].isdigit():
        return item, None
    return shape, int(count[:-1])


def _inside(mine: Iterable[float], theirs: List[float]) -> float:
    """What fraction of ``mine`` has a line of ``theirs`` within ``FOLD_WITHIN_S``.

    Both sequences are in time order, so one pass over each is enough.
    """
    mine = list(mine)
    matched = at = 0
    for when in mine:
        while at < len(theirs) and theirs[at] < when - FOLD_WITHIN_S:
            at += 1
        if at < len(theirs) and theirs[at] <= when + FOLD_WITHIN_S:
            matched += 1
    return matched / len(mine) if mine else 0.0


def choose(shapes: Iterable[LineShape], limit: int = DIGEST_LIMIT,
           keep: Iterable[str] = ()) -> Tuple[LineShape, ...]:
    """The shapes one record carries, out of any collection of them.

    Shared with the detector, which holds a second collection: the most departed sighting
    of each shape while an incident ran, for the closing record. Selecting that with its
    own ranking would let the closing record and the live ones disagree about which line
    mattered — the two documents a reader compares first. ``keep`` names the daemons that
    are seated whatever their rank; see ``_spread``.
    """
    return _spread(sorted(shapes, key=rank_of), limit, tuple(keep))


def _spread(ranked: List[LineShape], limit: int,
            keep: Tuple[str, ...] = ()) -> Tuple[LineShape, ...]:
    """Fill the slots a daemon at a time, best first, so no one daemon takes them all.

    Straight ranking does not survive one property of this log: linuxptp prints its delay
    calculation as FOUR lines that always move together, so one debug block on the healthy
    daemon takes four of six slots. Measured on the wrong-domain injection, that pushed
    ``Waiting for ptp4l...`` at 870 times its baseline rate — the daemon the incident was
    about, and the only shape in the window that was about the fault — to the bottom of the
    digest and, on two records, out of it.

    So the daemons take turns: each one's best shape, then each one's second, until the
    slots run out. Ordered by whose best is the biggest departure, so a two-daemon station
    with one loud daemon still leads with the loud one.

    ``fold`` now collapses that particular block into one entry before this runs, so the
    two are not the same guard doing the same job twice: folding joins shapes written at the
    SAME MOMENTS, and this shares the record between daemons whose loud output has nothing
    to do with each other.

    Taking turns only shares the slots when there are fewer daemons than slots. With more,
    the ones whose best ranks lowest get none, and that can be a declared daemon behind six
    undeclared idents of a merged journal. So the daemons in ``keep`` are seated before the
    turns start, and the others fill what is left in their rank order.
    """
    by_process: Dict[str, List[LineShape]] = {}
    for shape in ranked:
        by_process.setdefault(shape.process, []).append(shape)
    queues = list(by_process.values())
    if len(queues) > limit and keep:
        room = max(0, limit - sum(1 for q in queues if q[0].process in keep))
        others = [id(q) for q in queues if q[0].process not in keep][:room]
        queues = [q for q in queues if q[0].process in keep or id(q) in others]
    chosen: List[LineShape] = []
    while len(chosen) < limit and queues:
        queues = [q for q in queues if q]
        for queue in queues:
            if len(chosen) >= limit:
                break
            chosen.append(queue.pop(0))
    return tuple(chosen)


#: How each way of departing from the baseline ranks for a slot in a record. New text and
#: text that stopped are the two facts no other field of a record can carry; a rate that
#: moved is next; steady output is context, and context is what the budget takes first.
VERDICT_RANK = {"new": 0, "stopped": 1, "unseen_before": 2, "faster": 2, "slower": 2,
                "steady": 3, "absent": 4}


def rank_of(shape: LineShape) -> Tuple[int, float, int]:
    """How one sighting of a shape ranks against another sighting of the same shape.

    Read off the published fields rather than kept beside them, so that a caller holding
    LineShapes from several records — an incident keeping the most departed sighting of
    each, the way it keeps the worst sighting of each finding — ranks them by the same
    order the digest itself used.
    """
    return (VERDICT_RANK.get(shape.versus_baseline, 3),
            -departure_of(shape), -shape.in_window)


def _compare(in_window: int, before: int, rate: float,
             baseline_rate: Optional[float], baseline_span: float,
             span: float) -> str:
    """How this window's rate stands to the same daemon's own past. One word, no grade.

    Every comparative answer needs at least a window of that past behind it. A baseline
    shorter than the window it is being compared with is not a baseline: measured on the
    synthetic fixtures, a 14 s history of one startup transition extrapolates to "8 of
    these were due in this window and none came", which is a rate invented out of a
    single line. Where the past is too short the relation is left unstated rather than
    guessed, and ``baseline_span_s`` in the record says why.
    """
    comparable = baseline_span >= span
    if before == 0 and in_window > 0:
        if baseline_span >= NEW_BASELINE_MIN_S:
            return "new"
        # Not enough past to call it news. It still ranks above steady output, because a
        # reader deciding what to measure wants to see it — with the baseline span beside
        # it saying how little this monitor knows.
        return "unseen_before"
    if in_window == 0:
        expected = (baseline_rate or 0.0) * span
        return ("stopped" if comparable and expected >= CEASED_MIN_EXPECTED
                else "absent")
    if (comparable and baseline_rate and in_window >= RATE_MIN_LINES
            and before >= RATE_MIN_LINES):
        if rate >= baseline_rate * RATE_SHIFT_FACTOR:
            return "faster"
        if rate * RATE_SHIFT_FACTOR <= baseline_rate:
            return "slower"
    return "steady"


def _quotable(stat: ShapeStat, before: int) -> str:
    """The copy of this shape a reader should be shown: one of the lines being counted.

    The entry around it is about a window — its count, its rate and ``last_mono_s`` all
    are — and the example is the only part of it with a stamp inside the text, so a reader
    places the whole row by that stamp. The first copy this daemon ever wrote is the right
    one when every copy is in the window, which is exactly ``before == 0``: the two verdicts
    that report ``first_mono_s`` are those, and the quote agrees with the figure. Otherwise
    the newest copy is the one inside the window, and it agrees with ``last_mono_s``.

    Measured on the 2026-09-11 feed: the shape a report built its mechanism on was quoted
    from 4545 s before the incident, because the daemon had written five copies of it during
    an earlier fault and the tracker kept the oldest. Three of that record's four rows were
    quoted from before the onset, and the report dated the whole story from them.
    """
    if before == 0:
        return stat.example
    return stat.newest_example or stat.example


def _worth_a_slot(verdict: str, in_window: int, baseline_span: float,
                  span: float) -> bool:
    """Which shapes a record carries at all — a selection, like ``CARRIED_OPTIONS``.

    Two ways a shape earns its bytes, and a shape with neither is left in the log where a
    reader who wants it can still find it.

    *It differs from the same daemon's own past*, measured against a past long enough to
    differ from. ``new``, ``stopped``, ``faster`` and ``slower`` are exactly those, and
    they are always carried however few lines they are: the whole trace of one injected
    fault on the measured feed was three lines of ``negative delay``.

    *Or it is a rate*. Everything else — output as usual, and text with no comparable past
    — is only worth reading as "this is what this daemon says at this rate", and a single
    line in two minutes establishes no rate. It is also already in the record: a line that
    was written once, in the window, and mattered is in ``evidence`` or in a finding's own
    fields.
    """
    if verdict in ("new", "stopped", "faster", "slower"):
        return True
    if verdict == "unseen_before":
        return baseline_span >= span or in_window >= RATE_MIN_LINES
    return in_window >= RATE_MIN_LINES


def departure_of(shape: LineShape) -> float:
    """How far from its own baseline, as a number. Never a severity.

    Direction-free on purpose: 30× as often and a thirtieth as often are equally far from
    normal, and which of the two matters is the reader's judgement. ``versus_baseline``
    already says which way it went. Public because the report prints this ratio and the
    ranking sorts on it, and a second formula for "how far" would let a report say ×24
    about the entry a digest ranked fourth.
    """
    rate, baseline_rate = shape.per_s, shape.baseline_per_s
    if baseline_rate is None or baseline_rate <= 0:
        return rate
    return max(rate / baseline_rate, baseline_rate / max(rate, 1e-9))
