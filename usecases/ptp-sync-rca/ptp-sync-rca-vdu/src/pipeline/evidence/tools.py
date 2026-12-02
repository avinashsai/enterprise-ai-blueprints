# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""What may be measured on the station, and how each answer is reduced.

Every tool here obeys three rules.

*It answers one question.* The question is in its ``purpose`` string, which is also
what the model requesting it reads. A tool that answers "how is the NIC" cannot be
planned from an abstention; a tool that answers "did any PTP frame arrive on this port
in the last eight seconds" can.

*It returns a summary, not a dump.* The station's raw output goes to the store; what
travels is a few hundred bytes a model can read next to a payload. 4193 lines of
kernel log make a worse prompt than the four that mention this interface.

*Nothing found is a result.* A capture with no packets returns EMPTY and says so in
words. That is the strongest evidence this pipeline can produce about a silent master,
and a tool that returned it as an error would throw it away.

One shared clock makes the scoping possible at all: ``dmesg`` prints seconds since boot
by default, which is the clock the PTP daemons stamp their own lines with. Rendering
those stamps as dates (``dmesg --ctime``) destroys the correspondence and produces the
"they use different clocks" conclusion that makes a scoped read look impossible.
"""
from __future__ import annotations

import json
import re
from typing import (Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set,
                    Tuple)

from ..contracts import EvidenceStatus
from .host import MAX_OUTPUT_BYTES, CommandResult
from .toolserver import HEADLINE_BYTES, ArgSpec, ToolContext, ToolResult, tool

#: Kernel messages worth a slot even when they name no device, by class: the subsystems
#: that can take a port away, move a clock or drop a timestamp, and the words a kernel
#: uses when something failed. A line scores once per class it matches, so "link down
#: after a reset" outranks either alone; one that names this incident's own device or
#: daemon outranks any single class (``_NAMED_WEIGHT``).
_KERNEL_CLASSES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\blink (?:is |status )?(?:up|down)\b|\bcarrier\b",
    r"\breset",
    r"time(?:d)?[ _-]?out",
    r"timestamp|hwtstamp",
    r"\bptp|\bphc",
    r"\bpps\b",
    r"\bdpll|\bpll\b|\bcgu\b",
    r"clocksource|\bsync\b|\bclock\b|time (?:jump|step|warp)",
    r"hung task|blocked for more than|soft lockup|hard lockup|rcu\w* (?:detected )?stall",
    r"watchdog",
    r"\berr(?:or)?s?\b|\bfail|\bfault|call trace|\boops\b|\bbug\b|segfault"
    r"|killed process|out of memory|\bpanic",
    r"\baer\b|pcieport|firmware|\bsfp\b|thermal|throttl|\bfec\b|malformed"
    r"|machine check|\bmce\b",
    r"\b\d+\s*(?:[mun]?secs?|[mun]s|seconds?)\s+(?:passed|elapsed)\b|hogged cpu"
    r"|interrupt took|took too long",
))
_NAMED_WEIGHT = 3

#: Kernel lines that say work was held up, with the duration each states and the question
#: it raises. They are about the HOST before they are about whatever printed them: work a
#: driver runs on a schedule that ran seconds apart was queued on time and not run, and on
#: the 2026-09-24 contention case the one kernel line in the window — ``ice …: 3351 msecs
#: passed between update to cached PHC time`` — was read by eight reports of ten as the
#: driver's fault. What it measured is said beside it with the question it leaves open,
#: never an answer to it: the evidence says what was seen, the analyst says why.
_HELD_UP: Tuple[Tuple["re.Pattern[str]", str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), question) for pattern, question in (
        (r"\b(?P<n>\d+)\s*(?P<unit>[mun]?secs?|[mun]s|seconds?)\s+(?:passed|elapsed)\b",
         "was that work waiting for a CPU, or on its device?"),
        (r"\bstuck for (?P<n>\d+)(?P<unit>s)\b", "what held that CPU?"),
        (r"\bblocked for more than (?P<n>\d+) (?P<unit>seconds?)\b",
         "what was it waiting on?"),
        (r"\bhogged CPU for >(?P<n>\d+)(?P<unit>us)\b", "what else needed that CPU?"),
        (r"\btook too long to run: (?P<n>\d+(?:\.\d+)?) (?P<unit>msecs?)\b",
         "what was delaying interrupts?"),
        (r"\binterrupt took (?P<n>\d+) (?P<unit>ns)\b", "what was delaying interrupts?"),
        (r"\bRT throttling activated\b", "what was running at real-time priority?"),
        (r"\brcu\w*\b.*\bstall", "what kept a CPU from the scheduler?"),
    ))

_UNIT_S = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
           "ms": 1e-3, "msec": 1e-3, "msecs": 1e-3, "us": 1e-6, "usec": 1e-6,
           "usecs": 1e-6, "ns": 1e-9, "nsec": 1e-9, "nsecs": 1e-9}

#: How many kernel lines the summary shows: the most relevant, in time order. The rest
#: are counted, so a reader knows the choice was made.
_KERNEL_KEPT = 12

#: What a packet capture makes the kernel say about the port it listens on. This pipeline
#: takes captures (``wire_ptp_capture``), so on a scoped port these lines are the
#: measurement's own footprint: counted apart, never given a slot as a station event.
_CAPTURE_FOOTPRINT = re.compile(
    r"(?i)\b(?:entered|left) promiscuous mode\b|\bprom=\d+\s+old_prom=\d+")

_DMESG_LINE = re.compile(r"^\[\s*(?P<mono>\d+\.\d+)\]\s*(?P<body>.*)$")

#: A captured frame, by its timestamp. Matching the timestamp rather than the MAC
#: separator is what makes the count survive a tcpdump build that prints link-level
#: headers differently — and the number of frames is the whole answer this tool gives.
_FRAME = re.compile(r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}\.\d+)\s")

#: The hex dump ``-xx`` produces under each frame: an offset, then 16-bit words.
_HEX_LINE = re.compile(r"^\s+0x(?P<offset>[0-9a-f]{4}):\s+(?P<body>[0-9a-f ]+?)\s*$")

#: PTP message types, from the low nibble of the first header byte (IEEE 1588 table 19).
#: Read from the bytes rather than from tcpdump's own words on purpose: tcpdump 4.99
#: prints no message name at all for these frames and renders the version byte unmasked
#: ("PTPv18" for a perfectly ordinary PTPv2.1 frame), so a parser that reads the printer
#: reports "unrecognised" on a healthy station — and then concludes, in a sentence a
#: model will repeat, that no Announce is being transmitted.
_PTP_TYPES = {0x0: "sync", 0x1: "delay_req", 0x2: "pdelay_req", 0x3: "pdelay_resp",
              0x8: "follow_up", 0x9: "delay_resp", 0xa: "pdelay_resp_follow_up",
              0xb: "announce", 0xc: "signaling", 0xd: "management"}

#: The tag protocol identifiers libpcap's ``vlan`` keyword matches: 802.1Q, 802.1ad (the
#: outer tag of QinQ) and the pre-standard 0x9100 some switches still stack with.
_VLAN_TPIDS = frozenset({0x8100, 0x88A8, 0x9100})

#: What the capture asks the kernel for: PTP over layer 2 (0x88f7) or UDP (319/320),
#: untagged, in one VLAN tag or in two. PTP over UDP is invisible to an ethertype filter,
#: and PTP on a VLAN is invisible to an untagged one — either gap reports a busy port as a
#: silent wire, the most confident wrong answer this pipeline could produce. ``vlan``
#: shifts every offset AFTER it by one tag, so the untagged terms come first and each
#: tagged level repeats them; BPF gives ``and`` and ``or`` equal precedence, hence the
#: brackets, each its own argument.
_PTP_TERMS = ("ether", "proto", "0x88f7", "or", "udp", "port", "319",
              "or", "udp", "port", "320")
_PTP_FILTER = (*_PTP_TERMS, "or", "(", "vlan", "and", "(", *_PTP_TERMS,
               "or", "(", "vlan", "and", "(", *_PTP_TERMS, ")", ")", ")", ")")

_COUNTER = re.compile(r"^\s*(?P<name>[\w.]+):\s*(?P<value>\d+)\s*$")

#: The two ``lock_status`` values a PLL that is following something reports. Named here as
#: well as in ``_DPLL_LOCK`` because two tools read this attribute from two different
#: places — the sysfs directory under one port, and the whole board through ``dpll`` — and
#: a reader who sees them disagree about the word "locked" cannot tell which to believe.
_DPLL_LOCKED = ("locked", "locked-ho-acq")

#: Counters that say something about synchronisation even when they read zero — the
#: reason they are listed separately from the error counters below. A multicast receive
#: counter that is not moving is how you learn that nothing is arriving on a port whose
#: general packet counter is frozen by a hardware filter.
_ALWAYS = re.compile(r"(?i)(multicast|timestamp|ptp|pause)")

#: Counters that read zero on a port that is working, so any non-zero value is a fact
#: worth a sentence. ``link_down`` and ``carrier`` are here with the frame losses because
#: a port that went down and came back loses every frame in between, and the drivers
#: count that event rather than the frames: ice publishes ``port.link_down_events``, mlx5
#: ``link_down_events_phy``. A name may match this AND ``_ALWAYS`` — ``rx_timestamp_dropped``
#: does — and then it is both: listed even at zero because its zero is informative, and
#: named in the verdict when it is not zero, because a dropped hardware timestamp is a
#: measurement the servo did not get.
_WHEN_NONZERO = re.compile(
    r"(?i)(err|drop|discard|miss|crc|fifo|nobuf|over|under|fail|timeout|abort"
    r"|link_down|carrier|reset)")

#: How long the counter sample watches, and why there is one at all. Every number
#: ``ethtool -S`` prints is cumulative since the interface came up, so on a station with
#: months of uptime a non-zero error counter says something went wrong once — it does not
#: say it is going wrong now, and an incident is a question about now. Measured on this
#: host: a 10 Gb port reads ``rx_total_discard_pkts=344, rx_stat_err=59`` and has been up
#: for weeks; read once, that is a number a model can hang a cause on, and a cause dated
#: "some time since boot" is a wrong answer that looks like a right one. Two reads a few
#: seconds apart make the difference reportable, the same discipline ``_LOAD_SAMPLE_S``
#: follows, with the same limit: it measures ITS OWN seconds and says so.
_COUNTER_SAMPLE_S = 2.0

#: How many moved counters the movement line carries. One line, so a budget drops it
#: whole rather than cutting it mid-number, and a busy NIC keeps hundreds of counters.
_MOVED_KEPT = 8

#: How many other Sync-carrying domains the capture's verdict names; the per-domain
#: inventory after it lists every one, and the verdict is a 150-byte line.
_DOMAINS_NAMED = 4

#: The counter that says whether anything is ARRIVING, across drivers: ice calls it
#: ``rx_multicast.nic``, i40e ``rx_multicast``, mlx5 ``rx_multicast_phy``. It is the one
#: counter whose zero is a finding rather than the absence of one — a port that has never
#: counted a multicast frame has never received PTP, because PTP is multicast unless
#: somebody configured otherwise — and it is the counter to read rather than
#: ``rx_packets``, which a NIC's own multicast filter can leave frozen on a port that is
#: receiving perfectly well.
_RX_MULTICAST = re.compile(r"(?i)(rx.*multicast|multicast.*rx)")


def _plural(count: int, noun: str) -> str:
    """A summary is read by a person; "1 kernel lines" makes them trust it less."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


# ---------------------------------------------------------------------------

@tool("kernel_log_window",
      "kernel messages inside this incident's time window, and the two minutes before "
      "it, that mention its devices or anything that can move a clock",
      {"pad_s": ArgSpec("count", required=False, default=120, maximum=300)},
      max_seconds=15.0)
def _kernel_log_window(c: ToolContext) -> ToolResult:
    """The kernel's account of the same interval, and only that interval.

    Scoped here rather than by the caller because the scope is a property of the
    incident, not of whoever is asking: an unscoped kernel log is thousands of lines
    that will be summarised by a model into whichever line happens to look dramatic.
    On a long-uptime host with two dozen interfaces those lines are mostly boot-time
    firmware complaints and link training on unrelated NICs, and reading them made every
    incident on the previous pipeline's station look driver-caused.

    ``pad_s`` reaches BEFORE the window as well as after it, and its default is two
    minutes because of the direction causes run in: a NIC reset or a link flap that
    explains a sync excursion necessarily precedes the excursion, and the window starts
    where the DETECTOR first had something to grade. Thirty seconds of look-back is
    enough to miss the cause of the incident it was called about.

    COVERAGE is part of the answer. The ring buffer wraps, and a long-uptime station's
    ``dmesg`` outgrows the runner's cap, so "nothing in the window" is said only when the
    lines read reach back past the window's start; short of that the summary says which
    seconds were read instead of reporting a silence nobody measured. Lines older than
    the window are set aside before the cap (``_KernelSpan``), which is what keeps a
    megabyte of boot messages from pushing the window itself out of what is kept.
    """
    pad = float(c.args.get("pad_s", 120))
    lo = max(0.0, c.scope.window_from_mono_s - pad)
    hi = c.scope.window_to_mono_s + pad
    span = _KernelSpan(lo)
    result = c.host.run(["dmesg"], c.budget_s, keep=span.keep)
    if result.timed_out:
        return ToolResult(EvidenceStatus.TIMEOUT,
                          "dmesg did not finish in time: the kernel's account of this "
                          "window was not read")
    if result.returncode != 0:
        return ToolResult(EvidenceStatus.ERROR,
                          f"dmesg failed (rc {result.returncode}): the kernel's account "
                          f"of this window was not read\n{result.stderr.strip()[:200]}")

    stamped: List[Tuple[float, str]] = []
    for line in result.stdout.splitlines():
        match = _DMESG_LINE.match(line)
        if match:
            stamped.append((float(match.group("mono")), match.group("body")))
    raw = len(result.stdout) + result.truncated_bytes
    if not stamped:
        said = ("printed nothing: the ring buffer was cleared or cannot be read, so "
                "this window is not covered" if not result.stdout.strip() else
                f"printed {_plural(len(result.stdout.splitlines()), 'line')} with no "
                f"[seconds since boot] stamp, so which fall in this window is not known")
        return ToolResult(EvidenceStatus.ERROR, f"dmesg {said}",
                          detail=result.stdout, raw_bytes=raw)

    # How far back the lines reach. Lines the filter set aside as older than the window
    # prove the log starts before it, unless the cap then cut the newer lines' start too.
    covered_from = stamped[0][0]
    if span.older and not result.kept_tail and span.first is not None:
        covered_from = min(covered_from, span.first)
    complete = covered_from <= lo
    window = f"{lo:.1f}-{hi:.1f} s"
    gap = (f"the runner's {MAX_OUTPUT_BYTES // 1024} KiB cap kept only the newest lines"
           if result.kept_tail else
           "the ring buffer holds nothing older (it wrapped or was cleared)")
    if covered_from > hi:
        return ToolResult(
            EvidenceStatus.ERROR,
            f"kernel log starts at {covered_from:.1f} s since boot, after the window "
            f"{window} ended: none of it was read\n{gap}",
            detail=result.stdout, raw_bytes=raw)
    read = f"read {covered_from:.1f}-{stamped[-1][0]:.1f} s since boot"
    if complete:
        coverage = f"{read}, which covers the whole window {window}"
        if span.older:
            coverage += (f" ({_plural(span.older, 'older line')} set aside to fit the "
                         f"runner's cap)")
    else:
        coverage = f"{read} of the window {window}: {gap}"
    unread = (f"the log starts at {covered_from:.1f} s: {lo:.1f}-{covered_from:.1f} s of "
              f"the window was not read")

    # Daemons count as names of this incident alongside the devices. The kernel talks
    # about a dying process by its name and about a NIC by its device, and a filter
    # that knows only devices drops the segfault of the very daemon that went quiet.
    subjects = [s for s in (*c.scope.interfaces, *c.scope.pci_addresses,
                            *c.scope.processes) if s]
    ports = [i for i in c.scope.interfaces if i]
    in_window: List[Tuple[float, str]] = []
    footprint = 0
    for mono, body in stamped:
        if not lo <= mono <= hi:
            continue
        if _CAPTURE_FOOTPRINT.search(body) and any(p in body for p in ports):
            footprint += 1
            continue
        in_window.append((mono, body))
    captures = (f"{_plural(footprint, 'promiscuous-mode line')} on "
                f"{', '.join(ports)} not counted: packet captures write them, this "
                f"pipeline's own included" if footprint else "")

    relevant = [(m, b) for m, b in in_window if _kernel_score(b, subjects)]
    if not relevant:
        if not complete:
            status, head = (EvidenceStatus.OK,
                            f"nothing read is about this incident, but {unread}")
        elif in_window:
            status, head = (EvidenceStatus.EMPTY,
                            f"{_plural(len(in_window), 'kernel line')} in the window, "
                            f"none naming this incident's devices or daemons and none "
                            f"about links, resets, timestamps or clocks")
        elif footprint:
            status, head = (EvidenceStatus.EMPTY,
                            f"between {lo:.1f} s and {hi:.1f} s since boot the kernel "
                            f"logged only what packet captures make it log")
        else:
            status, head = (EvidenceStatus.EMPTY,
                            f"the kernel logged nothing at all between {lo:.1f} s and "
                            f"{hi:.1f} s since boot")
        return ToolResult(status, "\n".join(x for x in (head, coverage, captures) if x),
                          detail=result.stdout, raw_bytes=raw)

    about, repeats = _collapse_repeats(relevant)
    held = _held_up(about)
    named = sum(1 for _, b in relevant if _kernel_score(b, subjects) >= _NAMED_WEIGHT)
    best = sorted(about, key=lambda line: (-_kernel_score(line[1], subjects),
                                           line[0]))[:_KERNEL_KEPT]
    picked = sorted(best)
    # Counted before the fold and after it, because they are different facts and a head
    # that mixes them ("2 of 41 lines are about this incident (41 name a device)") reads
    # as a bug in the tool to the only person who would notice.
    counted = f"{len(relevant)} of {_plural(len(in_window), 'kernel line')}"
    head = (f"{counted} in the window are about this incident ({named} name its "
            f"devices or daemons)" if complete else
            f"{counted} read are about this incident, but {unread}")
    held_line = ""
    if held:
        # The longest first: it is the one quoted, and the headline's "up to" is its.
        mono, body, seconds, question = held[0]
        took = f" for {_duration(seconds)}" if seconds is not None else ""
        most = (f" for {'up to ' if len(held) > 1 else ''}{_duration(seconds)}"
                if seconds is not None else "")
        head, _ = _fit_clauses(head, [f"{len(held)} of them say"
                                      f"{'s' if len(held) == 1 else ''} work was held "
                                      f"up{most}"], after_head="; ")
        held_line = (f"the kernel says work was held up{took}: \"{body}\" at {mono:.1f} s"
                     + (f" (and {_plural(len(held) - 1, 'line')} more like it)"
                        if len(held) > 1 else "")
                     + f" — {question}")
    folded = []
    if repeats:
        folded.append(f"{_plural(len(about), 'distinct line')} after folding "
                      f"{_plural(repeats, 'repeat')} into a count")
    if len(about) > len(picked):
        folded.append(f"the {len(picked)} most relevant are shown in time order, "
                      f"{len(about) - len(picked)} more omitted")
    body = "\n".join(f"  [{m:.6f}] {b}" + (f"  (x{n})" if n > 1 else "")
                     for m, b, n in picked)
    lines = (head, held_line, coverage, "; ".join(folded), captures, body)
    return ToolResult(EvidenceStatus.OK, "\n".join(x for x in lines if x),
                      detail=result.stdout, raw_bytes=raw)


def _held_up(lines: Sequence[Tuple[float, str, int]]
             ) -> List[Tuple[float, str, Optional[float], str]]:
    """The lines saying work was held up, longest first: ``(mono, body, seconds, question)``.

    A line that states no duration (RT throttling, an RCU stall) sorts after every one
    that does, and among those the earliest comes first.
    """
    found = []
    for mono, body, _ in lines:
        for pattern, question in _HELD_UP:
            match = pattern.search(body)
            if not match:
                continue
            groups = match.groupdict()
            seconds = (float(groups["n"]) * _UNIT_S.get(groups["unit"].lower(), 1.0)
                       if groups.get("n") else None)
            found.append((mono, body, seconds, question))
            break
    return sorted(found, key=lambda held: (held[2] is None, -(held[2] or 0.0), held[0]))


def _duration(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{seconds:.1f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.{0 if seconds >= 1e-2 else 1}f} ms"
    return f"{seconds * 1e6:.0f} µs"


class _KernelSpan:
    """The line filter the runner applies when ``dmesg`` is over its cap, and what it saw.

    Lines older than the window are set aside before the cap, so boot-time messages
    cannot push the window out. The first stamp and the number set aside are kept because
    together they prove how far back the log reaches, which is what the summary's
    coverage line has to state.
    """

    def __init__(self, lo: float) -> None:
        self.lo = lo
        self.first: Optional[float] = None
        self.older = 0

    def keep(self, line: str) -> bool:
        match = _DMESG_LINE.match(line)
        if not match:
            return True
        mono = float(match.group("mono"))
        if self.first is None:
            self.first = mono
        if mono < self.lo:
            self.older += 1
            return False
        return True


def _kernel_score(body: str, subjects: List[str]) -> int:
    named = _NAMED_WEIGHT if any(s in body for s in subjects) else 0
    return named + sum(1 for pattern in _KERNEL_CLASSES if pattern.search(body))


def _collapse_repeats(lines: List[Tuple[float, str]]
                      ) -> Tuple[List[Tuple[float, str, int]], int]:
    """Identical messages folded into one line with a count, keeping the first stamp.

    A kernel that says the same thing forty times — a driver resetting in a loop, a
    ratelimited warning — would otherwise fill every slot this summary has and push out
    the one different line, which is the line that says what else was happening. The
    count is kept because forty of them is a different fact from one.
    """
    order: List[Tuple[float, str]] = []
    counts: Dict[str, int] = {}
    for mono, body in lines:
        if body in counts:
            counts[body] += 1
            continue
        counts[body] = 1
        order.append((mono, body))
    folded = [(mono, body, counts[body]) for mono, body in order]
    return folded, sum(n - 1 for n in counts.values())


@tool("interface_counters",
      "link state and the NIC counters that bear on synchronisation for one interface, "
      "each read twice a couple of seconds apart so a lifetime total can be told from "
      "something happening now",
      {"iface": ArgSpec("iface")},
      max_seconds=14.0)
def _interface_counters(c: ToolContext) -> ToolResult:
    """Counters, with the zero-valued ones that matter kept on purpose, and dated.

    A receive counter reading zero is the finding when the question is whether
    anything is arriving. Filtering to non-zero values — the obvious reduction —
    deletes exactly that answer.

    TWO reads, ``_COUNTER_SAMPLE_S`` apart, because a cumulative counter cannot be
    dated: "this port has discarded 344 frames" is true of a port that dropped them all
    in one storm last March, and an incident opened this minute is not about last March.
    The difference is the part an analyst can use, and the part that can be denied — a
    total that did not budge while this was watching is evidence AGAINST the NIC, which
    is worth as much as evidence for it and is what a single read cannot give.

    The order is the verdict, then the sentence that says how to read it, then the
    measurements, for the reason ``_domain_verdict`` records: ``fit_text`` keeps whole
    lines from the top, and the tightest share a crowded bundle gives one summary fits
    about one line. Written link-state-first, as this was, that one line said "speed
    10000Mb/s, duplex Full, link detected yes" — the most reassuring sentence available —
    on a port whose next line named 344 discards and 59 receive errors, and the CLI's
    one-line render of an evidence item shows the first line and nothing else.
    """
    iface = c.args["iface"]
    share = c.budget_s / 4
    link = c.host.run(["ethtool", iface], share)
    stats = c.host.run(["ethtool", "-S", iface], share)
    if not stats.ok and not link.ok:
        return ToolResult(EvidenceStatus.ERROR,
                          f"ethtool could not read {iface}, so neither its link nor its "
                          f"counters are known\n"
                          f"{(stats.stderr or link.stderr).strip()[:200]}")

    state: Dict[str, str] = {}
    for line in link.stdout.splitlines() if link.ok else ():
        for key in ("Speed", "Duplex", "Link detected", "Port"):
            if line.strip().startswith(key + ":"):
                state[key] = line.split(":", 1)[1].strip()

    # A counter read that failed is not a port whose counters are all zero: it is named,
    # and nothing below claims what it would have measured.
    first = _ethtool_counters(stats.stdout) if stats.ok else {}
    unread = ("" if first
              else f"its counters are unread (ethtool -S {_failure(stats)})"
              if not stats.ok else "ethtool -S listed no counters for it")
    again = CommandResult(["ethtool", "-S", iface], 1, "", "", 0.0)
    if not unread:
        c.host.sleep(_COUNTER_SAMPLE_S)
        again = c.host.run(["ethtool", "-S", iface], share)
    second = _ethtool_counters(again.stdout) if again.ok else {}
    # The second read is what dates a total. When it failed, a sentence about "these 2 s"
    # is a measurement nobody made, so every branch below that dates something asks this.
    again_failed = ("" if second or unread else
                    f"the second read {_failure(again)}" if not again.ok
                    else "the second read listed no counters")

    always = [name for name in first if _ALWAYS.search(name)]
    errors = [name for name in first if _WHEN_NONZERO.search(name)]
    grew = {name: second[name] - first[name] for name in second
            if second[name] > first.get(name, 0)}
    if not state and not first:
        # Both answered and neither said anything: a failed read is not this.
        status = EvidenceStatus.EMPTY if link.ok and stats.ok else EvidenceStatus.ERROR
        return ToolResult(status,
                          f"{iface}: ethtool returned nothing usable"
                          + ("" if status is EvidenceStatus.EMPTY else
                             f" (link read {'ok' if link.ok else _failure(link)}, "
                             f"counter read {'ok' if stats.ok else _failure(stats)})"),
                          detail=link.stdout + stats.stdout + link.stderr + stats.stderr)

    carrier = state.get("Link detected")
    # "has link" is said only when ethtool said it: a link read that failed is named.
    lead = (f"{iface} has link" if carrier == "yes"
            else f"{iface} (link state unread: ethtool {_failure(link)})" if not link.ok
            else f"{iface} (link state not reported)")
    bad_now = sorted(name for name in errors if name in grew)
    bad_ever = sorted(name for name in errors if first[name])
    arriving = sorted(name for name in always if _RX_MULTICAST.search(name))
    nothing_arrived = bool(arriving) and not any(first[name] or grew.get(name)
                                                for name in arriving)
    sampled = f"these {_COUNTER_SAMPLE_S:.0f} s"
    none_wrong = "no counter that only moves when something goes wrong"
    # One short line, then the names. A 240-byte share of a bundle spends 80 of it saying
    # what it cut, so the verdict has about 150 bytes: enough to say WHICH of the four
    # readings this is and whether it is happening now, not enough to also list five
    # counter names. Written as one sentence with the names in it, as this was first, the
    # whole thing was dropped and the reader got the truncation notice and nothing else.
    if carrier is not None and carrier != "yes":
        verdict = (f"{iface} has NO link ({carrier}), so this port is not carrying "
                   f"anything at all" + (f"; {unread}" if unread else ""))
        reading = ("no frame crosses a port without carrier, so nothing below this line "
                   "is evidence about what the other end is doing")
    elif unread:
        verdict = f"{lead}, and {unread}"
        reading = ("so nothing here says whether frames are arriving on this port or "
                   "being lost on it")
    elif nothing_arrived:
        verdict = (f"{lead}{' but' if carrier == 'yes' else ''} has counted ZERO "
                   f"multicast frames since it came up"
                   + (f", none in {sampled} either" if not again_failed else "")
                   + f" ({arriving[0]}=0)")
        reading = ("PTP is multicast unless somebody configured otherwise, so a port that "
                   "has never counted one has never received PTP on this cable — a "
                   "unicast configuration would also read zero here"
                   + (f"; {again_failed}, so whether one arrives now is unmeasured"
                      if again_failed else ""))
    elif bad_now:
        subject, verb = _wrong_only(len(bad_now))
        verdict = (f"{iface}: {subject} {verb} RISING right now — "
                   f"{bad_now[0]} +{grew[bad_now[0]]} in {sampled}")
        reading = ("a frame the NIC discards, or one lost while the port was down, never "
                   "reaches the daemon — and in the daemon's own log a Sync that was lost "
                   "looks exactly like a Sync the other end never sent")
    elif bad_ever and again_failed:
        subject, verb = _wrong_only(len(bad_ever))
        verdict = (f"{iface}: {subject} {verb} non-zero; {again_failed}, so whether any "
                   f"moves is unknown")
        reading = "so these totals are undated: they say nothing about when"
    elif bad_ever:
        subject, verb = _wrong_only(len(bad_ever))
        verdict = (f"{iface}: {subject} {verb} non-zero, and NOT ONE of them moved in "
                   f"{sampled}")
        reading = ("these totals are cumulative since the interface came up and may "
                   "predate this incident by months — undated, they are not evidence "
                   "about it")
    elif again_failed:
        verdict = (f"{iface}: {none_wrong} is non-zero, and whether any of them is moving "
                   f"could not be measured: {again_failed}")
        reading = "so the totals below are undated: they say nothing about when"
    else:
        verdict = (f"{lead}{',' if carrier == 'yes' else ':'} "
                   f"{'and ' if carrier == 'yes' else ''}{none_wrong} is non-zero or "
                   f"moved in {sampled}")
        reading = ("a port that loses nothing while it is watched can still have lost "
                   "something before the sample; what this rules out is the sample")

    # The names, on their own line: which counter it was is the next thing after which
    # reading this is, and a name is no use to a reader who was not told how to date it.
    named = ""
    if bad_now:
        named = (f"rising in {sampled}: "
                 + ", ".join(f"{name} +{grew[name]}" for name in bad_now[:_MOVED_KEPT]))
        static = [name for name in bad_ever if name not in grew]
        if static:
            named += ("; non-zero but not moving: "
                      + ", ".join(f"{name}={first[name]}" for name in static[:_MOVED_KEPT]))
    elif bad_ever:
        named = ("non-zero since the interface came up: "
                 + ", ".join(f"{name}={first[name]}" for name in bad_ever[:12]))

    moved = sorted(name for name in grew if _ALWAYS.search(name) or name in errors)
    parts = [verdict]
    if named:
        parts.append(named)
    parts.append(reading)
    if not second:
        pass
    elif moved:
        parts.append(f"counters that moved in {sampled}: "
                     + ", ".join(f"{name} +{grew[name]}" for name in moved[:_MOVED_KEPT])
                     + (f" (and {len(moved) - _MOVED_KEPT} more)"
                        if len(moved) > _MOVED_KEPT else ""))
    else:
        parts.append(f"no sync-relevant or error counter on this port moved in {sampled}"
                     + (f", including the {_plural(len(always), 'counter')} listed below "
                        f"even at zero" if always else ""))
    if state:
        parts.append(f"{iface}: " + ", ".join(f"{k.lower()} {v}"
                                             for k, v in state.items()))
    if always:
        parts.append("sync-relevant totals since the interface came up: "
                     + ", ".join(f"{name}={first[name]}" for name in always[:12]))
    if not bad_ever and not unread:
        parts.append(f"{none_wrong} on this port is non-zero")
    detail = "\n".join([link.stdout, stats.stdout or stats.stderr]
                       + ([] if unread else [f"--- again after {_COUNTER_SAMPLE_S:.0f} s ---",
                                             again.stdout]))
    return ToolResult(EvidenceStatus.OK, "\n".join(parts), detail=detail,
                      raw_bytes=len(detail))


def _failure(result: CommandResult) -> str:
    """How a read failed, in the words a summary uses."""
    return "did not finish" if result.timed_out else f"failed (rc {result.returncode})"


def _wrong_only(count: int) -> Tuple[str, str]:
    """"3 counters that only move when something goes wrong", and the verb that follows.

    The class is spelled out rather than called "error counters" because a reader who does
    not already know which counters those are cannot tell whether the sentence is bad
    news, and the names themselves are on the line below.
    """
    if count == 1:
        return "1 counter that only moves when something goes wrong", "is"
    return f"{count} counters that only move when something goes wrong", "are"


def _ethtool_counters(text: str) -> Dict[str, int]:
    """``ethtool -S`` output as a mapping, so two reads can be subtracted."""
    found: Dict[str, int] = {}
    for line in text.splitlines():
        match = _COUNTER.match(line)
        if match:
            found[match.group("name")] = int(match.group("value"))
    return found


@tool("service_state",
      "whether a daemon of this incident is running, stopped but still present, or "
      "absent — and when it last started",
      {"process": ArgSpec("process")},
      max_seconds=10.0)
def _service_state(c: ToolContext) -> ToolResult:
    """State and restart history — deliberately not the command line.

    The started-at value is monotonic, so it is directly comparable with the log and
    with the incident's own window: a daemon whose start time falls inside the window
    restarted during the fault, which no amount of reading its offsets would reveal.

    ``ExecStart`` is not requested. It is the operator's most recent configuration
    change, and returning it means the pipeline quotes an injected fault back as if it
    had discovered it.

    A unit that is not active is NOT the same fact as a daemon that is not running, so
    that case is cross-checked against the process table. On a station whose daemons are
    started by a script or a tmux pane — the normal case in a lab, and what this pipeline
    met on its first live host — systemd says ``inactive/dead`` while the clock it is
    being asked about is locked to a nanosecond. Reading only systemd there produces a
    report whose first sentence is "the daemon is dead", which is false and which the
    stage after it cannot check.
    """
    process = c.args["process"]
    unit = f"{process}.service"
    properties = ["ActiveState", "SubState", "Result", "NRestarts",
                  "ExecMainPID", "ExecMainStartTimestampMonotonic"]
    waited = c.budget_s / 2
    result = c.host.run(["systemctl", "show", unit,
                         *[f"--property={p}" for p in properties]], waited)
    if result.timed_out:
        # SYSTEMD NOT ANSWERING IS A FACT ABOUT SYSTEMD. ``systemctl show`` asks PID 1,
        # which does not answer while it reloads, and "systemctl show ptp4l.service hung"
        # reads as ptp4l hanging. On the station the m07 revert made systemd reload for
        # 39 s, and both units timed out beside a ptp4l logging a master offset every
        # second. The process table does not go through systemd, so it is still read,
        # and whether the daemon runs is its answer.
        running, sentence, _ = _outside_systemd(
            c, process, f"systemd did not answer about {unit} in {waited:.0f} s; ",
            where="")
        status = (EvidenceStatus.OK if running else EvidenceStatus.EMPTY
                  if running is False else EvidenceStatus.TIMEOUT)
        return ToolResult(status, f"{sentence}\nThat wait is systemd's, not {process}'s: "
                                  f"the process table is read without it.",
                          detail=result.stdout)
    if result.returncode != 0:
        return ToolResult(EvidenceStatus.ERROR,
                          f"systemctl show {unit} failed (rc {result.returncode}), so "
                          f"whether {process} runs is unread\n"
                          f"{result.stderr.strip()[:200]}")
    values = dict(line.split("=", 1) for line in result.stdout.splitlines()
                  if "=" in line)
    state = values.get("ActiveState")
    if not state:
        running, sentence, _ = _outside_systemd(c, process,
                                                f"systemd knows no unit {unit}; ")
        # None is a question that could not be asked, not a daemon found absent.
        status = (EvidenceStatus.OK if running else EvidenceStatus.EMPTY
                  if running is False else EvidenceStatus.ERROR)
        return ToolResult(status, sentence, detail=result.stdout)
    started_us = values.get("ExecMainStartTimestampMonotonic") or "0"
    # A unit that never ran reports 0, which is a real position on this clock — and
    # claiming a daemon started at boot when it never started at all is worse than
    # saying nothing about when it started.
    started_s = (int(started_us) / 1e6
                 if started_us.isdigit() and int(started_us) > 0 else None)
    inside = (started_s is not None
              and c.scope.window_from_mono_s <= started_s <= c.scope.window_to_mono_s)
    # systemd reports 0 for a unit with no main process, and "pid 0" reads like a pid.
    main_pid = values.get("ExecMainPID")
    has_main = bool(main_pid and main_pid.isdigit() and main_pid != "0")
    head = f"{unit}: {values.get('ActiveState')}/{values.get('SubState')}"
    clauses = []
    explained = ""
    if has_main:
        # An ACTIVE unit whose main process is stopped or defunct is the same trap as a
        # daemon outside systemd: the unit is what systemd was told, the state is what
        # the process is doing.
        main_state, _ = _proc_stat(c, main_pid)
        clauses.append(f"main process {_state_brief(main_state)}")
        explained = f"main process is {_state_word(main_state)}"
    if started_s is not None:
        clauses.append(f"started at {started_s:.1f} s since boot"
                       + (" — INSIDE this incident's window" if inside else ""))
    clauses += [f"restarts {values.get('NRestarts', '?')}",
                f"pid {main_pid if has_main else 'none'}",
                f"result {values.get('Result', '?')}"]
    # The verdict is the unit's state and what its process is doing, with as many of the
    # rest as fit; the ones that do not, and what the process state means, are line two.
    line, rest = _fit_clauses(head, clauses)
    second = "; ".join(part for part in (", ".join(rest), explained) if part)
    summary = line + (f"\n{second}" if second else "")
    if state == "active":
        return ToolResult(EvidenceStatus.OK, summary, detail=result.stdout,
                          raw_bytes=len(result.stdout))

    running, sentence, working = _outside_systemd(c, process)
    if running:
        # The order is the finding. Read as written — unit first — this tool answered
        # "inactive/dead" about a daemon that had been keeping a clock to 30 ns all day,
        # and every stage after it repeated the first sentence it was given. On a station
        # whose daemons come up in a tmux pane, the unit's state is a fact about a unit
        # nobody started, and putting it second is what makes the summary true.
        tail = (f" — systemd is not how this daemon was started here, so the unit "
                f"being {state} is not the fault"
                if working else
                " — systemd is not how this daemon was started here; what is wrong "
                "is the state of the process above, not the unit")
        whole = ", ".join([head, *clauses]) + (f"; {explained}" if explained else "")
        return ToolResult(EvidenceStatus.OK, f"{sentence}\n{whole}{tail}",
                          detail=result.stdout, raw_bytes=len(result.stdout))
    if running is None:
        # A unit that is not active says the daemon is stopped only once the process table
        # agrees, so a table that could not be read goes in the verdict beside the unit —
        # on line two, the first line alone reads "inactive/dead" as the daemon's state.
        rest = ", ".join(clauses) + (f"; {explained}" if explained else "")
        return ToolResult(EvidenceStatus.OK, f"{head}; {sentence}\n{rest}",
                          detail=result.stdout, raw_bytes=len(result.stdout))
    return ToolResult(EvidenceStatus.OK, f"{summary}\n{sentence}",
                      detail=result.stdout, raw_bytes=len(result.stdout))


def _fit_clauses(head: str, clauses: Sequence[str], sep: str = ", ",
                 after_head: str = ", ") -> Tuple[str, List[str]]:
    """``head`` and as many of ``clauses`` as keep it a headline, and the ones left over.

    The clauses come in the order a reader needs them, so the first one that does not fit
    ends the line: a shorter one after it is not promoted past it, which would put a
    detail in the verdict ahead of the fact the verdict is for.
    """
    line = head
    for kept, clause in enumerate(clauses):
        joined = f"{line}{sep if kept else after_head}{clause}"
        if len(joined.encode("utf-8")) > HEADLINE_BYTES:
            return line, list(clauses[kept:])
        line = joined
    return line, []


def _outside_systemd(c: ToolContext, process: str, prefix: str = "",
                     where: str = " outside systemd"
                     ) -> Tuple[Optional[bool], str, bool]:
    """Is a daemon of this name running without systemd, and since when.

    Three answers, kept apart on purpose: ``True`` — one is running and systemd does not
    own it; ``False`` — none is, so ``inactive`` really does mean stopped; ``None`` — the
    question could not be asked, which a reader must not mistake for either.

    ``where`` is what the sentences say about systemd. Empty when systemd did not
    answer: then whether it owns the process is exactly what is not known.

    ``pgrep -x`` matches the process NAME only. That is the whole point: the name is what
    identifies the daemon, while its arguments are the operator's own configuration, and
    a tool that returned those would quote an injected fault back as a discovery.

    EXISTING IS NOT WORKING. Each pid is reported with its scheduler state, because a
    stopped or defunct daemon is in the process table and writes nothing — its log goes
    quiet exactly as it would if it had died. Without the state the two are the same
    observation, and the first live run of this pipeline read a ``SIGSTOP``ped ptp4l as a
    healthy process and blamed something else entirely.
    """
    found = c.host.run(["pgrep", "-x", process], min(c.budget_s / 2, 5.0))
    if found.timed_out or found.returncode > 1:
        return None, (f"{prefix}whether a {process} process runs{where} could "
                      f"not be checked (pgrep rc {found.returncode})"), False
    pids = [word for word in found.stdout.split() if word.isdigit()]
    if not pids and found.returncode == 0:
        # pgrep's own "no match" is rc 1. Status 0 is a match whose pid this could not
        # read, and reading it as "none" would report a running daemon as absent.
        return None, (f"{prefix}pgrep matched a {process} process but printed no pid "
                      f"this could read"), False
    if not pids:
        return (False, f"{prefix}no {process} process is running{where}"
                        + (" either" if where else ""), False)
    shown = []
    briefs = []
    idle = False
    for pid in pids[:4]:
        state, started_s = _proc_stat(c, pid)
        idle = idle or state in _NOT_WORKING
        inside = (started_s is not None
                  and c.scope.window_from_mono_s <= started_s
                  <= c.scope.window_to_mono_s)
        shown.append(f"pid {pid} {_state_word(state)}" + (
            f", started at {started_s:.1f} s since boot"
            + (" — INSIDE this incident's window" if inside else "")
            if started_s is not None else " (start time unreadable)"))
        briefs.append(f"pid {pid} {_state_brief(state)}"
                      + (", started INSIDE this incident's window" if inside else ""))
    more = f" and {len(pids) - 4} more" if len(pids) > 4 else ""
    lead = (f"a {process} process EXISTS{where} but is not running"
            if idle else f"a {process} process IS running{where}")
    lead += f" ({len(pids)} pids)" if len(pids) > 1 else ""
    # The verdict gives each pid's state in a word or two; what that state means and when
    # the pid started are the line after it.
    line, _ = _fit_clauses(prefix + lead, briefs, sep="; ", after_head=": ")
    return True, f"{line}\n" + "; ".join(shown) + more, not idle


#: ``/proc/<pid>/stat`` reports a start time in USER_HZ units, which is 100 on every
#: architecture this runs on. Stated here rather than taken from ``os.sysconf``: the
#: station being measured is not always the machine doing the measuring, and a tick rate
#: read from the wrong box would put a daemon's start on a clock the record cannot use.
_USER_HZ = 100.0

#: The kernel's one-letter process states, spelled out for a reader who has to act on
#: them. Only the letters a daemon can actually be found in are named.
_STATE_WORDS = {
    "R": "running",
    # Spelled out because a reader who sees "sleeping" beside a daemon that stopped
    # logging concludes the daemon is idle and blames it. A PTP daemon spends almost all
    # of its life in this state: it is blocked in a socket read between two packets a
    # second apart. Sleeping is what a working daemon looks like.
    #
    # The clause order is load-bearing, and it was measured. Written as "sleeping,
    # blocked in a syscall — where a working daemon waits", the caveat came last and an
    # analyst quoted the head of it: "blocked in a syscall" became a high-confidence root
    # cause in four reports of one sweep. Anything that is true of every healthy station
    # has to read as normal in its FIRST clause, because the first clause is what gets
    # quoted.
    "S": "sleeping, which is where a working PTP daemon spends its life — blocked in a "
         "socket read between two packets, not stuck in one",
    "D": "in uninterruptible sleep",
    "T": "STOPPED (a signal suspended it — it holds its pid and does no work)",
    "t": "STOPPED by a debugger", "Z": "a ZOMBIE (exited, not yet reaped)",
    "X": "dead", "I": "idle",
}

#: States in which a process holds its pid, its sockets and its memory while doing
#: nothing at all. This is the distinction the tool exists to draw: such a daemon stops
#: writing its log exactly as a crashed one does, and every measurement that only asks
#: "is the process there" answers yes.
_NOT_WORKING = ("T", "t", "Z", "X")


#: The same states in the few words a verdict line has room for. The rule above holds here
#: too: the state every healthy daemon is in reads as normal in its first words.
_STATE_BRIEF = {"R": "running", "S": "sleeping (normal between packets)",
                "D": "in uninterruptible sleep", "T": "STOPPED by a signal",
                "t": "STOPPED by a debugger", "Z": "ZOMBIE (exited, unreaped)",
                "X": "dead", "I": "idle"}


def _state_word(state: Optional[str]) -> str:
    if state is None:
        return "(state unreadable)"
    return f"{state} — {_STATE_WORDS.get(state, 'an unknown state')}"


def _state_brief(state: Optional[str]) -> str:
    if state is None:
        return "state unreadable"
    return _STATE_BRIEF.get(state, f"in state {state}")


def _proc_stat(c: ToolContext, pid: str) -> Tuple[Optional[str], Optional[float]]:
    """This pid's scheduler state, and when it started on the record's own clock.

    Read together from one line because they answer one question between them: a daemon
    can be absent from the process table, or present in it and not running, and in a log
    those two are the same silence.

    Fields are counted from the last ``)`` because the second one is the process name in
    brackets and may itself contain spaces and brackets; splitting the whole line shifts
    every field after it for exactly the daemons whose name someone made interesting.
    """
    stat = c.host.read(f"/proc/{pid}/stat")
    if not stat:
        return None, None
    _, _, rest = stat.rpartition(")")
    fields = rest.split()
    state = fields[0] if fields and len(fields[0]) == 1 else None
    # state is field 3 of the stat line, so starttime — field 22 — is fields[19] here.
    if len(fields) < 20 or not fields[19].isdigit():
        return state, None
    return state, int(fields[19]) / _USER_HZ


#: How long each runqueue window watches, and how many are taken back to back. The kernel's
#: per-process wait counter is cumulative since the process started, so on a daemon that
#: has been up for days a two-minute stall is four decimal places of a lifetime ratio and
#: reads as zero; readings a few seconds apart measure the seconds the incident is about
#: instead. Several short windows rather than one long one: on the 2026-09-24 sweep a load
#: cycling 3 s on and 3 s off was sampled seven times by ONE 2 s window, five of those
#: landed in its off-phase, and each of the five said the daemons got a core whenever they
#: wanted one. Contiguous windows covering 6 s cannot all miss a cycle that short, and a
#: wait in any one of them is reported with the count of windows it was in — the same
#: discipline the wire capture follows, and the same limit: it measures ITS OWN seconds and
#: says which.
_LOAD_SAMPLE_S = 1.5
_LOAD_WINDOWS = 4

#: A share of wanted-CPU time spent waiting for a core, above which a daemon is being kept
#: off the processor rather than merely sharing it. Not a threshold for a verdict — the
#: numbers are printed either way — but the line at which the summary says so in words. A
#: PTP daemon wakes about once a second, runs for tens of microseconds and sleeps again, so
#: on an idle core this figure is a fraction of a percent.
_WAIT_SHARE_LOUD = 0.05

#: The absolute half of the same test, in milliseconds of run-queue wait per second of wall
#: time. A share alone calls noise contention: a daemon that runs for microseconds per
#: wake-up spends a large SHARE of what it wanted in ordinary wake-up latency on any busy
#: core, and a fraction of a millisecond per second doing it. Ten milliseconds a second is
#: a hundredth of the daemon's wall time spent queued — late by an amount a servo sees.
_WAIT_FLOOR_MS_PER_S = 10.0

#: The kernel's own gate: CPU pressure (``/proc/pressure/cpu``, ``some avg10``, percent)
#: under which the station lost no time worth the name to waiting for a core. A daemon
#: waiting above the floor while pressure stays under this is reported as exactly that —
#: two measurements that disagree — and not as contention.
_PSI_GATE_PCT = 1.0

#: The same figure, above which the station is contended SOMEWHERE even when the daemons'
#: own windows were not — the reading this tool used to open with "got a core". The station
#: this was measured on sat at 0.00-1.09% at rest and at 13-39.5% under the bursty load
#: above, and its off-phase samples printed "got a core" beside PSI of 19% and 39%. Not a
#: verdict either: the first line then leads with the disagreement instead of the half of
#: it that sounds like health.
_PSI_LOUD_PCT = 5.0

#: Scheduling policies that can starve everything else on a core. A SCHED_FIFO or
#: SCHED_RR task runs until it yields, and no amount of niceness on the PTP daemon changes
#: that: this is the one fact about another process that explains a timing daemon missing
#: its packets. SCHED_DEADLINE preempts both.
_REALTIME_POLICIES = {"FF": "SCHED_FIFO", "RR": "SCHED_RR", "DLN": "SCHED_DEADLINE"}

#: ``ps``'s policy column in the names a reader can look up.
_POLICY_NAMES = {"TS": "SCHED_OTHER", "B": "SCHED_BATCH", "IDL": "SCHED_IDLE",
                 "ISO": "SCHED_ISO", **_REALTIME_POLICIES}

#: The process table as every tool here reads it. The name goes LAST: a process name may
#: contain a space, and a column order that puts it first shifts every number after it for
#: exactly the process somebody named interestingly. The parent is there to tell kernel
#: threads and this measurement's own ``ps`` from the station's processes. No ``args``: on
#: a station somebody has just perturbed, the command line is the perturbation quoted back.
_PS_ARGV = ("ps", "-eo", "pid=,ppid=,pcpu=,rtprio=,policy=,psr=,comm=", "--sort=-pcpu")

#: How many per-daemon scheduling lines the summary carries, most telling first. A station
#: runs several processes of the same name — a scope naming two daemons matched five pids on
#: the box this was measured on — and each line costs about 190 bytes, so an unbounded block
#: of them pushes the line that NAMES the competitor out of a shared budget. What gets
#: dropped is counted in a trailing line: a reader is counting daemons, and a missing one
#: must not look like a daemon that was never there.
_DAEMON_LINES_KEPT = 4

#: Why a per-daemon line was dropped, in the words the trailing line uses. Ranked in this
#: order too: a daemon that waited is the finding, a daemon that ran is an answer, and a
#: daemon whose counters did not move is neither.
_DROPPED_KIND = {"absent": "not in the process table",
                 "served": "that got a core whenever it wanted one",
                 "silent": "whose scheduling counters did not move at all",
                 "unreadable": "whose scheduling counters could not be read"}


class _Proc(NamedTuple):
    """One row of ``_PS_ARGV``'s answer."""
    pid: str
    ppid: str
    pcpu: float
    rtprio: str
    policy: str
    psr: str
    comm: str


class _Wait(NamedTuple):
    """One daemon pid's run-queue sample: which kind of row it is, its worst window's wait
    rate, and how many of the windows it was read in were waiting ones."""
    process: str
    pid: str
    kind: str
    waited_ms_per_s: float
    windows_waited: int = 0
    windows: int = 0


@tool("host_load",
      "whether this station's CPUs let the PTP daemons run: system load, the kernel's "
      "own stall accounting, how long each daemon waited for a core over a few seconds, "
      "and which other processes were competing for one",
      {},
      max_seconds=20.0)
def _host_load(c: ToolContext) -> ToolResult:
    """Contention, measured — the one thing a log of offsets cannot show.

    A daemon that is not given a CPU behaves in the log exactly like a daemon that has
    stopped: it prints nothing for seconds at a time, then prints an offset built from a
    timestamp it read late. Every other tool here would call that station healthy —
    the process is alive and sleeping, the wire carries Sync, the NIC counters move — and
    on the 2026-09-17 sweep, with a real-time-priority load pinned to the core both
    daemons run on, the reports said "a transient stall or failure" for want of anything
    that could say otherwise. Nothing in the registry measured the host.

    The verdict goes FIRST and the competitor second, for the reason ``_domain_verdict``
    records: ``fit_text`` keeps whole lines from the top, a bundle over its budget can give
    one summary 320 bytes, and of everything measured here exactly one line NAMES something
    — the process holding the core, at its policy and priority. Ordered weakest-first, as
    this was, that line and the sentence reading it were the first two things a shared
    budget dropped, leaving an analyst the load average and a pressure percentage: enough to
    say the station was busy, not enough to say what made it busy. The measurements follow
    in the order the verdict leans on them: each daemon's own windows, which the first line
    was built from; the kernel's pressure over 10, 60 and 300 s, whose trend dates a load;
    then what was not counted and the minutes-long load average, which a cut drops first.

    No command line, here as everywhere: ``ps`` is asked for ``comm``, the name, and for
    the scheduling policy — not for ``args``, which on a station somebody has just
    perturbed is the perturbation quoted back as a discovery.

    THE VERDICT NEEDS TWO MEASUREMENTS TO AGREE: a daemon waiting at least
    ``_WAIT_FLOOR_MS_PER_S`` (and ``_WAIT_SHARE_LOUD`` of what it wanted), and the kernel's
    own pressure figure over ``_PSI_GATE_PCT``. A share alone called ordinary wake-up
    latency contention, and a count of real-time tasks alone called every station contended
    — each has dozens of kernel threads at FIFO priority. Those are left out, as is this
    measurement's own ``ps``, and a competitor counts only on a core the daemons may use.
    A daemon that is not there is an abstention in the first line, never a clean reading.

    NOR DOES ONE QUIET SAMPLE MAKE A QUIET STATION. The daemons' own windows can miss a
    load that comes and goes while the kernel's 10 s pressure average cannot, and a
    real-time task on the daemons' core can hold it in bursts between two samples; either
    beside windows that did not wait is reported as that disagreement, first, rather than
    as "got a core". The table is read again once the windows are over, so a load absent
    at the first read is still named if it was back by the second.
    """
    loadavg = c.host.read("/proc/loadavg")
    if not loadavg:
        return ToolResult(EvidenceStatus.ERROR,
                          "/proc/loadavg could not be read, so nothing here is known "
                          "about whether the daemons got a CPU")
    pressure, psi, psi_text = _pressure(c)
    table, table_error = _process_table(c)
    daemons = [(process, row.pid) for process in c.scope.processes
               for row in table if _named(row.comm, process)]
    cores, by_last_core = _daemon_cores(c, daemons)
    waits, rows, span_s = _runqueue_waits(c, daemons, absent=[
        process for process in c.scope.processes
        if not table_error and not any(name == process for name, _ in daemons)])
    seen, once = _merge_tables(table, [] if table_error else _process_table(c)[0])
    own = _own_pids(c, seen)
    competing, elsewhere, realtime, uncounted = _competing(
        seen, table_error, cores, {pid for _, pid in daemons}, own,
        names=c.scope.processes, once=once, by_last_core=by_last_core)
    headline, mode, spilled = _load_headline(c, rows, table_error, psi, psi_text,
                                             realtime, cores, span_s)

    # Short lines before anything long: the verdict with its numbers, the process named,
    # then how to read it. A 240-byte share of a bundle keeps the first, a 480-byte share
    # the first two, and the first two are the answer.
    parts: List[str] = [headline, competing]
    asked_s = _LOAD_WINDOWS * _LOAD_SAMPLE_S
    windows = (f"{span_s:.0f} s watched in {_LOAD_WINDOWS} windows of {_LOAD_SAMPLE_S:g} s"
               if span_s <= asked_s * 1.1 else
               f"{span_s:.0f} s watched in {_LOAD_WINDOWS} windows by the station's clock, "
               f"{asked_s:g} s asked for: this measurement itself ran late")
    if mode == "contended":
        parts.append(f"{windows}; a daemon kept off a CPU goes as silent as a stopped one, "
                     f"then reads its next timestamp late — a real offset, measured wrong")
    elif mode == "disagree":
        parts.append(f"{windows}; pressure is a 10 s average over every core and the wait "
                     f"is these seconds of one daemon, so the two can disagree; both "
                     f"numbers are above")
    elif mode == "unsettled":
        why = []
        if psi is not None and psi >= _PSI_LOUD_PCT:
            why.append("pressure is a 10 s average over every core and the wait is these "
                       "seconds of the daemons alone, so a load that comes and goes, or "
                       "one on cores the daemons were not on, reads exactly like this")
        if realtime:
            why.append("a real-time task runs until it yields, so one on the daemons' "
                       "cores can hold them off in bursts these seconds did not catch")
        parts.append(f"{windows}; " + "; ".join(why))
    elif mode == "quiet":
        parts.append(f"{windows}; a stall that had already ended is only visible in the "
                     f"averages below, not in a sample taken now")
    parts.extend(spilled)
    parts.extend(waits)
    parts.append(pressure)
    parts.extend(elsewhere)
    parts.append(_loadavg_line(c, loadavg))
    parts.extend(uncounted)
    detail = "\n".join([f"/proc/loadavg: {loadavg.strip()}",
                        c.host.read("/proc/pressure/cpu") or "no /proc/pressure/cpu",
                        *waits, competing, *elsewhere, *uncounted])
    return ToolResult(EvidenceStatus.OK, "\n".join(parts), detail=detail,
                      raw_bytes=len(detail))


def _load_headline(c: ToolContext, rows: List[_Wait], table_error: str,
                   psi: Optional[float], psi_text: str, realtime: int,
                   cores: Optional[Set[int]], span_s: float
                   ) -> Tuple[str, str, List[str]]:
    """The first line — the verdict, the seconds it covers and the numbers it rests on —
    which reading follows, and a line of whatever it had no room for.

    It has to stand alone, because it is the one line every budget keeps: in how many
    windows a daemon waited, its worst window as a share of wall time, the kernel's
    pressure figure, and the real-time tasks on the daemons' own cores. A daemon that was
    not measured is named in it. When the daemons' windows were quiet but the pressure or
    a real-time task on their cores says otherwise, the line opens with THAT — a model
    reading "got a core" first read a contended station as a healthy one.
    """
    span = f"{span_s:.0f} s"
    if not c.scope.processes:
        return (f"no daemon named in this incident: scheduling not measured; {psi_text}",
                "", [])
    if table_error:
        return (f"the process table could not be read ({table_error}): scheduling not "
                f"measured; {psi_text}"), "", []
    where = "their cores" if cores is not None else "any core (affinity unread)"
    rt_text = (f"{_plural(realtime, 'RT task')} on {where}" if realtime
               else f"no RT task on {where}")
    measured = [row for row in rows if row.kind in ("waited", "served")]
    if not rows or all(row.kind == "absent" for row in rows):
        return (f"no {'/'.join(c.scope.processes)} process: scheduling not measured; "
                f"{psi_text}, {rt_text}"), "", []
    if not measured:
        kinds = {row.kind for row in rows} - {"absent"}
        why = ({"silent": f"the daemons' counters did not move in {span}",
                "unreadable": "the daemons' scheduling counters were unreadable"}
               .get(kinds.pop() if len(kinds) == 1 else "",
                    "the daemons' counters did not move or could not be read"))
        absent = [row.process for row in rows if row.kind == "absent"]
        return (f"run-queue wait not measured: {why}; {psi_text}, {rt_text}"
                + (f"; no {'/'.join(absent)} process" if absent else "")), "", []
    names = list(dict.fromkeys(row.process for row in measured))
    missing = [process for process in c.scope.processes if process not in names]
    subject = "the daemons" if not missing else " and ".join(names)
    plural = not missing or len(names) > 1
    tails = [(1, "; ", _unmeasured(process, rows)) for process in missing]
    psi_clause, rt_clause = (2, ", ", psi_text), (3, ", ", rt_text)
    waited = [row for row in measured if row.kind == "waited"]
    if waited:
        worst = max(waited, key=lambda row: row.waited_ms_per_s)
        count = f"in {worst.windows_waited} of {worst.windows} windows"
        if psi is None or psi >= _PSI_GATE_PCT:
            # Only the daemons that waited are the subject: one that got its core is
            # measured, and "the daemons" would say it had not.
            who = list(dict.fromkeys(row.process for row in waited))
            both = len(who) > 1
            head = (f"{'the daemons' if not missing and who == names else ' and '.join(who)}"
                    f" did NOT have a core to {'themselves' if both else 'itself'} {count}")
            peak = f"{worst.process + ' ' if both else ''}waited {_peak(worst)}"
            line, left = _fit_ranked(head, [(0, "", peak), psi_clause, rt_clause, *tails])
            return line, "contended", left
        head = (f"{worst.process} waited for a core {count} while CPU pressure stayed "
                f"under {_PSI_GATE_PCT:g}%")
        line, left = _fit_ranked(head, [(0, "", _peak(worst)), psi_clause, rt_clause,
                                        *tails])
        return line, "disagree", left
    worst = max(measured, key=lambda row: row.waited_ms_per_s)
    peak = (0, "", f"{worst.process + ' ' if plural else ''}waited {_peak(worst)}")
    loud = psi is not None and psi >= _PSI_LOUD_PCT
    if loud:
        head = (f"{psi_text} says something waited for a core, while {subject} got "
                f"one in {span}")
        line, left = _fit_ranked(head, [peak, rt_clause, *tails])
        return line, "unsettled", left
    if realtime:
        head = (f"{rt_text}, while {subject} got a core whenever "
                f"{'they' if plural else 'it'} wanted one in {span}")
        line, left = _fit_ranked(head, [peak, psi_clause, *tails])
        return line, "unsettled", left
    head = (f"{subject} got a core whenever {'they' if plural else 'it'} wanted one "
            f"in {span}")
    line, left = _fit_ranked(head, [peak, psi_clause, rt_clause, *tails])
    return line, "quiet", left


def _fit_ranked(head: str, clauses: Sequence[Tuple[int, str, str]]
                ) -> Tuple[str, List[str]]:
    """``head`` and its ``(rank, separator, text)`` clauses in a line that fits
    ``HEADLINE_BYTES``, and — as one line of its own — whatever was left out.

    Unlike ``_fit_clauses`` it drops by rank, highest first and the later of two equal
    ones, not from the end: the daemon that was not measured is named last on the line and
    is worth more than the pressure figure before it. The first kept clause follows the
    head after a colon, whatever separator it was given.
    """
    def joined(parts: Sequence[Tuple[int, str, str]]) -> str:
        return head + "".join((": " if index == 0 else sep) + text
                              for index, (_, sep, text) in enumerate(parts))

    kept = list(clauses)
    while kept and len(joined(kept).encode("utf-8")) > HEADLINE_BYTES:
        kept.remove(max(reversed(kept), key=lambda clause: clause[0]))
    left = [clause[2] for clause in clauses if clause not in kept]
    return joined(kept), (["and: " + "; ".join(left)] if left else [])


def _peak(row: _Wait) -> str:
    """A daemon's worst window as the share of wall time it spent waiting in it."""
    share = row.waited_ms_per_s / 10.0
    return (f"up to {share:.1f}% of wall time" if share >= 0.1
            else "under 0.1% of wall time")


def _unmeasured(process: str, rows: List[_Wait]) -> str:
    """Why a daemon of the incident is missing from the headline's numbers, in a clause.

    No seconds in it: the line it goes on has already said how long was watched.
    """
    kinds = {row.kind for row in rows if row.process == process}
    if kinds == {"absent"}:
        return f"no {process} process"
    if kinds == {"silent"}:
        return f"{process} did not run"
    if kinds == {"unreadable"}:
        return f"{process} unreadable"
    return f"{process} not measured"


def _ms(value: float) -> str:
    return f"{value:.2f}" if value < 1.0 else f"{value:.1f}"


def _online_cores(c: ToolContext) -> Optional[Set[int]]:
    """Which cores the station has, off its own ``/proc/stat``: one ``cpuN`` line each.

    Not ``os.cpu_count()``: the process reducing the answer is not always running on the
    station being measured, and a load of 6 is idle on 64 cores and a queue on 4.
    """
    stat = c.host.read("/proc/stat")
    if not stat:
        return None
    found = {int(match.group(1)) for match in
             (re.match(r"cpu(\d+)\s", line) for line in stat.splitlines()) if match}
    return found or None


def _cpu_count(c: ToolContext) -> Optional[int]:
    """How many cores the load figures are shared between."""
    return len(_online_cores(c) or ()) or None


def _loadavg_line(c: ToolContext, loadavg: str) -> str:
    fields = loadavg.split()
    if len(fields) < 4:
        return f"load average: {loadavg.strip()}"
    cores = _cpu_count(c)
    runnable, _, total = fields[3].partition("/")
    line = (f"load average {fields[0]} / {fields[1]} / {fields[2]} over 1, 5 and 15 min, "
            f"{runnable} of {total} tasks runnable now")
    if cores:
        line += f", on {_plural(cores, 'core')}"
    return line


def _pressure(c: ToolContext) -> Tuple[str, Optional[float], str]:
    """The kernel's own account of time lost to waiting for a CPU: a line, ``some avg10``
    as a number, and the few words the headline carries.

    PSI is the measurement this tool exists for: ``some`` is the share of wall time in
    which at least one runnable task was waiting for a core, which is contention stated as
    a percentage rather than inferred from a load figure. Absent on a kernel built without
    it, and that absence is worth a sentence — a reader must not take a missing line for a
    zero.
    """
    raw = c.host.read("/proc/pressure/cpu")
    if not raw:
        return ("this kernel does not account CPU pressure (no /proc/pressure/cpu), so "
                "how much time was lost waiting for a core is not known",
                None, "PSI unavailable")
    for line in raw.splitlines():
        if line.startswith("some"):
            values = dict(pair.split("=", 1) for pair in line.split()[1:]
                          if "=" in pair)
            try:
                avg10: Optional[float] = float(values.get("avg10", ""))
            except ValueError:
                avg10 = None
            return (f"CPU pressure (share of time something runnable was waiting for a "
                    f"core): {values.get('avg10', '?')}% over the last 10 s, "
                    f"{values.get('avg60', '?')}% over 60 s, "
                    f"{values.get('avg300', '?')}% over 300 s",
                    avg10, (f"PSI avg10 {values['avg10']}%" if avg10 is not None
                            else "PSI unreadable"))
    return f"CPU pressure: {raw.strip()[:120]}", None, "PSI unreadable"


def _runqueue_waits(c: ToolContext, pids: Sequence[Tuple[str, str]],
                    absent: Sequence[str] = ()
                    ) -> Tuple[List[str], List[_Wait], float]:
    """Per daemon: how long it waited for a core in each of ``_LOAD_WINDOWS`` windows of
    ``_LOAD_SAMPLE_S``, and over all of them; and how many seconds that was.

    ``/proc/<pid>/schedstat`` gives nanoseconds ON a core, nanoseconds waiting FOR one,
    and timeslices, all cumulative — so this reads them at every window's edge and reports
    the differences. A daemon of the incident that is not in the process table gets a line
    saying so rather than being left out: the reader is counting daemons. For the same
    reason the block is ranked and capped rather than truncated from the end — a pid that
    waited comes before one that ran, which comes before one whose counters did not move,
    and what is left out is counted by kind in a closing line.

    A window is WAITING only when its wait clears both bars: ``_WAIT_FLOOR_MS_PER_S`` as a
    rate and ``_WAIT_SHARE_LOUD`` of the time it wanted to run; a daemon waited when any of
    its windows did, because a load that comes and goes is what the windows are for and a
    rate over all of them dilutes it. A window is as long as the station's own clock says
    where that moved — a sampler slowed by the very load it measures must not inflate the
    rate it reports — and never shorter than the wait asked for.
    """
    reads = [{pid: _schedstat(c, pid) for _, pid in pids}]
    stamps = [c.host.uptime_s()]
    for _ in range(_LOAD_WINDOWS if pids else 0):
        c.host.sleep(_LOAD_SAMPLE_S)
        reads.append({pid: _schedstat(c, pid) for _, pid in pids})
        stamps.append(c.host.uptime_s())
    lengths = [max(_LOAD_SAMPLE_S, later - earlier)
               for earlier, later in zip(stamps, stamps[1:])]
    span_s = sum(lengths) or _LOAD_SAMPLE_S * _LOAD_WINDOWS

    # (rank, line, sample): the rank orders the block, the sample's kind names what a
    # dropped line would have said. Both come from _DROPPED_KIND's own order.
    ranks = {kind: rank for rank, kind in enumerate(("waited", *_DROPPED_KIND))}
    rows: List[Tuple[int, str, _Wait]] = [
        (ranks["absent"], f"{process}: no process of this name is in the process table, "
                          f"so its scheduling was not measured",
         _Wait(process, "", "absent", 0.0)) for process in absent]
    for process, pid in pids:
        where = _cpu_and_policy(c, pid)
        # (ran s, waited s, window s) for every window with a reading at both edges: a
        # daemon that restarted mid-sample is measured over the windows it was there for.
        windows = [(max(0.0, (after[0] - before[0]) / 1e9),
                    max(0.0, (after[1] - before[1]) / 1e9), length)
                   for earlier, later, length in zip(reads, reads[1:], lengths)
                   for before, after in [(earlier.get(pid), later.get(pid))]
                   if before and after]
        if not windows:
            rows.append((ranks["unreadable"],
                         f"{process} (pid {pid}): the kernel's scheduling counters could "
                         f"not be read", _Wait(process, pid, "unreadable", 0.0)))
            continue
        ran_s = sum(window[0] for window in windows)
        waited_s = sum(window[1] for window in windows)
        seen_s = sum(window[2] for window in windows)
        wanted = ran_s + waited_s
        if wanted <= 0.0:
            # Neither counter moved. On a real station that is a daemon which neither ran
            # nor queued — worth its own sentence, because reporting it as "0% waiting"
            # reads as a daemon that got everything it asked for. The core it last ran on
            # stays in the line: which core the contention is on is the half of this
            # question a single sample can still answer.
            rows.append((ranks["silent"],
                         f"{process} (pid {pid}): the kernel's scheduling counters did "
                         f"not move at all in {seen_s:.0f} s, so this sample says nothing "
                         f"about whether it could have run"
                         + (f"; {where}" if where else ""),
                         _Wait(process, pid, "silent", 0.0, 0, len(windows))))
            continue
        loud = [window for window in windows if _waiting(*window)]
        worst = max(window[1] * 1e3 / window[2] for window in windows)
        share, rate = waited_s / wanted, waited_s * 1e3 / seen_s
        kind = "waited" if loud else "served"
        # The worst window only where it says more than the average does: a wait that
        # came and went is diluted by the windows it was not in.
        rows.append(
            (ranks[kind],
             f"{process} (pid {pid}) in {seen_s:.0f} s: {ran_s * 1e3:.1f} ms on a core, "
             f"{waited_s * 1e3:.1f} ms waiting for one ({_ms(rate)} ms/s) — "
             f"{share * 100:.1f}% of the time it wanted to run"
             + (f" — WAITING, not idle, in {len(loud)} of {len(windows)} windows"
                + (f", the worst {_ms(worst)} ms/s" if worst >= 1.25 * rate else "")
                if loud else "")
             + (f"; {where}" if where else ""),
             _Wait(process, pid, kind, worst, len(loud), len(windows))))

    rows.sort(key=lambda row: row[0])                    # stable: scope order within a rank
    lines = [row[1] for row in rows[:_DAEMON_LINES_KEPT]]
    left = rows[_DAEMON_LINES_KEPT:]
    if left:
        said = {"waited": "that WAITED for a core", **_DROPPED_KIND}
        counted = {kind: sum(1 for row in left if row[2].kind == kind) for kind in said}
        lines.append(f"and {_plural(len(left), 'further pid')} of these daemons: "
                     + ", ".join(f"{count} {said[kind]}"
                                 for kind, count in counted.items() if count))
    return lines, [row[2] for row in rows], span_s


def _waiting(ran_s: float, waited_s: float, length_s: float) -> bool:
    """Whether one window's wait clears both bars — the share and the absolute floor."""
    wanted = ran_s + waited_s
    return (wanted > 0.0 and waited_s / wanted >= _WAIT_SHARE_LOUD
            and waited_s * 1e3 / length_s >= _WAIT_FLOOR_MS_PER_S)


def _schedstat(c: ToolContext, pid: str) -> Optional[Tuple[float, float]]:
    raw = c.host.read(f"/proc/{pid}/schedstat")
    if not raw:
        return None
    fields = raw.split()
    if len(fields) < 2:
        return None
    try:
        return float(fields[0]), float(fields[1])
    except ValueError:
        return None


def _cpu_and_policy(c: ToolContext, pid: str) -> str:
    """Which core this daemon last ran on, and at what scheduling priority.

    The core matters because contention is per-core: a real-time task on core 5 is
    invisible to a daemon on core 3 and fatal to one pinned beside it.
    """
    fields = _stat_fields(c, pid)
    # Counted from field 3 (state), which is fields[0] here: processor is field 39,
    # rt_priority 40, policy 41.
    if len(fields) < 39:
        return ""
    processor, rt_priority, policy = fields[36], fields[37], fields[38]
    where = f"last ran on core {processor}"
    if rt_priority.isdigit() and int(rt_priority) > 0:
        where += f" at real-time priority {rt_priority}"
    elif policy == "0":
        where += " at ordinary priority"
    return where


def _competing(table: List[_Proc], table_error: str, cores: Optional[Set[int]],
               daemons: Set[str], own: Set[str], *, names: Sequence[str] = (),
               once: Set[str] = frozenset(), by_last_core: Sequence[str] = ()
               ) -> Tuple[str, List[str], int, List[str]]:
    """What else wanted a core the daemons may use, by name and policy — never by command
    line: the line naming them, a line for the ones elsewhere, how many are real-time on
    the daemons' cores, and a line saying what was left out and why.

    A real-time process is called out whatever its share, because the share is not the
    point: SCHED_FIFO runs until it yields and a fair-share daemon on the same core waits
    for it however small its average looks over a minute. It counts only where the daemons
    can run — contention is per core, and a task pinned elsewhere cannot delay them. Kernel
    threads are not competitors in this sense (every station has ``migration/N`` at FIFO
    99), nor is the measurement itself, nor is another process of a daemon's own name.

    ``once`` is the pids only one of the two reads of the table saw, and says so beside
    them: a load that comes and goes is present at one read and gone at the other, and
    that is a fact about it a reader should have. ``by_last_core`` is the daemons counted
    by the core they last ran on rather than by where they may run (``_daemon_cores``).
    """
    if table_error:
        return (f"which other processes were competing for a core is not known: the "
                f"process table could not be read ({table_error})", [], 0, [])
    kernel = [row for row in table if _kernel_thread(row)]
    here: List[str] = []
    away: List[str] = []
    realtime = 0
    for row in table:
        if (row.pid in daemons or row.pid in own or _kernel_thread(row)
                or any(_named(row.comm, name) for name in names)):
            continue
        rt = _realtime(row)
        if row.pcpu < 5.0 and not rt:
            continue
        note = (f" at {_REALTIME_POLICIES.get(row.policy, 'real-time')} priority "
                f"{row.rtprio}" if rt else "")
        said = (f"{row.comm} {row.pcpu:.0f}% on core {row.psr}{note}"
                + (" (in one of two reads)" if row.pid in once else ""))
        if cores is None or (row.psr.isdigit() and int(row.psr) in cores):
            realtime += 1 if rt else 0
            here.append(said)
        else:
            away.append(said)
    where = f"the daemons' cores ({_cpu_ranges(cores)})" if cores else "any core"
    if not here:
        line = (f"nothing else was using 5% of a CPU or running at real-time priority on "
                f"{where}")
    else:
        lead = ("processes competing for a core" if not realtime else
                "processes competing for a core, one of them at REAL-TIME priority, which "
                "runs until it yields")
        line = f"{lead}: " + ", ".join(here[:6]) + (
            f", and {len(here) - 6} more" if len(here) > 6 else "")
    other = ("on cores the daemons were not on" if by_last_core
             else "on cores the daemons may not use")
    elsewhere = ([f"{other}, so not counted: "
                  + ", ".join(away[:4]) + (f", and {len(away) - 4} more"
                                           if len(away) > 4 else "")] if away else [])
    busiest = max(kernel, key=lambda row: row.pcpu, default=None)
    uncounted = [f"not counted as competitors: {_plural(len(kernel), 'kernel thread')} "
                 f"(every station has some at real-time priority) and this measurement's "
                 + ("own process" if len(own) == 1 else f"own {len(own)} processes")
                 + (f"; the busiest kernel thread is {busiest.comm} {busiest.pcpu:.0f}% on "
                    f"core {busiest.psr}" if busiest and busiest.pcpu >= 5.0 else "")
                 + ("; allowed on every core, so counted by the core it last ran on: "
                    + ", ".join(by_last_core) if by_last_core else "")]
    return line, elsewhere, realtime, uncounted


def _merge_tables(first: List[_Proc], second: List[_Proc]
                  ) -> Tuple[List[_Proc], Set[str]]:
    """Both reads of the process table as one — each pid once, at the busier of its two
    rows, busiest first — and the pids only one of the reads saw.

    A second read that failed is no second read: nothing is then "in one of two".
    """
    if not second:
        return first, set()
    merged: Dict[str, _Proc] = {}
    for row in (*first, *second):
        held = merged.get(row.pid)
        if held is None or row.pcpu > held.pcpu:
            merged[row.pid] = row
    both = {row.pid for row in first} & {row.pid for row in second}
    return (sorted(merged.values(), key=lambda row: -row.pcpu),
            set(merged) - both)


def _process_table(c: ToolContext) -> Tuple[List[_Proc], str]:
    """Every process on the station, busiest first — or why the table could not be read.

    A failed read is returned as a reason, never as an empty table: an empty table is a
    station with no daemons and no competitors, which is the one conclusion a failed
    ``ps`` must not produce.
    """
    listing = c.host.run(list(_PS_ARGV), min(c.budget_s / 4, 5.0))
    if listing.timed_out:
        return [], "ps did not finish"
    if listing.returncode != 0:
        return [], f"ps rc {listing.returncode}"
    rows: List[_Proc] = []
    for line in listing.stdout.splitlines():
        fields = line.split(None, 6)
        if len(fields) < 7 or not fields[0].isdigit():
            continue
        try:
            busy = float(fields[2])
        except ValueError:
            continue
        rows.append(_Proc(fields[0], fields[1], busy, fields[3], fields[4], fields[5],
                          fields[6].strip()))
    return (rows, "") if rows else ([], "ps printed no row it could parse")


def _named(comm: str, process: str) -> bool:
    """Whether a process table name is this daemon's: the kernel keeps 15 characters."""
    return comm == process or comm == process[:15]


def _kernel_thread(row: _Proc) -> bool:
    """kthreadd (pid 2) and its children, or a name printed in brackets."""
    return (row.pid == "2" or row.ppid == "2"
            or (row.comm.startswith("[") and row.comm.endswith("]")))


def _realtime(row: _Proc) -> bool:
    return row.policy in _REALTIME_POLICIES or (row.rtprio.isdigit()
                                                and int(row.rtprio) > 0)


def _policy_name(row: _Proc) -> str:
    name = _POLICY_NAMES.get(row.policy, f"policy {row.policy}")
    return (f"{name} priority {row.rtprio}" if row.rtprio.isdigit() and int(row.rtprio)
            else name)


def _own_pids(c: ToolContext, table: List[_Proc]) -> Set[str]:
    """This measurement's own processes: the one asking, and what it started to ask.

    Found off ``/proc/self`` rather than off a name. The name is ``python3``, and so is
    half of what a station runs, a load generator included; and the ``ps`` that produced
    the table is in it, often near the top, because a process a few milliseconds old has
    spent most of its life on a CPU.
    """
    stat = c.host.read("/proc/self/stat") or ""
    me = stat.split(" ", 1)[0]
    if not me.isdigit():
        return {row.pid for row in table if row.comm == _PS_ARGV[0]}
    return {me} | {row.pid for row in table if row.ppid == me}


def _daemon_cores(c: ToolContext, daemons: Sequence[Tuple[str, str]]
                  ) -> Tuple[Optional[Set[int]], List[str]]:
    """The cores the daemons can be held off, and which daemons were counted by the core
    they last ran on.

    Off each one's ``Cpus_allowed_list`` — except for a daemon allowed on every core the
    station has. The scheduler moves such a daemon off a core somebody holds, so a task on
    some other core is not in its way, and counting every core for it made every real-time
    task on the station "on their cores": on PTP-GNRd a second, unpinned ptp4l put
    multipathd, idle at SCHED_RR 99 on core 75, into every healthy reading as a competitor
    of two daemons pinned to core 5. For such a daemon the core it last ran on counts, and
    the reading says so. A daemon limited to a SET of cores — housekeeping cores beside
    isolated ones — still counts the whole set: it cannot be moved off it.

    ``None`` when no mask could be read, and the competitor count then covers every core
    and says so rather than guessing which ones matter.
    """
    online = _online_cores(c)
    cores: Set[int] = set()
    by_last: List[str] = []
    for process, pid in daemons:
        allowed: Optional[Set[int]] = None
        for line in (c.host.read(f"/proc/{pid}/status") or "").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                allowed = _cpu_list(line.partition(":")[2])
        if not allowed:
            continue
        last = _last_core(c, pid)
        if online and online <= allowed and last is not None:
            cores.add(last)
            by_last.append(f"{process} pid {pid} (core {last})")
        else:
            cores |= allowed
    return cores or None, by_last


def _last_core(c: ToolContext, pid: str) -> Optional[int]:
    """The core a process last ran on, off ``/proc/<pid>/stat``; ``None`` when unread."""
    fields = _stat_fields(c, pid)
    return int(fields[36]) if len(fields) > 36 and fields[36].isdigit() else None


def _stat_fields(c: ToolContext, pid: str) -> List[str]:
    """``/proc/<pid>/stat`` after the name, so ``fields[0]`` is field 3, the state.

    Split after the LAST parenthesis: the name is in parentheses and may contain spaces
    and parentheses of its own.
    """
    stat = c.host.read(f"/proc/{pid}/stat")
    if not stat:
        return []
    return stat.rpartition(")")[2].split()


def _cpu_list(text: str) -> Optional[Set[int]]:
    """``0-3,8,10-11`` as a set of cores; ``None`` for anything else."""
    cores: Set[int] = set()
    for part in text.strip().split(","):
        low, _, high = part.strip().partition("-")
        if not low.isdigit() or (high and not high.isdigit()):
            return None
        cores.update(range(int(low), int(high or low) + 1))
    return cores or None


def _cpu_ranges(cores: Set[int]) -> str:
    """The inverse of ``_cpu_list``, for a reader."""
    spans: List[List[int]] = []
    for core in sorted(cores):
        if spans and core == spans[-1][1] + 1:
            spans[-1][1] = core
        else:
            spans.append([core, core])
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in spans)


@tool("wire_ptp_capture",
      "listen on one interface for PTP frames for a few seconds and report how many "
      "arrived and how many this host sent, of which message types, at what rate, in "
      "which domain and from which clock, and whether what the master sends is intact: "
      "sequence gaps and reordering per message type, Sync without Follow_Up, "
      "correctionField values, arrival time against the master's origin timestamp, and "
      "how all of it compares with this station's own healthy baseline; the only tool "
      "that can see the master rather than this host",
      {"iface": ArgSpec("iface"),
       "seconds": ArgSpec("seconds", required=False, default=8.0, maximum=10.0),
       # 400 frames is about 5.5 s at a telecom profile's 16 Sync/s (sync, follow-up,
       # delay request and response, 8 announce a second), and what the 256 KiB output
       # cap holds of 128-byte frames printed in hex.
       "packets": ArgSpec("count", required=False, default=400, maximum=2000)},
      max_seconds=14.0)
def _wire_ptp_capture(c: ToolContext) -> ToolResult:
    """A bounded look at the wire, where zero packets is the answer.

    The station's own log can say "no announce arrived". It cannot say whether the
    master stopped transmitting or this host stopped receiving, and every rule that
    depends on the difference abstains until something listens on the port.

    THE FRAMES ARE DECODED HERE, not by tcpdump. Every fact this tool reports beyond
    "something arrived" — message type, domain, source clock identity, which side sent
    it — is read out of the frame, whose layout is fixed by the standard, because the
    printer's is not: the build on this station names no message type and misprints the
    version. Decoding the bytes also produces the one identity that can be compared with
    what the daemon believes, since ``sourcePortIdentity`` on the wire is exactly the
    ``parentPortIdentity`` that ``ptp_management_status`` reports.

    BOTH DIRECTIONS ARE WATCHED, and each frame is attributed to this host or to the
    wire by its source MAC. Inbound alone cannot separate the two faults that matter
    most: a reference that is present while this end asks it nothing (local — the daemon
    is down, or on another port, domain, transport or delay mechanism), and this end
    asking while nothing answers (upstream). The second reading has a trap that has to be
    encoded rather than left to the reader — a slave with no master selected is REQUIRED
    to be silent, so "this host transmitted nothing" is only a local finding when Sync is
    arriving.

    The domain is worth having for its own sake, and per domain rather than as a set. A
    station and a master configured to different domains produce a perfectly busy port
    and a daemon that has never seen an announcement. A domain carrying only Announce is
    a clock advertising itself and not a usable reference, so a domain's presence is not
    the same as a reference in it — which is why what each domain CARRIES is reported.

    A capture that hits its own time bound is COMPLETE, not failed: it measured that
    interval. Reporting the deadline as a TIMEOUT would turn the intended behaviour of
    every quiet capture into an error, and hide the finding. That holds once it was
    LISTENING, which tcpdump announces on stderr before its first frame. One killed at
    its deadline without having said so spent the deadline starting up and watched none
    of it. On the station, while systemd reloaded for 39 s after the m07 revert, both
    captures printed nothing at all, and each read as a port with no PTP on it.

    ZERO FRAMES IS A MEASUREMENT OF THESE SECONDS AND OF NOTHING ELSE, and saying so is
    the whole of the empty branch below. It used to end "Nothing is transmitting PTP onto
    this port, this port is not receiving it, and this host is not asking for it either"
    — three conclusions in the voice of a measurement. On a station whose ptp4l was
    logging a master offset every second, and whose ``ptp_management_status`` in the same
    bundle reported a grandmaster present, an analyst quoted that sentence as proof of "a
    temporary loss of PTP traffic" during an event that had ended before the capture
    began. A quiet port and a capture that did not see the traffic on the port are
    INDISTINGUISHABLE from inside this tool; what separates them is the daemon's own
    output in the same seconds, which is elsewhere in the record. So the empty answer
    states what was watched, how many frames were due at the profile's rates, and where
    the discriminator lives — and it claims nothing about either end of the link.
    """
    iface = c.args["iface"]
    seconds = float(c.args.get("seconds", 8.0))
    packets = int(c.args.get("packets", 400))
    # -e keeps the link-level header, -xx the bytes, and -l flushes per line so that a
    # capture killed at its deadline still leaves behind every frame it printed. Without
    # -l, tcpdump's block buffer dies with it and a healthy port reports fewer frames
    # than arrived — or none. No -Q: both directions, see the docstring. No -p either:
    # the port stays promiscuous, because a NIC filters multicast for a port nothing is
    # bound to, and a capture there would see none of the PTP that is on the wire.
    #
    # The filter covers both transports, tagged or not: see _PTP_FILTER.
    asked = min(seconds, c.budget_s)
    result = c.host.run(
        ["tcpdump", "-i", iface, "-nn", "-e", "-xx", "-l", "-c", str(packets),
         "-s", "128", *_PTP_FILTER],
        asked)

    frames = _ptp_frames(result.stdout)
    if not frames:
        if (result.timed_out and not result.stdout.strip()
                and "listening on" not in result.stderr):
            return ToolResult(EvidenceStatus.TIMEOUT,
                              f"tcpdump on {iface} never started listening in the "
                              f"{asked:.0f} s it had, so no second of this port was "
                              f"watched\n"
                              f"It printed no frame, and never the line tcpdump prints "
                              f"once it is listening: its zero frames are not the port's.",
                              detail=result.stderr)
        # A deadline is how a quiet capture ends, whatever status the host gave it.
        if (not result.timed_out and result.returncode not in (0, 124)
                and "packets captured" not in result.stderr):
            return ToolResult(EvidenceStatus.ERROR,
                              f"tcpdump on {iface} failed (rc {result.returncode}), so what "
                              f"crossed the port is unread\n"
                              f"{result.stderr.strip()[:200]}",
                              detail=result.stdout + result.stderr)
        # Frames that tcpdump caught and this could not decode are not a quiet port: the
        # filter admits only PTP, so each one is PTP this failed to read — an undecodable
        # snapshot, an encapsulation it does not know — and "none crossed" would be false.
        caught = max(sum(1 for line in result.stdout.splitlines() if _FRAME.match(line)),
                     _packets_captured(result.stderr))
        if caught:
            return ToolResult(EvidenceStatus.ERROR,
                              f"tcpdump caught {_plural(caught, 'frame')} on {iface} and "
                              f"none decoded as PTP, so what crossed the port is unread\n"
                              f"{result.stderr.strip()[:200]}",
                              detail=result.stdout + result.stderr)
        window, watched = _watched(asked, result)
        return ToolResult(
            EvidenceStatus.EMPTY,
            # THE FIRST LINE CARRIES THE LIMIT, and it is kept short on purpose. A
            # bundle over its budget shortens every summary to 320 bytes by dropping
            # whole lines, so a one-line answer of 330 bytes disappears completely and a
            # two-line one loses its second half. Whatever is left is what gets quoted,
            # so what is left has to be the measurement AND what it does not establish.
            f"no PTP frame crossed {iface} in {window}, which does not say which end "
            f"went quiet\n"
            f"That measures those seconds and nothing else: either direction, both "
            f"transports (layer 2 and UDP 319/320), tagged or not."
            f"{_frames_due(watched, c)}\n"
            f"A port with no PTP on it and a capture that did not see the PTP on it read "
            f"the same here; what separates them is elsewhere in this record — a daemon "
            f"still printing a master offset, or a grandmaster still reported present, "
            f"in these same seconds means the frames were flowing and this capture "
            f"missed them.",
            detail=result.stdout + result.stderr)

    mac = _iface_mac(c, iface)
    ours = [f for f in frames if mac is not None and f.mac == mac]
    theirs = [f for f in frames if not (mac is not None and f.mac == mac)]
    arriving, sent = _by_kind(theirs), _by_kind(ours)
    span = _span_s(frames)

    # The domain comparison leads, when there is a configured domain to compare with: see
    # _domain_verdict. The counts that follow qualify it, and the verdict carries the
    # window so that losing them to a budget cannot turn it into a claim about the link.
    by_domain = _by_domain(theirs)
    verdict = _domain_verdict(by_domain, c, span)
    parts = [verdict] if verdict else []
    parts.append(f"{len(frames)} PTP frames on {iface} over {span:.1f} s of listening "
                 f"(limit {seconds:.0f} s, {packets} frames), PTP version "
                 f"{'/'.join(sorted({f.version for f in frames}))}")
    # What the master sends, read for damage rather than counted. Second in the summary
    # because a bundle over its budget keeps a summary's first lines: in the 2026-10-05
    # sweep a corrupted correctionField, dropped Sync and Follow_Up, reordering and a
    # 100 ms delay all reached the analyst only as "no Announce", and the one on the
    # correctionField was blamed on this host's NIC.
    stats = _integrity(theirs, ours)
    baseline_name = f"wire_baseline_{iface}.json"
    baseline = _load_baseline(c, baseline_name)
    problems = _problems(stats, c)
    drift = _against_baseline(stats, baseline, span) if baseline else []
    parts.append(_integrity_line(problems, drift, baseline, c))
    parts.append("arriving: " + (", ".join(
        f"{k} {v}{_rate(v, span, k, c)}" for k, v in sorted(arriving.items()))
        or "nothing — every frame captured was sent by this host"))
    if mac is None:
        parts.append("which side sent each frame is NOT known: this interface's own MAC "
                     "could not be read, so the counts above may include this host's own "
                     "transmissions")
    elif sent:
        parts.append("sent by this host: " + ", ".join(
            f"{k} {v}{_rate(v, span, k, c)}" for k, v in sorted(sent.items())))
    else:
        parts.append("sent by this host: nothing")
    parts.extend(_stats_lines(stats))
    parts.extend(_domain_lines(by_domain, c))
    talkers = _by_source(theirs)
    if talkers:
        parts.append("from: " + ", ".join(f"{who} ({n})"
                                         for who, n in sorted(talkers.items())[:4])
                     + (f" and {len(talkers) - 4} more" if len(talkers) > 4 else ""))
    parts.extend(_wire_notes(theirs, arriving, sent, mac is not None))
    kept = ""
    if c.incident_open is False and not problems and _healthy(stats, arriving, c):
        # Only a call made with no incident open may say what normal looks like, and only
        # a capture that looks normal by its own measures: a baseline taken during a
        # fault would make the fault the thing every later capture is compared with.
        record = _baseline_record(stats, arriving, span, iface, c)
        kept = ("\nhealthy baseline recorded" if c.host.state_write(
            baseline_name, json.dumps(record, sort_keys=True))
            else "\nhealthy baseline NOT recorded: this tool server keeps no state")
    detail = (result.stdout + "\n# integrity\n" + json.dumps(stats, sort_keys=True, indent=1)
              + (f"\n# baseline\n{json.dumps(baseline, sort_keys=True, indent=1)}"
                 if baseline else "\n# baseline\nnone"))
    return ToolResult(EvidenceStatus.OK, "\n".join(parts) + kept,
                      detail=detail, raw_bytes=len(result.stdout))


def _packets_captured(stderr: str) -> int:
    """tcpdump's own count at exit, "N packets captured", or 0 when it printed none."""
    match = re.search(r"(\d+) packets? captured", stderr)
    return int(match.group(1)) if match else 0


def _by_kind(frames: List["_Frame"]) -> Dict[str, int]:
    counted: Dict[str, int] = {}
    for frame in frames:
        counted[frame.kind] = counted.get(frame.kind, 0) + 1
    return counted


def _by_source(frames: List["_Frame"]) -> Dict[str, int]:
    counted: Dict[str, int] = {}
    for frame in frames:
        counted[frame.source] = counted.get(frame.source, 0) + 1
    return counted


def _iface_mac(c: ToolContext, iface: str) -> Optional[str]:
    """This port's own MAC, as twelve hex digits, or ``None``.

    ``None`` is a real answer and is reported as one: attributing a frame to the wrong
    side would turn "we are not asking" into "nobody is answering", which are opposite
    conclusions about opposite ends of the link.
    """
    raw = (c.host.read(f"/sys/class/net/{iface}/address") or "").strip().lower()
    hexed = raw.replace(":", "")
    if len(hexed) != 12 or any(ch not in "0123456789abcdef" for ch in hexed):
        return None
    return hexed


def _wire_notes(theirs: List["_Frame"], arriving: Dict[str, int],
                sent: Dict[str, int], attributed: bool) -> List[str]:
    """The readings that follow from the counts, including the two that oppose each other.

    Written out here rather than left to whoever reads the summary because each of these
    was a wrong conclusion this project actually produced: an absent Announce read as a
    dead master when the local daemon was not listening, a second announcing clock read
    as a healthy master, and unanswered requests read as a local fault.
    """
    notes: List[str] = []
    masters = sorted({f.source for f in theirs if f.kind == "announce"})
    if len(masters) > 1:
        notes.append(f"{len(masters)} clocks announce here ({', '.join(masters[:3])}): "
                     f"they contend in the BMCA and this station follows whichever wins, "
                     f"so a change of master needs no local fault.")
    if "announce" not in arriving and theirs:
        notes.append("No Announce arrived: something transmits PTP here, but nothing "
                     "advertises itself as a master to this station.")
    if "sync" not in arriving and theirs:
        notes.append("No Sync arrived: PTP is present and no timestamps are being "
                     "distributed to this station, which points upstream.")
    if not attributed:
        return notes[:3]
    asked = sent.get("delay_req", 0) + sent.get("pdelay_req", 0)
    answered = arriving.get("delay_resp", 0) + arriving.get("pdelay_resp", 0)
    if "sync" in arriving and not asked:
        notes.append("Sync arrives and this host sent no Delay_Req: a reference is here "
                     "and this end asks it nothing, so the fault is at THIS end — but not "
                     "which setting: a stopped daemon and a wrong port, domain, transport "
                     "or delay mechanism all look like this.")
    elif asked and not answered:
        notes.append(f"This host sent {asked} delay request(s), none answered: the path "
                     f"delay cannot settle. One or two is inconclusive — a request sent "
                     f"just before the capture ended may be answered after it.")
    elif not asked and "sync" not in arriving:
        notes.append("This host transmitted nothing, which is required of a slave with no "
                     "master selected; on its own that is not a local fault.")
    return notes[:3]


#: Above this, a correctionField is not a residence time: a transparent clock adds
#: nanoseconds to microseconds, so a value at a tenth of a millisecond is a damaged or
#: misconfigured field, not a path.
CORRECTION_SUSPECT_NS = 100_000.0

#: Within one capture, the arrival of a Sync against its master's origin timestamp should
#: move by no more than host timestamp jitter; more than this is the path changing while
#: the capture watched.
TRANSIT_SPREAD_SUSPECT_MS = 5.0

#: Against the healthy baseline: how far arrival − origin may move, and how far a
#: message rate may stray, before it is said.
TRANSIT_SHIFT_MS = 1.0
RATE_TOLERANCE = 0.25

_SEQUENCED = ("sync", "follow_up", "announce", "delay_resp")


def _median(values: Sequence[float]) -> Optional[float]:
    ordered = sorted(values)
    if not ordered:
        return None
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _pctl(values: Sequence[float], q: float) -> Optional[float]:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))]


def _fmt_ns(ns: float) -> str:
    """A duration in nanoseconds, in the unit a reader would use for it."""
    a = abs(ns)
    if a < 1e3:
        return f"{ns:.0f} ns"
    if a < 1e6:
        return f"{ns / 1e3:.1f} µs"
    if a < 1e9:
        return f"{ns / 1e6:.1f} ms"
    return f"{ns / 1e9:.3g} s"


def _master_of(theirs: List["_Frame"]) -> Optional[str]:
    """The clock most of the arriving Sync and Announce came from."""
    counted: Dict[str, int] = {}
    for frame in theirs:
        if frame.kind in ("sync", "announce", "follow_up"):
            counted[frame.source] = counted.get(frame.source, 0) + 1
    return max(counted, key=counted.get) if counted else None


def _sequence(frames: List["_Frame"]) -> Dict[str, Any]:
    """Gaps, reordering and repeats in one stream's sequenceIds, in arrival order.

    Missing is measured against the RANGE the stream covered, not by summing forward
    steps: a reordered frame is a backward step and then a forward jump of two, which a
    step count reads as a loss that did not happen.
    """
    seqs = [f.seq for f in frames if f.seq is not None]
    if not seqs:
        return {"n": 0}
    unwrapped, backwards = [seqs[0]], 0
    for prev, cur in zip(seqs, seqs[1:]):
        step = (cur - prev) & 0xFFFF
        if step >= 0x8000:
            step -= 0x10000
            backwards += 1
        unwrapped.append(unwrapped[-1] + step)
    unique = set(unwrapped)
    return {"n": len(seqs), "missing": (max(unique) - min(unique) + 1) - len(unique),
            "out_of_order": backwards, "duplicates": len(seqs) - len(unique)}


def _intervals(frames: List["_Frame"]) -> Dict[str, Any]:
    stamps = [f.at_s for f in frames if f.at_s is not None]
    gaps = [(b - a) * 1000.0 for a, b in zip(stamps, stamps[1:]) if b >= a]
    logs = [f.log_interval for f in frames if f.log_interval is not None
            and -10 <= f.log_interval <= 10]
    expected = (2.0 ** _median(logs) * 1000.0) if logs else None
    out: Dict[str, Any] = {"median_ms": _median(gaps), "longest_ms": max(gaps, default=None),
                           "expected_ms": expected}
    if expected and gaps:
        out["late"] = sum(1 for g in gaps if g > 1.5 * expected)
    return out


def _integrity(theirs: List["_Frame"], ours: List["_Frame"]) -> Dict[str, Any]:
    """What the master's frames say about themselves, beyond that they arrived.

    Every number here is read from fields the standard fixes: sequenceIds per message
    type (loss, reordering, repeats), Sync and Follow_Up paired by sequenceId,
    correctionField, the delay requests this host sent against the responses addressed to
    it, and the arrival of each Sync against the origin timestamp its master put on it.
    The last one is on the host's software capture clock against the master's timescale,
    so its absolute value is not a path delay; what is meaningful is how it moves — within
    the capture, and against the same station's healthy baseline.
    """
    master = _master_of(theirs)
    from_master = [f for f in theirs if master is None or f.source == master]
    out: Dict[str, Any] = {"master": master, "per_kind": {}}
    for kind in _SEQUENCED:
        stream = [f for f in from_master if f.kind == kind]
        if stream:
            out["per_kind"][kind] = {**_sequence(stream), **_intervals(stream)}

    syncs = [f for f in from_master if f.kind == "sync"]
    follows = {f.seq: f for f in from_master if f.kind == "follow_up" and f.seq is not None}
    two_step = [f for f in syncs if f.two_step]
    if two_step:
        # The last Sync's Follow_Up may arrive after the capture ended, and the first
        # Follow_Up's Sync before it began; neither is a lost message.
        checked = [f for f in two_step[:-1] if f.seq is not None]
        sync_seqs = {f.seq for f in syncs}
        orphans = [s for s in sorted(follows) if s not in sync_seqs]
        out["pairing"] = {"two_step_syncs": len(two_step),
                          "sync_without_follow_up": sum(1 for f in checked
                                                        if f.seq not in follows),
                          "follow_up_without_sync": max(0, len(orphans) - 1)}

    corrected = [f.corr_ns for f in from_master
                 if f.kind in ("sync", "follow_up", "delay_resp") and f.corr_ns is not None]
    if corrected:
        absolute = [abs(v) for v in corrected]
        out["correction_ns"] = {"of": len(corrected),
                                "nonzero": sum(1 for v in absolute if v >= 1.0),
                                "max_abs": max(absolute), "median_abs": _median(absolute)}

    transit: List[float] = []
    for sync in syncs:
        origin = (follows[sync.seq].origin_s if sync.two_step and sync.seq in follows
                  else sync.origin_s if not sync.two_step else None)
        if origin is None or sync.at_s is None:
            continue
        diff = (sync.at_s - origin % 86400.0 + 43200.0) % 86400.0 - 43200.0
        transit.append((diff - round(diff)) * 1000.0)   # the whole seconds are TAI − UTC
    if transit:
        out["transit_ms"] = {"n": len(transit), "median": _median(transit),
                             "spread": (_pctl(transit, 0.95) or 0) - (_pctl(transit, 0.05) or 0)}

    asked = {f.seq for f in ours if f.kind == "delay_req" and f.seq is not None}
    if asked:
        mine = {f.source for f in ours if f.kind == "delay_req"}
        answered = {f.seq for f in from_master if f.kind == "delay_resp"
                    and (f.requester is None or f.requester in mine)}
        # The last request may be answered after the capture ended.
        out["delay_req"] = {"sent": len(asked),
                            "answered": len(asked & answered),
                            "unanswered": max(0, len(asked - answered) - 1)}

    classes = [f.gm_class for f in from_master if f.kind == "announce" and f.gm_class is not None]
    if classes:
        out["gm_class"] = max(set(classes), key=classes.count)
    return out


def _problems(stats: Dict[str, Any], c: ToolContext) -> List[str]:
    """What is wrong with the master's frames by their own measures, worst first."""
    found: List[str] = []
    corr = stats.get("correction_ns")
    if corr and corr["max_abs"] >= CORRECTION_SUSPECT_NS:
        found.append(f"correctionField up to {_fmt_ns(corr['max_abs'])} on "
                     f"{corr['nonzero']} of {corr['of']} of the master's frames, where a "
                     f"transparent clock adds ns to µs: the timing the master sends is "
                     f"damaged, not this host's clock")
    for kind, k in stats.get("per_kind", {}).items():
        if k.get("missing"):
            found.append(f"{k['missing']} of {k['n'] + k['missing']} {kind} missing by "
                         f"sequenceId")
        if k.get("out_of_order"):
            found.append(f"{k['out_of_order']} {kind} out of order")
        if k.get("duplicates"):
            found.append(f"{k['duplicates']} {kind} repeated")
    pairing = stats.get("pairing") or {}
    if pairing.get("sync_without_follow_up"):
        found.append(f"{pairing['sync_without_follow_up']} two-step Sync without its "
                     f"Follow_Up")
    if pairing.get("follow_up_without_sync"):
        found.append(f"{pairing['follow_up_without_sync']} Follow_Up without its Sync")
    transit = stats.get("transit_ms")
    if transit and transit["n"] >= 4 and transit["spread"] > TRANSIT_SPREAD_SUSPECT_MS:
        found.append(f"Sync arrival against origin moved {transit['spread']:.1f} ms within "
                     f"the capture: the path delay changed while it watched")
    for kind in ("sync", "announce"):
        k = stats.get("per_kind", {}).get(kind) or {}
        if k.get("expected_ms") and k.get("longest_ms") and \
                k["longest_ms"] > 3 * k["expected_ms"]:
            found.append(f"longest {kind} gap {k['longest_ms']:.0f} ms against an interval "
                         f"of {k['expected_ms']:.1f} ms")
    req = stats.get("delay_req")
    if req and req["unanswered"]:
        found.append(f"{req['unanswered']} of {req['sent']} delay requests unanswered")
    return found


def _load_baseline(c: ToolContext, name: str) -> Optional[Dict[str, Any]]:
    raw = c.host.state_read(name)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("version") == 1 else None


def _against_baseline(stats: Dict[str, Any], base: Dict[str, Any],
                      span_s: float) -> List[str]:
    """What moved since the station was last seen healthy, by the same measures."""
    moved: List[str] = []
    if base.get("master") and stats.get("master") and base["master"] != stats["master"]:
        moved.append(f"master {stats['master']}, healthy baseline {base['master']}")
    if base.get("gm_class") is not None and stats.get("gm_class") is not None \
            and base["gm_class"] != stats["gm_class"]:
        moved.append(f"grandmaster clockClass {stats['gm_class']}, healthy baseline "
                     f"{base['gm_class']}")
    t_now, t_base = stats.get("transit_ms"), base.get("transit_ms")
    if t_now and t_base is not None and abs(t_now["median"] - t_base) > TRANSIT_SHIFT_MS:
        moved.append(f"Sync arrival against origin {t_now['median'] - t_base:+.1f} ms from "
                     f"the healthy baseline: the path from the master got longer or shorter")
    if span_s >= 1.0:
        for kind, base_rate in (base.get("per_s") or {}).items():
            k = stats.get("per_kind", {}).get(kind)
            rate = (k["n"] / span_s) if k else 0.0
            if base_rate and abs(rate - base_rate) > RATE_TOLERANCE * base_rate:
                moved.append(f"{kind} {rate:.1f}/s, healthy baseline {base_rate:.1f}/s")
    corr, base_corr = stats.get("correction_ns"), base.get("corr_max_abs_ns")
    if corr and base_corr is not None and corr["max_abs"] > max(10 * base_corr,
                                                                base_corr + 1000.0):
        moved.append(f"correctionField up to {_fmt_ns(corr['max_abs'])}, healthy baseline "
                     f"{_fmt_ns(base_corr)}")
    return moved


def _integrity_line(problems: List[str], drift: List[str],
                    baseline: Optional[Dict[str, Any]], c: ToolContext) -> str:
    """One line on whether the master's frames are intact, kept short enough to survive."""
    if baseline is None:
        where = "no healthy baseline kept on this station yet"
    elif baseline.get("boot_id") and baseline["boot_id"] != c.scope.boot_id:
        where = "against a healthy baseline from an earlier boot"
    else:
        age = max(0.0, c.host.uptime_s() - float(baseline.get("taken_uptime_s") or 0))
        where = f"against the healthy baseline from {_age(age)} ago"
    issues = problems + drift
    if not issues:
        return (f"integrity: the master's frames are intact — sequence complete, Sync and "
                f"Follow_Up paired, correctionField small, arrival against origin steady "
                f"({where})")
    text = "; ".join(issues[:4]) + (f"; and {len(issues) - 4} more" if len(issues) > 4 else "")
    return f"integrity ({where}): {text}"


def _age(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _stats_lines(stats: Dict[str, Any]) -> List[str]:
    """The numbers behind the integrity line, compactly."""
    lines: List[str] = []
    per = stats.get("per_kind", {})
    if per:
        lines.append("sequence: " + ", ".join(
            f"{kind} {k['n']}" + (f" ({k.get('missing', 0)} missing, "
                                  f"{k.get('out_of_order', 0)} out of order)"
                                  if k.get("missing") or k.get("out_of_order") else "")
            for kind, k in per.items()))
        # Sync and Announce only: they are the master's own schedule, and the summary has a
        # budget that the request and response pacing would spend on nothing new.
        timed = [(kind, k) for kind, k in per.items()
                 if kind in ("sync", "announce") and k.get("median_ms")]
        if timed:
            lines.append("intervals: " + ", ".join(
                f"{kind} {k['median_ms']:.1f} ms"
                + (f" (logMessageInterval {k['expected_ms']:.1f} ms)" if k.get("expected_ms")
                   else "")
                + (f", longest {k['longest_ms']:.0f} ms" if k.get("longest_ms") else "")
                for kind, k in timed))
    corr = stats.get("correction_ns")
    if corr:
        lines.append(f"correctionField: zero on all {corr['of']} frames" if not corr["nonzero"]
                     else f"correctionField: non-zero on {corr['nonzero']} of {corr['of']}, "
                          f"largest {_fmt_ns(corr['max_abs'])}, median "
                          f"{_fmt_ns(corr['median_abs'] or 0)}")
    transit = stats.get("transit_ms")
    if transit:
        lines.append(f"Sync arrival against origin: median {transit['median']:.3f} ms, "
                     f"spread {transit['spread']:.3f} ms over {transit['n']} (host capture "
                     f"clock; meaningful as a change, not as a delay)")
    if stats.get("gm_class") is not None:
        lines.append(f"grandmaster clockClass {stats['gm_class']}")
    return lines


def _healthy(stats: Dict[str, Any], arriving: Dict[str, int], c: ToolContext) -> bool:
    """A capture fit to be remembered as normal: a master serving time at its rates."""
    if not stats.get("master") or "sync" not in arriving or "announce" not in arriving:
        return False
    expected = c.scope.expected_rates.get("sync_per_s")
    k = stats.get("per_kind", {}).get("sync") or {}
    if expected and k.get("median_ms"):
        rate = 1000.0 / k["median_ms"]
        if abs(rate - expected) > 0.5 * expected:
            return False
    return True


def _baseline_record(stats: Dict[str, Any], arriving: Dict[str, int], span_s: float,
                     iface: str, c: ToolContext) -> Dict[str, Any]:
    per = stats.get("per_kind", {})
    return {"version": 1, "iface": iface, "boot_id": c.scope.boot_id,
            "taken_uptime_s": round(c.host.uptime_s(), 1),
            "master": stats.get("master"), "gm_class": stats.get("gm_class"),
            "per_s": {kind: round(k["n"] / span_s, 3) for kind, k in per.items()
                      if span_s >= 1.0},
            "interval_ms": {kind: k.get("median_ms") for kind, k in per.items()},
            "transit_ms": (stats.get("transit_ms") or {}).get("median"),
            "transit_spread_ms": (stats.get("transit_ms") or {}).get("spread"),
            "corr_max_abs_ns": (stats.get("correction_ns") or {}).get("max_abs")}


class _Frame:
    """One captured PTP frame, as far as its header and body say anything.

    Beyond what identifies a frame (type, domain, source), what says whether it is
    INTACT: its ``sequenceId``, its ``correctionField`` in nanoseconds, its
    ``logMessageInterval``, the master's origin timestamp where the message carries one,
    and for an Announce the grandmaster's clockClass and UTC offset. Each is ``None``
    when the frame was cut short of it.
    """

    __slots__ = ("at_s", "kind", "version", "domain", "source", "mac", "seq", "corr_ns",
                 "log_interval", "origin_s", "two_step", "gm_class", "utc_offset",
                 "requester")

    def __init__(self, at_s: Optional[float], kind: str, version: str, domain: int,
                 source: str, mac: str, **more: Any) -> None:
        self.at_s, self.kind, self.version = at_s, kind, version
        self.domain, self.source, self.mac = domain, source, mac
        for name in self.__slots__[6:]:
            setattr(self, name, more.get(name))


def _ptp_frames(stdout: str) -> List[_Frame]:
    """Every frame in a ``-xx`` capture, decoded from its bytes.

    Frames whose header did not fit in the snapshot, or which are not PTP at all, are
    dropped rather than guessed at: an undercount that can be checked against tcpdump's
    own "N packets captured" line in the stored detail is recoverable, and an invented
    message type is not.
    """
    frames: List[_Frame] = []
    stamp: Optional[float] = None
    raw = bytearray()

    def close() -> None:
        decoded = _decode(bytes(raw))
        if decoded is not None:
            frames.append(_Frame(stamp, **decoded))

    for line in stdout.splitlines():
        head = _FRAME.match(line)
        if head:
            close()
            raw = bytearray()
            stamp = (int(head.group("h")) * 3600 + int(head.group("m")) * 60
                     + float(head.group("s")))
            continue
        hexed = _HEX_LINE.match(line)
        if hexed and stamp is not None:
            raw.extend(bytes.fromhex(hexed.group("body").replace(" ", "")))
    close()
    return frames


def _decode(frame: bytes) -> Optional[Dict[str, Any]]:
    """Type, version, domain, source clock and MAC — and what the body says — of a frame.

    The PTP header sits at a different offset on each transport, and the offset is what
    the ethertype says it is. Guessing it wrong does not fail — it reads a neighbouring
    field and reports a plausible message type for a frame that is something else.

    The source MAC comes from the Ethernet header and not from the PTP payload on
    purpose: it is what says which SIDE of the link sent the frame, while the clock
    identity inside says which clock the frame is about. A boundary clock relaying for
    another clock makes those two different answers.
    """
    if len(frame) < 16:
        return None
    ethertype, offset = int.from_bytes(frame[12:14], "big"), 14
    # A VLAN tag — or two, stacked — sits between the addresses and the ethertype that
    # names the payload. libpcap puts back a tag the NIC stripped, so a trunk port's
    # frames arrive tagged whether or not the hardware untagged them.
    for _ in range(2):
        if ethertype not in _VLAN_TPIDS or len(frame) < offset + 4:
            break
        ethertype, offset = int.from_bytes(frame[offset + 2:offset + 4], "big"), offset + 4
    if ethertype == 0x88F7:
        start = offset
    elif ethertype == 0x0800 and len(frame) > offset:
        start = offset + (frame[offset] & 0x0F) * 4 + 8    # IPv4 header, then UDP
    elif ethertype == 0x86DD:
        start = offset + 40 + 8                             # IPv6 has a fixed header
    else:
        return None
    body = frame[start:]
    if len(body) < 30:
        return None
    kind = _PTP_TYPES.get(body[0] & 0x0F, f"type_0x{body[0] & 0x0F:x}")
    version = f"{body[1] & 0x0F}.{(body[1] >> 4) & 0x0F}"
    # 3 bytes, 2, 3 — the grouping linuxptp prints an EUI-64 clock identity in, not an
    # even split of the sixteen hex digits. The point of decoding the identity at all is
    # that it can be read beside pmc's parentPortIdentity, and two spellings of the same
    # clock leave a reader comparing strings that were never going to match.
    raw = body[20:28].hex()
    clock = f"{raw[0:6]}.{raw[6:10]}.{raw[10:16]}"
    out: Dict[str, Any] = {
        "kind": kind, "version": version, "domain": body[4],
        "source": f"{clock}-{int.from_bytes(body[28:30], 'big')}",
        "mac": frame[6:12].hex(),
        # correctionField: a signed 64-bit count of 2^-16 ns.
        "corr_ns": int.from_bytes(body[8:16], "big", signed=True) / 65536.0,
        "two_step": bool(body[6] & 0x02)}
    if len(body) >= 34:
        out["seq"] = int.from_bytes(body[30:32], "big")
        out["log_interval"] = int.from_bytes(body[33:34], "big", signed=True)
    if len(body) >= 44 and kind in ("sync", "follow_up", "announce"):
        # originTimestamp (preciseOriginTimestamp on a Follow_Up): 48-bit seconds, then
        # nanoseconds, on the master's timescale (TAI for PTP).
        out["origin_s"] = (int.from_bytes(body[34:40], "big")
                           + int.from_bytes(body[40:44], "big") / 1e9)
    if kind == "announce" and len(body) >= 49:
        out["utc_offset"] = int.from_bytes(body[44:46], "big", signed=True)
        out["gm_class"] = body[48]
    if kind == "delay_resp" and len(body) >= 54:
        req = body[44:52].hex()
        out["requester"] = (f"{req[0:6]}.{req[6:10]}.{req[10:16]}-"
                            f"{int.from_bytes(body[52:54], 'big')}")
    return out


def _span_s(frames: List[_Frame]) -> float:
    """How long the frames themselves say the capture lasted.

    Measured from the frames and not from the requested duration because a capture that
    reached its frame limit early stopped early, and dividing by the time we asked for
    would report a rate a third of the real one.
    """
    stamps = [f.at_s for f in frames if f.at_s is not None]
    if len(stamps) < 2:
        return 0.0
    span = max(stamps) - min(stamps)
    return span + 86400.0 if span < 0 else span             # the capture crossed midnight


def _rate(count: int, span_s: float, kind: str, c: ToolContext) -> str:
    """An observed rate, and the profile's expectation when it declares one."""
    if span_s < 1.0:
        return ""
    observed = count / span_s
    expected = c.scope.expected_rates.get(f"{kind}_per_s")
    if not expected:
        return f" = {observed:.2f}/s"
    return (f" = {observed:.2f}/s (the profile expects {expected:.2f}/s"
            + (", which is what arrived)" if abs(observed - expected) <= 0.25 * expected
               else ")"))


def _watched(asked_s: float, result: CommandResult) -> Tuple[str, float]:
    """How long the capture actually listened, in words and in seconds.

    Normally the window it asked for: a capture killed at its own deadline watched the
    whole of it. A capture that ENDED EARLY with nothing decoded did not, and reporting
    its silence as the requested window would credit it with seconds it never saw —
    which is the same over-claim, one layer down, as the sentence this branch used to
    end with. ``duration_s`` of zero is a fixture host answering from a file rather than
    a station: it stands for the whole window, because that is what such a fixture is.
    """
    ran = result.duration_s
    if 0 < ran < 0.5 * asked_s:
        return (f"the {ran:.1f} s it watched before tcpdump ended by itself "
                f"({asked_s:.0f} s asked)", ran)
    return f"the {asked_s:.0f} s this capture watched", asked_s


def _frames_due(watched_s: float, c: ToolContext) -> str:
    """How many frames the profile's own rates say should have crossed in that time.

    What makes zero a quantity rather than a mood. "No frame arrived" reads the same
    after 8 s as after 200 ms; "none of the 12 that were due" cannot be quoted without
    its window. Empty when the profile declares no rates, because a number invented here
    would be the most confident thing in the sentence.
    """
    rates = {kind: c.scope.expected_rates.get(f"{kind}_per_s")
             for kind in ("sync", "announce")}
    stated = {kind: rate for kind, rate in rates.items() if rate}
    if not stated or watched_s < 1.0:
        return ""
    due = sum(rate * watched_s for rate in stated.values())
    return (f" About {due:.0f} were due from the reference in that time at this "
            f"profile's rates ("
            + ", ".join(f"{kind} {rate:.2f}/s" for kind, rate in sorted(stated.items()))
            + ").")


def _by_domain(frames: List["_Frame"]) -> Dict[int, Dict[str, int]]:
    """How many of each message type arrived in each domain."""
    carried: Dict[int, Dict[str, int]] = {}
    for frame in frames:
        counts = carried.setdefault(frame.domain, {})
        counts[frame.kind] = counts.get(frame.kind, 0) + 1
    return carried


def _domain_lines(carried: Dict[int, Dict[str, int]], c: ToolContext) -> List[str]:
    """What each domain on this port carries.

    Per domain and not as a set, because SERVING TIME is a property of a domain and not
    of a port. A domain carrying only Announce is a clock advertising itself: a station
    listening in it will select a master and never receive a timestamp, which in the log
    is indistinguishable from a healthy port with a bad servo. Reporting "domain 24 is
    present" for such a domain is how this pipeline previously concluded that the
    station's own configuration was right when the thing it needed was missing.
    """
    lines = []
    for domain, kinds in sorted(carried.items())[:3]:
        serves = ("serves time" if "sync" in kinds else
                  "advertises only — no Sync, so nothing in it can be followed"
                  if "announce" in kinds else "no Announce and no Sync")
        lines.append(f"domain {domain}: "
                     + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
                     + f" — {serves}")
    if len(carried) > 3:
        lines.append(f"and {len(carried) - 3} more domain(s) on this port")
    if not _configured_domain(c):
        lines.append("this incident records no configured domain to compare with")
    return lines


def _domain_verdict(carried: Dict[int, Dict[str, int]], c: ToolContext,
                    watched_s: float) -> str:
    """The wire read against the domain the station logged for itself.

    FIRST in the summary, and short enough to be quoted whole, because it is the only
    line here that decides anything: everything else says what crossed the port, and this
    says whether the port carries what this daemon is listening for. It used to sit fifth,
    after the counts, the rates and the inventory — and on the option-5 run of 2026-09-15
    the analyst never saw it. A bundle over its budget gives each summary 320 bytes and
    ``fit_text`` keeps whole lines, so the measurement that arrived was "20 PTP frames on
    enp27s0f0np0 over 7.0 s" and nothing else. The model called the capture "only 20
    frames (likely non-matching)" and took the domain mismatch from the station's own
    logged configuration instead — the fault quoted back rather than measured, from the
    one tool in this pipeline that can see the master.

    So it carries its own window: a verdict about a domain, separated from the seconds it
    was measured over, is the over-claim the EMPTY branch of this tool exists to avoid.
    Kept under 240 bytes for the same reason that branch keeps its first line short.
    """
    want = _configured_domain(c)
    if want is None:
        return ""
    seen = f"{watched_s:.1f} s of listening" if watched_s >= 1.0 else "this capture"
    # Each verdict is one short line, then the line that says how to read it: the first
    # line is the headline every reader gets, and a headline is 150 bytes.
    if want not in carried:
        serving = sorted(d for d, k in carried.items() if "sync" in k)
        named = ", ".join(str(d) for d in serving[:_DOMAINS_NAMED]) + (
            f" and {len(serving) - _DOMAINS_NAMED} more"
            if len(serving) > _DOMAINS_NAMED else "")
        return (f"NOTHING arrived in domain {want}, this station's own logged domain, in "
                f"{seen}"
                + (f"; domain(s) {named} do carry Sync here\n"
                   f"a domain is a separate PTP network, so traffic in another one looks "
                   f"exactly like silence to this daemon" if serving else ""))
    if "sync" not in carried[want]:
        return (f"domain {want} is this station's own and carries NO Sync in {seen}\n"
                f"what is in it advertises a clock rather than distributing time, so a "
                f"master can be selected and no timestamp will ever arrive")
    return (f"domain {want} is the one this station logged as its own, and time is being "
            f"distributed in it ({seen})")


def _configured_domain(c: ToolContext) -> Optional[int]:
    """The domain this incident's record says the daemon was configured for, if any.

    From the daemon's own log lines, never from a command line: what a process was
    STARTED with is the injected fault quoted back, and a daemon reconfigured since is
    then compared against the wrong number.
    """
    configured = c.scope.config_value("domainNumber")
    if configured is None or not str(configured).strip().lstrip("-").isdigit():
        return None
    return int(configured)


@tool("clock_source_state",
      "what the NIC's hardware clock is capable of and, where the driver exposes it, "
      "what its physical clock source is locked to",
      {"iface": ArgSpec("iface")},
      max_seconds=10.0)
def _clock_source_state(c: ToolContext) -> ToolResult:
    """Below the servo: hardware timestamping, and the DPLL if there is one.

    Absence is not a fault here. Whether a port has its own PLL and whether the driver
    publishes it are properties of the card and the kernel, and one port of a dual-port
    NIC commonly has no clock of its own. Reporting "no DPLL" as a problem would invent
    a fault out of a design decision, so this returns EMPTY and says which paths were
    looked at.

    What IS decided here comes first, for the reason ``_domain_verdict`` records: a port
    that does not timestamp in hardware measures its offsets with software timestamps, and
    then the tens of microseconds in the servo's log are the measurement rather than the
    clock — a different incident from a clock that is drifting, and one no amount of
    reading offsets can distinguish. Ordered as a capability list, as this was, the line
    an analyst got was "hardware-transmit; hardware-receive; hardware-raw-clock; PTP
    Hardware Clock: 3", which is the answer only to a reader who already knew the
    question.
    """
    iface = c.args["iface"]
    caps = c.host.run(["ethtool", "-T", iface], c.budget_s)
    wanted = ("hardware-transmit", "hardware-receive", "hardware-raw-clock",
              "PTP Hardware Clock")
    lines = [ln.strip() for ln in caps.stdout.splitlines()
             if any(w in ln for w in wanted)]

    base = f"/sys/class/net/{iface}/device/dpll"
    dpll: Dict[str, str] = {}
    for index in (0, 1):
        for attribute in ("mode", "lock_status", "type"):
            path = f"{base}/{index}/{attribute}"
            value = c.host.read(path)
            if value is not None:
                dpll[f"dpll{index}.{attribute}"] = value.strip()

    # A failed ethtool is not a port without capabilities: nothing was learned about it.
    failed = ("did not finish" if caps.timed_out
              else f"failed (rc {caps.returncode})" if caps.returncode != 0 else "")
    said = " ".join(caps.stderr.split())[:160]
    if failed and not dpll:
        return ToolResult(
            EvidenceStatus.ERROR,
            f"whether {iface} timestamps in hardware is unread: ethtool -T {failed}"
            + (f"\n{said}" if said else ""), detail=caps.stdout + caps.stderr)
    if not lines and not dpll:
        return ToolResult(
            EvidenceStatus.EMPTY,
            f"{iface} reports no PTP timestamping capabilities and no DPLL attributes\n"
            f"ethtool -T listed none, and nothing exists under {base}. This may be "
            f"normal for this port.",
            detail=caps.stdout + caps.stderr)

    body = caps.stdout.lower()
    missing = [what for what, got in (("received", "hardware-receive" in body),
                                      ("transmitted", "hardware-transmit" in body))
               if not got]
    phc = next((ln.split(":", 1)[1].strip() for ln in caps.stdout.splitlines()
                if "PTP Hardware Clock" in ln and ":" in ln), "")
    if failed:
        verdict = (f"whether {iface} can timestamp in hardware is NOT known: ethtool -T "
                   f"{failed}")
        reading = ("so nothing here says whether this station's offsets are hardware "
                   "measurements" + (f" ({said})" if said else ""))
    elif not caps.stdout.strip():
        verdict = (f"whether {iface} can timestamp in hardware is NOT known: ethtool "
                   f"answered nothing")
        reading = ("so nothing here says whether this station's offsets are hardware "
                   "measurements")
    elif missing:
        verdict = (f"{iface} does NOT timestamp {' or '.join(missing)} packets in "
                   f"hardware")
        reading = ("a software timestamp is taken after the packet has crossed the driver "
                   "and the scheduler, so tens of microseconds of what the servo reports "
                   "as offset can be the measurement and not the clock")
    elif phc in ("", "-1", "none"):
        verdict = (f"{iface} timestamps in hardware but reports no PTP Hardware Clock "
                   f"index (PTP Hardware Clock: {phc or 'absent'})")
        reading = ("a servo steers a /dev/ptpN device, and a port that names none gives it "
                   "nothing on this NIC to steer")
    else:
        verdict = (f"{iface} timestamps both directions in hardware, on PTP Hardware "
                   f"Clock {phc}")
        reading = ("so an offset measured on this port is a hardware measurement: a wrong "
                   "offset here is the clock or the path, not the timestamping")
    # Whether the PLL under this port is following anything, said in words on the line
    # that carries the attributes. ``dpll_lock_state`` is the tool that INTERPRETS the
    # clock tree — it reads the whole board, and this reads two sysfs directories — so this
    # says only what its own two values are, and does not compete with that verdict.
    adrift = sorted(key for key, value in dpll.items()
                    if key.endswith("lock_status") and value not in _DPLL_LOCKED)
    parts = [verdict, reading,
             "clock source: "
             + (f"NOT locked ({', '.join(adrift)}) — " if adrift else "")
             + (", ".join(f"{k}={v}" for k, v in dpll.items())
                if dpll else f"not exposed under {base}"),
             f"{iface}: " + ("; ".join(lines) if lines
                             else "timestamping capabilities unread" if failed
                             else "no timestamping capabilities reported")]
    return ToolResult(EvidenceStatus.OK, "\n".join(parts),
                      detail=caps.stdout, raw_bytes=len(caps.stdout))


# ---------------------------------------------------------------------------
# What the daemon itself believes, asked of the daemon
# ---------------------------------------------------------------------------

_PMC_HEADER = re.compile(
    r"^\s*(?P<clock>[0-9a-f.]+-\d+)\s+seq\s+\d+\s+(?P<action>\w+)\s+MANAGEMENT\s+"
    r"(?P<dataset>[A-Z_]+)\s*$")
_PMC_FIELD = re.compile(r"^\s+(?P<key>[\w.]+)\s+(?P<value>.+?)\s*$")

#: IEEE 1588 / ITU-T G.8275.1 clockClass, in the words an operator uses. The numbers on
#: their own are the single most misread field in a PTP report: 248 is not a fault code,
#: it is a clock saying it is not traceable to anything, which is a different sentence.
_CLOCK_CLASS = {
    6: "locked to a primary reference (GPS or another PRTC)",
    7: "in holdover, having been locked to a primary reference",
    13: "locked to an application-specific reference",
    14: "in holdover from an application-specific reference",
    52: "holdover, out of specification, still selectable (category A)",
    58: "holdover, out of specification, still selectable (category B)",
    187: "holdover, out of specification (category A)",
    193: "holdover, out of specification (category B)",
    248: "default: free-running, not traceable to any reference",
    255: "slave-only: this clock never becomes a master",
}

_TIME_SOURCE = {0x10: "atomic clock", 0x20: "GNSS", 0x30: "terrestrial radio",
                0x40: "PTP", 0x50: "NTP", 0x60: "hand set", 0x90: "other",
                0xA0: "internal oscillator"}


@tool("ptp_management_status",
      "ask the running ptp4l what it believes: which grandmaster it follows, that "
      "master's advertised quality, how many hops away it is, and its own port state",
      {},
      max_seconds=12.0)
def _ptp_management_status(c: ToolContext) -> ToolResult:
    """The daemon's own state, which the log only ever shows in fragments.

    The log prints offsets and port transitions. It does not print who the master is,
    what that master claims about its own reference, or how many boundary clocks the
    time has passed through — and those three answers are the difference between "our
    servo is broken" and "we are faithfully following a grandmaster that has lost GPS".

    THE DOMAIN IS NOT A REQUESTER'S CHOICE. ``pmc`` sends management messages in a
    domain and a daemon ignores every message from another one; asked with the wrong
    domain it prints its ``sending:`` lines, answers nothing, and exits 0 — a failure
    shaped exactly like success. So the domain comes from what this station logged about
    itself, like the window and the interfaces do, and where the incident records none
    this says so instead of quietly using 0. Where the station's own sections logged
    DIFFERENT domains, each is asked in turn: two cheap requests settle which daemon is
    listening where, and picking one of them here would hide the choice from the reader.

    WHICH CLOCK ANSWERED IS PART OF THE ANSWER. ``pmc -u`` reaches whichever daemon owns
    ``/var/run/ptp4l``, and a boundary clock and a slave running on one host share that
    path — so the reply is reported with the identity and port count of the clock that
    sent it, and a reader can see when it came from the other daemon on the box.
    """
    candidates, where = _domain_candidates(c)
    each_s = max(c.budget_s / len(candidates), 2.0)
    tried: List[int] = []
    sets: Dict[str, Dict[str, str]] = {}
    ports: List[Dict[str, str]] = []
    clocks: set = set()
    failed: Dict[int, CommandResult] = {}
    garbled: Dict[int, str] = {}
    for domain in candidates:
        tried.append(domain)
        result = c.host.run(
            ["pmc", "-u", "-d", str(domain), "-b", "0",
             "GET DEFAULT_DATA_SET", "GET PARENT_DATA_SET", "GET CURRENT_DATA_SET",
             "GET TIME_PROPERTIES_DATA_SET", "GET PORT_DATA_SET", "GET TIME_STATUS_NP"],
            each_s)
        if result.timed_out:
            return ToolResult(EvidenceStatus.TIMEOUT,
                              f"pmc did not answer within {each_s:.0f} s in domain "
                              f"{domain}", detail=result.stdout)
        if result.returncode == 127:
            return ToolResult(EvidenceStatus.ERROR,
                              f"pmc is not installed on this station, so the daemon's own "
                              f"state is unread\n{result.stderr.strip()[:120]}")
        sets, ports, clocks = _pmc_parse(result.stdout)
        if sets or ports:
            break
        if result.returncode != 0:
            failed[domain] = result
        elif _pmc_unparsed(result.stdout):
            garbled[domain] = _pmc_unparsed(result.stdout)

    asked = ", ".join(str(d) for d in tried)
    if not sets and not ports and garbled:
        # Something printed a reply this could not read — another pmc's layout, an error
        # status — and that is the opposite of the silence the branch below describes.
        return ToolResult(
            EvidenceStatus.ERROR,
            f"pmc replied in domain {', '.join(str(d) for d in garbled)} in a form this "
            f"could not read, so the daemon's own state is unread\n"
            f"first unread line: {next(iter(garbled.values()))[:120]}",
            detail=result.stdout + result.stderr)
    if not sets and not ports and failed:
        # pmc that could not open its socket (permission, no /var/run/ptp4l) exits non-zero
        # having asked nobody: that is not "nothing answered", which is a reply of sorts.
        quiet = [str(d) for d in tried if d not in failed]
        last = list(failed.values())[-1]
        return ToolResult(
            EvidenceStatus.ERROR,
            f"pmc failed (rc {last.returncode}) in domain "
            f"{', '.join(str(d) for d in failed)}"
            + (f" and nothing answered in {', '.join(quiet)}" if quiet else "")
            + f", so the daemon's own state is unread\n"
            f"{' '.join(last.stderr.split())[:200]}",
            detail="".join(r.stdout + r.stderr for r in failed.values()))
    if not sets and not ports:
        return ToolResult(
            EvidenceStatus.EMPTY,
            f"pmc sent six requests in domain {asked} and nothing answered\n"
            f"domain source: {where}. Either no ptp4l is running, or it is in another "
            f"domain, or it does not own /var/run/ptp4l. This says nothing yet about the "
            f"clock.",
            detail=result.stdout + result.stderr)
    domain = tried[-1]

    default = sets.get("DEFAULT_DATA_SET", {})
    parent = sets.get("PARENT_DATA_SET", {})
    current = sets.get("CURRENT_DATA_SET", {})
    props = sets.get("TIME_PROPERTIES_DATA_SET", {})
    status = sets.get("TIME_STATUS_NP", {})

    gm_class = _as_int(parent.get("gm.ClockClass"))
    named_gm = (parent.get("grandmasterIdentity") or status.get("gmIdentity")
                or "not named")
    # The verdict is who answered and what its ports are doing, as far as that fits; both
    # are repeated in full below, so a clause the headline has no room for is not lost.
    # Where the domain came from, and whose daemon this may be, are the line after it.
    states = sorted({port.get("portState", "?") for port in ports})
    line, _ = _fit_clauses(
        f"answered in domain {domain} by clock "
        f"{default.get('clockIdentity', ', '.join(sorted(clocks)) or 'unnamed')} "
        f"with {default.get('numberPorts', '?')} port(s)",
        ([f"port state {'/'.join(states)}"] if states else [])
        + (["naming ITSELF as grandmaster"]
           if named_gm != "not named" and named_gm == default.get("clockIdentity")
           else []))
    parts = [line, f"domain source: {where}{_pmc_whose(default, c)}"]
    parts.append(
        "grandmaster " + named_gm
        + (f", clockClass {gm_class}"
           f" — {_CLOCK_CLASS.get(gm_class, 'no meaning defined for this value')}"
           if gm_class is not None else "")
        + (f", {current['stepsRemoved']} boundary clock hop(s) away"
           if "stepsRemoved" in current else "")
        + (f", gmPresent {status['gmPresent']}" if "gmPresent" in status else ""))

    # A clock with no master selected reports ITSELF as its own grandmaster. The reply
    # then reads like a healthy one — a named grandmaster, a clockClass, a port state —
    # and the only thing distinguishing it is that two identity fields are equal, which
    # is the last place a reader looks.
    if named_gm != "not named" and named_gm == default.get("clockIdentity"):
        parts.append("The grandmaster it names is ITSELF: no other clock has been "
                     "selected, and the quality above is this station describing its "
                     "own free-running oscillator.")

    measured = [f"{k} {current[k]}" for k in ("offsetFromMaster", "meanPathDelay")
                if k in current]
    if "master_offset" in status:
        measured.append(f"master_offset {status['master_offset']} ns")
    if measured:
        parts.append("as the daemon measures it: " + ", ".join(measured))

    for port in ports[:4]:
        parts.append(
            f"port {port.get('portIdentity', '?')}: {port.get('portState', '?')}"
            + _pmc_intervals(port))

    source = _as_int(props.get("timeSource"))
    utc = props.get("currentUtcOffset")
    if utc is not None:
        valid = props.get("currentUtcOffsetValid") == "1"
        parts.append(
            f"UTC offset {utc} s, flagged {'valid' if valid else 'NOT valid'}"
            + ("" if valid else " (the value can still be correct: the flag says only "
                               "that the grandmaster does not vouch for it)")
            + f"; timeTraceable {props.get('timeTraceable', '?')}, frequencyTraceable "
              f"{props.get('frequencyTraceable', '?')}"
            + (f", timeSource {_TIME_SOURCE.get(source, hex(source))}"
               if source is not None else ""))
    return ToolResult(EvidenceStatus.OK, "\n".join(parts),
                      detail=result.stdout, raw_bytes=len(result.stdout))


def _domain_candidates(c: ToolContext) -> Tuple[List[int], str]:
    """Which PTP domains to ask in, and the sentence that says why those.

    The record's configuration keys carry the daemon and the section they came from, so
    the option is asked for by name across all of them. Everything here is about not
    inventing a domain: an incident that recorded none gets pmc's default and a note
    saying that is what happened, and one where the daemons disagree — phc2sys started
    without a domain while ptp4l is in 24 — gets all of them, in the order printed.
    """
    printed = c.scope.config_sections("domainNumber")
    declared: List[int] = []
    for _, value in sorted(printed.items()):
        text = str(value).strip()
        if text.isdigit() and int(text) not in declared:
            declared.append(int(text))
    if not declared:
        return [0], "pmc's default, because this incident records no domainNumber"
    if len(declared) == 1:
        return declared, "this station's own logged configuration"
    return declared, ("this station logged more than one domain — "
                      + ", ".join(f"{key}={value}"
                                  for key, value in sorted(printed.items()))
                      + " — so each was asked in turn")


def _pmc_parse(stdout: str) -> Tuple[Dict[str, Dict[str, str]],
                                     List[Dict[str, str]], set]:
    """``pmc``'s replies: the datasets, the per-port ones as a list, and who answered.

    ``PORT_DATA_SET`` arrives once per port and the later replies would overwrite the
    earlier ones in a flat dict — on a boundary clock that means reporting one port's
    state as the whole clock's, which is exactly the case where the difference matters.
    """
    sets: Dict[str, Dict[str, str]] = {}
    ports: List[Dict[str, str]] = []
    clocks: set = set()
    current: Optional[Dict[str, str]] = None
    for line in stdout.splitlines():
        head = _PMC_HEADER.match(line)
        if head:
            clocks.add(head.group("clock").rsplit("-", 1)[0])
            name = head.group("dataset")
            current = {}
            if name == "PORT_DATA_SET":
                ports.append(current)
            else:
                sets[name] = current
            continue
        field = _PMC_FIELD.match(line)
        if field and current is not None:
            current[field.group("key")] = field.group("value")
    return sets, ports, clocks


def _pmc_unparsed(stdout: str) -> str:
    """The first line of a reply that is neither pmc's echo of a request nor a dataset.

    Empty when there is none, which is what a pmc nobody answered prints: its ``sending:``
    lines and nothing else. A field is only a field under a dataset header: an indented
    pair of words before any header is a layout this does not know.
    """
    replying = False
    for line in stdout.splitlines():
        if not line.strip() or line.startswith("sending:"):
            continue
        if _PMC_HEADER.match(line):
            replying = True
        elif not (replying and _PMC_FIELD.match(line)):
            return " ".join(line.split())
    return ""


def _pmc_whose(default: Dict[str, str], c: ToolContext) -> str:
    """Whether the clock that answered looks like the one this incident is about."""
    count = _as_int(default.get("numberPorts"))
    named = len(c.scope.interfaces)
    if count is None or named == 0 or count == named:
        return ""
    return (f" — this incident names {named} interface(s), so this reply may be from "
            f"another ptp4l sharing /var/run/ptp4l on this host")


def _pmc_intervals(port: Dict[str, str]) -> str:
    """The announce and sync cadence this port is configured for, in seconds.

    The daemon publishes log2 of the interval, and the announce timeout as a count of
    missed announcements. Both are worth translating: they are the thresholds the
    detector's own reference-loss reasoning is measured against, and comparing a count
    of cycles with a number of seconds is how that reasoning went wrong before.
    """
    out = []
    for key, label in (("logAnnounceInterval", "announce"),
                       ("logSyncInterval", "sync")):
        value = _as_int(port.get(key))
        if value is not None:
            out.append(f"{label} every {2.0 ** value:g} s")
    timeout = _as_int(port.get("announceReceiptTimeout"))
    if timeout is not None:
        out.append(f"declares the master lost after {timeout} missed announcements")
    return (", " + ", ".join(out)) if out else ""


def _as_int(value: Any) -> Optional[int]:
    """A pmc field as an integer, decimal or hex, or ``None`` if it is neither."""
    if value is None:
        return None
    text = str(value).strip()
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        return None


class _Nic(NamedTuple):
    """One PCI function of the incident, and the serial number it reports."""

    name: str                   # the interface sysfs maps to it, else the PCI address
    pci: str
    serial: Optional[int]       # None: absent, or unread — ``unread`` says which
    unread: str


#: What ``dpll`` prints when the kernel has no DPLL netlink family at all: a kernel
#: without the subsystem, which is an absence and not a failed read.
_NO_DPLL_KERNEL = re.compile(r"(?i)\bfamily\b|no such file|not supported|"
                             r"subsystem not available")

#: ``lspci -v``'s rendering of the PCIe Device Serial Number capability: the 64-bit
#: number ``pci_get_dsn`` returns, most significant byte first.
_DSN = re.compile(r"Device Serial Number\s+((?:[0-9a-fA-F]{2}-){7}[0-9a-fA-F]{2})")

#: Enough for an incident that names a port twice over (interface and PCI address) on a
#: box with a second card; each costs one ``lspci``.
_DPLL_NICS = 2

#: The DPLLs that are not the incident's share one line, and it stays one line: past
#: this many the rest are counted, since a line the summary cap cuts is a line lost whole.
_OTHERS_KEPT = 8


def _incident_nics(c: ToolContext, budget_s: float) -> List[_Nic]:
    """The incident's PCI functions, named by their interface where sysfs says which.

    The interface is resolved through the function's own ``uevent`` rather than by
    pairing the scope's two lists, which are not ordered to match. An interface sysfs
    cannot place is still named, with no serial: the reader learns why no DPLL was tied
    to it, instead of an unscoped listing that looks like a scoped one.
    """
    named: Dict[str, str] = {}
    for iface in c.scope.interfaces:
        uevent = c.host.read(f"/sys/class/net/{iface}/device/uevent") or ""
        slot = re.search(r"^PCI_SLOT_NAME=(\S+)\s*$", uevent, re.MULTILINE)
        if slot:
            named.setdefault(slot.group(1), iface)
    order = list(named) + [p for p in c.scope.pci_addresses if p not in named]
    nics = [_Nic(named.get(pci, pci), pci, *_pci_serial(c, pci, budget_s))
            for pci in order[:_DPLL_NICS]]
    if not nics and c.scope.interfaces:
        nics.append(_Nic(c.scope.interfaces[0], "", None,
                         "sysfs names no PCI device for it"))
    return nics


def _pci_serial(c: ToolContext, pci: str, budget_s: float) -> Tuple[Optional[int], str]:
    """One function's Device Serial Number, or why it could not be read.

    ``(None, "")`` is an answer: the function was read and carries no serial number
    capability, which is common and means no DPLL can be tied to it this way.
    """
    result = c.host.run(["lspci", "-s", pci, "-v"], budget_s)
    if result.timed_out:
        return None, "lspci did not finish"
    if result.returncode == 127:
        return None, "no lspci on this station"
    if result.returncode != 0:
        return None, f"lspci failed (rc {result.returncode})"
    if not result.stdout.strip():
        return None, f"lspci lists no device at {pci}"
    found = _DSN.search(result.stdout)
    if found:
        return int(found.group(1).replace("-", ""), 16), ""
    if "access denied" in result.stdout:
        return None, "its capabilities are readable only as root"
    # Every PCIe function has capabilities, so a listing with none printed was not read
    # to the end — whatever cut it, it says nothing about a serial number.
    if "Capabilities:" not in result.stdout:
        return None, "lspci printed no capability list for it"
    return None, ""


def _serial_text(serial: int) -> str:
    raw = f"{serial:016x}"
    return "-".join(raw[i:i + 2] for i in range(0, 16, 2))


def _lock_groups(devices: List[dict]) -> str:
    """``0/1 locked-ho-acq, 2 holdover``: ids per lock status, in first-seen order."""
    grouped: Dict[str, List[str]] = {}
    for device in devices:
        grouped.setdefault(str(device.get("lock-status", "?")), []).append(
            str(device.get("id", "?")))
    return ", ".join(("/".join(ids) if len(ids) <= 4
                      else "/".join(ids[:3]) + f"/+{len(ids) - 3}") + f" {status}"
                     for status, ids in grouped.items())


#: The four lock states the DPLL netlink interface defines, in the words that say what
#: each one means for the clock rather than for the chip.
_DPLL_LOCK = {
    "unlocked": "not locked to any input",
    "locked": "locked to an input, with no holdover to fall back on",
    "locked-ho-acq": "locked, and holdover acquired: the steady state to expect",
    "holdover": "input lost; running on its own memory of it",
}

#: The dpll interface reports phase offsets scaled by 1000, in picoseconds
#: (``DPLL_PHASE_OFFSET_DIVIDER`` in ``linux/dpll.h``). Reported in nanoseconds here,
#: which is the unit every other number in this pipeline is in.
_PHASE_SCALE = 1_000_000.0


def _hz(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "frequency not reported"
    for scale, unit in ((1e6, "MHz"), (1e3, "kHz")):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} Hz"


def _json_list(text: str, key: str) -> Optional[List[dict]]:
    """One list out of ``dpll -j`` output: empty when it lists nothing, ``None`` when it
    is not the JSON expected.

    The two used to be one answer, and that is how an unreadable pin listing became
    "every input pin is disconnected": a failed read reported as the hardware's state.
    """
    if not (text or "").strip():
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return None
    listed = data.get(key, []) if isinstance(data, dict) else None
    if not isinstance(listed, list):
        return None
    return [item for item in listed if isinstance(item, dict)]


#: Where the DPLL tools remember this station healthy (``Host.state_write``): the lock
#: state and what each DPLL follows, and the whole pin table. Two files, because the two
#: are read by different tools and either may be the one that runs on a clean station.
_DPLL_LOCK_BASELINE = "dpll-lock-baseline.json"
_DPLL_PINS_BASELINE = "dpll-pins-baseline.json"

#: A phase offset that moved more than this from the healthy baseline is said to have.
#: Measured on GNRd 2026-10-22: the pps DPLL's 1PPS_IN0 wanders 1.4-2.6 ns peak to peak
#: over 6 s on a healthy station, so a 1 ns threshold called every read a change.
_PHASE_MOVED_NS = 10.0

#: How the trend is sampled: enough reads to see a slope, inside the tool's bound.
_TREND_SAMPLES = 5
_TREND_GAP_S = 0.8


@tool("dpll_lock_state",
      "whether this station's DPLLs — the clock under the servo — are locked to the same "
      "input, at the same phase, as when the station was healthy",
      {},
      max_seconds=10.0)
def _dpll_lock_state(c: ToolContext) -> ToolResult:
    """Under the servo, and under the NIC: what the station's DPLLs follow, against healthy.

    ``phc2sys`` and ``ptp4l`` describe a software servo steering a PHC; neither can see the
    DPLL under it drop an input. Read through netlink (``dpll``), never sysfs.

    THE STATION'S DPLLs, NOT ALL OF THEM. Named by the profile (``dpll.clock_ids``) first,
    because a board-level DPLL is tied to no port in software; else tied to the incident's
    port by the PCIe serial number the driver registers it under. Every other DPLL is one
    line of context.

    AGAINST THE HEALTHY BASELINE, NOT IN THE ABSOLUTE. On GNRd the zl3073x eec device sits in
    holdover by design (its inputs are disconnected on purpose) and the old tool reported
    that "holdover" on every incident; nobody could tell a station that always looks so from
    one that just lost its input. The state is remembered when the station is clean
    (``incident_open`` false) and every later read says what differs from it.

    ABSENCE IS NOT A FAULT: no dpll utility, no DPLL interface, no DPLL — each is EMPTY with
    a sentence saying which.
    """
    budget = c.budget_s / 4
    listed, pins, failed, raw = _dpll_read(c, budget)
    if failed is not None:
        return failed
    mine, chosen = _station_dplls(c, listed, budget)
    others = [d for d in listed if not any(d is m for m in mine)]
    if not mine:
        return ToolResult(
            EvidenceStatus.EMPTY,
            f"no DPLL is known to be this station's: {chosen}. Here: "
            f"{_lock_groups(listed)}", detail=raw, raw_bytes=len(raw))
    snaps = [_dpll_snapshot(d, pins) for d in mine]
    base = _dpll_baseline(c, _DPLL_LOCK_BASELINE)
    then = {str(s["id"]): s for s in (base or {}).get("devices", [])}
    changes: List[str] = []
    lines: List[str] = []
    fed = dict(getattr(c.scope, "dpll_inputs_from_phc", {}) or {})
    downstream_only = True
    for snap in snaps:
        old = then.get(str(snap["id"]))
        diff = _lock_diff(snap, old) if base else []
        changes += [f"{_dpll_name(snap)} {d}" for d in diff]
        if diff and not _downstream(snap, old, fed):
            downstream_only = False
        lines.append(_dpll_line(snap)
                     + ("" if not base else
                        "; baseline: the same" if not diff else
                        "; baseline: " + _dpll_line(old, brief=True) if old else
                        "; not in the baseline"))
    if pins is None:
        lines.append("input pins unreadable: what each DPLL follows is unknown, which is "
                     "not the same as following nothing")
    if others:
        lines.append("other DPLLs: " + _lock_groups(others))
    lines.append(f"which DPLLs: {chosen}")
    for label in sorted({i["label"] for s in snaps for i in (s.get("inputs") or [])
                         if i["label"] in fed}):
        lines.append(f"{label} is fed by {fed[label]}: this station's own PHC, so it is "
                     f"DOWNSTREAM of the PTP servo — it moves when the PHC does, and its loss "
                     f"follows a timing fault rather than explaining one")
    abnormal = [s for s in snaps if not _normal(c, s)]
    if c.incident_open is False and abnormal:
        lines.append("healthy baseline NOT recorded: " + "; ".join(
            f"{_dpll_name(s)} is {s.get('lock')}, not its normal "
            f"{'/'.join(_normal_states(c, s))}" for s in abnormal))
    elif _remember(c, _DPLL_LOCK_BASELINE, {"devices": snaps}):
        lines.append("healthy baseline recorded")
    age = _baseline_age(c, base)
    if not base:
        head, _ = _fit_clauses("no healthy baseline yet", [_dpll_line(s, brief=True)
                                                           for s in snaps], sep="; ",
                               after_head=": ")
    elif changes and downstream_only and fed:
        head, _ = _fit_clauses(f"CHANGED downstream of the servo since the healthy "
                               f"baseline {age}", changes, sep="; ", after_head=": ")
    elif changes:
        head, _ = _fit_clauses(f"CHANGED since the healthy baseline {age}", changes,
                               sep="; ", after_head=": ")
    else:
        head, _ = _fit_clauses(f"as at the healthy baseline {age}",
                               [_dpll_line(s, brief=True) for s in snaps], sep="; ",
                               after_head=": ")
    return ToolResult(EvidenceStatus.OK, "\n".join([head] + lines), detail=raw,
                      raw_bytes=len(raw))


@tool("dpll_pin_config",
      "whether the DPLL clock tree was reconfigured: every input and output pin of this "
      "station's DPLLs — state, priority, direction, frequency — against the healthy baseline",
      {},
      max_seconds=10.0)
def _dpll_pin_config(c: ToolContext) -> ToolResult:
    """The configuration of the clock tree, which the lock state alone cannot show.

    ``dpll pin set`` is a configuration change exactly like a domain number, and on a timing
    fault it is a cause: an input made selectable, a priority swapped, an output moved. The
    pins are read whole — inputs AND outputs, connected or not — and compared setting by
    setting with the table remembered on a clean station. Without a baseline the inputs are
    listed and the outputs counted, and the table is remembered if the station is clean.
    """
    budget = c.budget_s / 4
    listed, pins, failed, raw = _dpll_read(c, budget)
    if failed is not None:
        return failed
    if pins is None:
        return ToolResult(EvidenceStatus.ERROR,
                          "the DPLL pin listing could not be read, so the clock tree's "
                          "configuration is unread", detail=raw)
    mine, chosen = _station_dplls(c, listed, budget)
    if not mine:
        return ToolResult(EvidenceStatus.EMPTY,
                          f"no DPLL is known to be this station's: {chosen}", detail=raw)
    ids = {d.get("id") for d in mine}
    table = _pin_table(pins, ids)
    inputs = {k: v for k, v in table.items() if v["direction"] == "input"}
    outputs = {k: v for k, v in table.items() if v["direction"] == "output"}
    base = _dpll_baseline(c, _DPLL_PINS_BASELINE)
    age = _baseline_age(c, base)
    devs = "/".join(str(i) for i in sorted(ids, key=str))
    lines: List[str] = []
    fed = dict(getattr(c.scope, "dpll_inputs_from_phc", {}) or {})
    if base:
        diffs = _pin_diff(base.get("pins") or {}, table)
        own = [d for d in diffs if d.split(" ", 1)[0] in fed]
        if diffs:
            where = (" — all on inputs this station's own PHC feeds, downstream of the "
                     "servo" if own and len(own) == len(diffs) else "")
            head, rest = _fit_clauses(
                f"{_plural(len(diffs), 'pin setting')} differ from the healthy baseline "
                f"{age}{where}", diffs, sep="; ", after_head=": ")
            lines += [f"changed: {d}"
                      + (f" (fed by {fed[d.split(' ', 1)[0]]}: downstream of the servo)"
                         if d.split(" ", 1)[0] in fed else "") for d in diffs]
        else:
            head = (f"the clock tree is as at the healthy baseline {age}: "
                    f"{_plural(len(inputs), 'input')}, {_plural(len(outputs), 'output')} "
                    f"on dpll {devs}")
    else:
        head = (f"no healthy baseline yet: {_plural(len(inputs), 'input')}, "
                f"{_plural(len(outputs), 'output')} on dpll {devs}")
    lines.append("inputs: " + " · ".join(
        _pin_brief(name, pin) + (" (own PHC)" if name.split(":", 1)[1] in fed else "")
        for name, pin in sorted(inputs.items(), key=_pin_order)))
    states: Dict[str, int] = {}
    for pin in outputs.values():
        for par in pin["parents"].values():
            states[par["state"]] = states.get(par["state"], 0) + 1
    lines.append(f"outputs: {len(outputs)}, " + ", ".join(
        f"{n} {state}" for state, n in sorted(states.items())))
    lines.append(f"which DPLLs: {chosen}")
    abnormal = [snap for snap in (_dpll_snapshot(d, pins) for d in mine)
                if not _normal(c, snap)]
    if c.incident_open is False and abnormal:
        lines.append("healthy baseline NOT recorded: " + "; ".join(
            f"{_dpll_name(s)} is {s.get('lock')}, not its normal "
            f"{'/'.join(_normal_states(c, s))}" for s in abnormal))
    elif _remember(c, _DPLL_PINS_BASELINE, {"pins": table}):
        lines.append("healthy baseline recorded")
    return ToolResult(EvidenceStatus.OK, "\n".join([head] + lines), detail=raw,
                      raw_bytes=len(raw))


@tool("dpll_phase_trend",
      "whether the phase or frequency of the inputs this station's DPLLs follow is moving: "
      "a few reads a second apart, as a drift",
      {},
      max_seconds=12.0)
def _dpll_phase_trend(c: ToolContext) -> ToolResult:
    """One read of a phase offset is a number; a few of them are a direction.

    The runaway of 2026-09-30 (every PHC 2.2457 % fast) showed in the DPLL as a fractional
    frequency offset — as a change, which no single read of a lock state carries. So the
    connected inputs of the station's DPLLs are read ``_TREND_SAMPLES`` times
    ``_TREND_GAP_S`` apart and their phase offset (ns) and FFO (raw, as the driver
    publishes it) reported as first, spread and slope. It measures its own seconds and says
    so; a DPLL that follows no input has nothing to trend, which is EMPTY.
    """
    budget = c.budget_s / (_TREND_SAMPLES + 2)
    listed, pins, failed, raw = _dpll_read(c, budget)
    if failed is not None:
        return failed
    mine, chosen = _station_dplls(c, listed, budget)
    if not mine:
        return ToolResult(EvidenceStatus.EMPTY,
                          f"no DPLL is known to be this station's: {chosen}", detail=raw)
    ids = {d.get("id") for d in mine}
    series: Dict[str, List[Tuple[float, Optional[float], Any]]] = {}
    texts = [raw]

    def sample(pin_list: List[dict]) -> None:
        now = c.host.uptime_s()
        for pin in pin_list:
            for par in pin.get("parent-device") or ():
                if (par.get("parent-id") in ids and par.get("direction") == "input"
                        and par.get("state") == "connected"):
                    offset = par.get("phase-offset")
                    key = f"{_pin_label(pin)} → dpll {par.get('parent-id')}"
                    series.setdefault(key, []).append(
                        (now, offset / _PHASE_SCALE if isinstance(offset, (int, float))
                         else None, pin.get("fractional-frequency-offset")))

    sample(pins or [])
    for _ in range(_TREND_SAMPLES - 1):
        c.host.sleep(_TREND_GAP_S)
        result = c.host.run(["dpll", "-j", "pin", "show"], budget)
        texts.append(result.stdout)
        more = _json_list(result.stdout, "pin") if result.ok else None
        if more is None:
            break
        sample(more)
    detail = "\n".join(texts)
    following = {d.get("id") for d in mine
                 if any(f"dpll {d.get('id')}" in key for key in series)}
    idle = [_dpll_name(_dpll_snapshot(d, [])) for d in mine if d.get("id") not in following]
    if not series:
        return ToolResult(
            EvidenceStatus.EMPTY,
            "no input is connected to this station's DPLLs, so there is no phase to "
            f"trend ({', '.join(idle)} follow nothing)", detail=detail,
            raw_bytes=len(detail))
    fed = dict(getattr(c.scope, "dpll_inputs_from_phc", {}) or {})
    lines = []
    for key, points in series.items():
        label = key.split(" → ", 1)[0]
        lines.append(_trend_line(key, points)
                     + (f" — fed by {fed[label]}: downstream of the servo, it moves when "
                        f"the PHC does" if label in fed else ""))
    if idle:
        lines.append(f"{', '.join(idle)}: no input connected, nothing to trend")
    head = lines[0] if len(lines[0].encode("utf-8")) <= HEADLINE_BYTES else (
        lines[0][:HEADLINE_BYTES - 3] + "…")
    return ToolResult(EvidenceStatus.OK, "\n".join([head] + lines[1:]
                                                   + [f"which DPLLs: {chosen}"]),
                      detail=detail, raw_bytes=len(detail))


# -- the DPLL tools' shared reads ---------------------------------------------

def _dpll_read(c: ToolContext, budget: float
               ) -> Tuple[List[dict], Optional[List[dict]], Optional[ToolResult], str]:
    """Devices and pins, or the result that says why they could not be read."""
    devices = c.host.run(["dpll", "-j", "device", "show"], budget)
    if devices.timed_out:
        return [], None, ToolResult(EvidenceStatus.TIMEOUT,
                                    "dpll device show did not finish"), ""
    if devices.returncode == 127:
        return [], None, ToolResult(
            EvidenceStatus.EMPTY,
            "this station has no dpll utility, so its clock tree cannot be read this way. "
            "On stations whose NIC has no DPLL that is expected.",
            detail=devices.stderr), ""
    if devices.returncode != 0:
        said = " ".join((devices.stderr or devices.stdout).split())[:120]
        if _NO_DPLL_KERNEL.search(said):
            return [], None, ToolResult(
                EvidenceStatus.EMPTY,
                "this kernel has no DPLL interface, so there is no clock tree to read. "
                f"That is normal on many ports and is not a fault.\n({said})",
                detail=devices.stdout + devices.stderr), ""
        return [], None, ToolResult(
            EvidenceStatus.ERROR,
            f"dpll device show failed (rc {devices.returncode}), so the clock tree is "
            f"unread: {said or 'no message'}", detail=devices.stdout + devices.stderr), ""
    listed = _json_list(devices.stdout, "device")
    if listed is None:
        return [], None, ToolResult(
            EvidenceStatus.ERROR,
            "dpll device show printed something that is not a device listing, so the "
            "clock tree is unread rather than empty", detail=devices.stdout), ""
    if not listed:
        return [], None, ToolResult(
            EvidenceStatus.EMPTY,
            "the dpll interface exists and reports no devices: this kernel or this NIC "
            "exposes no DPLL. That is normal on many ports and is not a fault.",
            detail=devices.stdout + devices.stderr), ""
    pins = c.host.run(["dpll", "-j", "pin", "show"], budget)
    pin_list = (None if pins.timed_out or pins.returncode != 0
                else _json_list(pins.stdout, "pin"))
    return listed, pin_list, None, devices.stdout + "\n" + pins.stdout


def _station_dplls(c: ToolContext, listed: List[dict],
                   budget: float) -> Tuple[List[dict], str]:
    """This station's DPLLs, and how they were chosen — in words a reader can check."""
    ids = tuple(getattr(c.scope, "dpll_clock_ids", ()) or ())
    if ids:
        mine = [d for d in listed if str(d.get("clock-id")) in ids]
        if mine:
            return mine, f"named by this station's profile (clock id {', '.join(ids)})"
        return [], (f"the profile names clock id {', '.join(ids)} and no DPLL here "
                    f"has it")
    nics = _incident_nics(c, budget)
    serials = {nic.serial for nic in nics if nic.serial is not None}
    mine = [d for d in listed if _as_int(d.get("clock-id")) in serials]
    port = "/".join(nic.name for nic in nics) or "this incident's port"
    if mine:
        return mine, f"tied to {port} by its PCIe serial number"
    why = ("its serial number is unreadable" if any(n.unread for n in nics)
           else "no clock id is its serial number"
           if serials else "it reports no serial number")
    return [], (f"the profile names none (dpll.clock_ids) and none is tied to {port} "
                f"({why})")


def _pin_label(pin: Mapping[str, Any]) -> str:
    return str(pin.get("board-label") or pin.get("package-label") or f"pin {pin.get('id')}")


def _dpll_snapshot(device: Mapping[str, Any],
                   pins: Optional[List[dict]]) -> Dict[str, Any]:
    """One DPLL as a comparable record: its lock, and the inputs it follows.

    ``inputs`` is ``None`` when the pins could not be read — unknown, never "none".
    """
    inputs: Optional[List[Dict[str, Any]]] = None if pins is None else []
    for pin in pins or ():
        for par in pin.get("parent-device") or ():
            if (par.get("parent-id") == device.get("id")
                    and par.get("direction") == "input"
                    and par.get("state") == "connected"):
                offset = par.get("phase-offset")
                inputs.append({
                    "label": _pin_label(pin), "prio": par.get("prio"),
                    "phase_ns": (round(offset / _PHASE_SCALE, 3)
                                 if isinstance(offset, (int, float)) else None),
                    "ffo": pin.get("fractional-frequency-offset")})
    if inputs is not None:
        inputs.sort(key=lambda i: (i["prio"] if isinstance(i["prio"], int) else 999,
                                   i["label"]))
    error = device.get("lock-status-error")
    return {"id": device.get("id"), "type": str(device.get("type", "?")),
            "module": str(device.get("module-name", "?")),
            "lock": str(device.get("lock-status", "?")),
            "error": "" if not error or error == "none" else str(error),
            "mode": str(device.get("mode", "?")), "inputs": inputs}


def _dpll_name(snap: Mapping[str, Any]) -> str:
    return f"{snap.get('type', '?')} (dpll {snap.get('id')})"


def _dpll_line(snap: Optional[Mapping[str, Any]], brief: bool = False) -> str:
    if not snap:
        return "absent"
    if snap.get("inputs") is None:
        what = "inputs unread"
        return (f"{_dpll_name(snap)} {snap.get('lock')} {what}" if brief else
                f"dpll {snap.get('id')} ({snap.get('module')} {snap.get('type')}): "
                f"{snap.get('lock')} — "
                f"{_DPLL_LOCK.get(snap.get('lock'), 'no meaning defined')}; {what}")
    following = snap.get("inputs") or []
    what = (f"on {following[0]['label']}"
            + (f" {following[0]['phase_ns']:+.3f} ns"
               if following[0].get("phase_ns") is not None else "")
            if following else "no input connected")
    if brief:
        return f"{_dpll_name(snap)} {snap.get('lock')} {what}"
    line = (f"dpll {snap.get('id')} ({snap.get('module')} {snap.get('type')}): "
            f"{snap.get('lock')} — {_DPLL_LOCK.get(snap.get('lock'), 'no meaning defined')}"
            f", mode {snap.get('mode')}"
            + (f", lock status error {snap['error']}" if snap.get("error") else ""))
    if following:
        line += "; following " + ", ".join(
            f"{i['label']}" + (f" prio {i['prio']}" if i.get("prio") is not None else "")
            + (f" phase {i['phase_ns']:+.3f} ns" if i.get("phase_ns") is not None else "")
            + (f" ffo {i['ffo']}" if i.get("ffo") else "")
            for i in following[:3])
    else:
        line += "; no input connected"
    return line


def _normal_states(c: ToolContext, snap: Mapping[str, Any]) -> Tuple[str, ...]:
    declared = (getattr(c.scope, "dpll_normal", {}) or {}).get(str(snap.get("type")))
    return tuple(declared) if declared else ("locked", "locked-ho-acq")


def _normal(c: ToolContext, snap: Mapping[str, Any]) -> bool:
    """Whether a DPLL is in the state this station is healthy in — the baseline's gate."""
    return snap.get("lock") in _normal_states(c, snap)


def _downstream(now: Mapping[str, Any], then: Optional[Mapping[str, Any]],
                fed: Mapping[str, str]) -> bool:
    """Whether every difference of one DPLL is about an input this station's PHC feeds.

    A lock change counts as downstream when the input the DPLL followed (then) or follows
    (now) is such an input: losing ptp1's own 1 PPS is ptp1 moving, not the DPLL failing.
    """
    if not fed or not then:
        return False
    labels = {i["label"] for i in (now.get("inputs") or []) + (then.get("inputs") or [])}
    return bool(labels) and labels <= set(fed)


def _lock_diff(now: Mapping[str, Any], then: Optional[Mapping[str, Any]]) -> List[str]:
    """What differs about one DPLL from the healthy baseline, each as a short clause."""
    if not then:
        return ["was not in the baseline"]
    out = []
    if now.get("lock") != then.get("lock"):
        out.append(f"{then.get('lock')} → {now.get('lock')}")
    if now.get("error") != then.get("error"):
        out.append(f"lock error {then.get('error') or 'none'} → {now.get('error') or 'none'}")
    if now.get("inputs") is None or then.get("inputs") is None:
        return out                       # what it follows is unread on one side
    a = [i["label"] for i in then.get("inputs") or []]
    b = [i["label"] for i in now.get("inputs") or []]
    if a[:1] != b[:1]:
        out.append(f"input {a[0] if a else 'none'} → {b[0] if b else 'none'}")
    elif a and b:
        p0 = (then["inputs"][0].get("phase_ns"), now["inputs"][0].get("phase_ns"))
        if None not in p0 and abs(p0[1] - p0[0]) > _PHASE_MOVED_NS:
            out.append(f"phase on {b[0]} {p0[0]:+.3f} → {p0[1]:+.3f} ns")
        f0 = (then["inputs"][0].get("ffo"), now["inputs"][0].get("ffo"))
        if f0[0] != f0[1]:
            out.append(f"ffo on {b[0]} {f0[0]} → {f0[1]}")
    return out


def _pin_table(pins: List[dict], ids: Set[Any]) -> Dict[str, Dict[str, Any]]:
    """Every pin of these DPLLs as comparable settings, keyed by id and label."""
    out: Dict[str, Dict[str, Any]] = {}
    for pin in pins:
        parents = {str(p.get("parent-id")): {"state": str(p.get("state", "?")),
                                             "prio": p.get("prio"),
                                             "direction": str(p.get("direction", "?"))}
                   for p in pin.get("parent-device") or () if p.get("parent-id") in ids}
        if not parents:
            continue
        directions = {p["direction"] for p in parents.values()}
        out[f"{pin.get('id')}:{_pin_label(pin)}"] = {
            "type": str(pin.get("type", "?")), "frequency": pin.get("frequency"),
            "esync": pin.get("esync-frequency"),
            "direction": directions.pop() if len(directions) == 1 else "mixed",
            "parents": parents}
    return out


def _pin_order(item: Tuple[str, Mapping[str, Any]]) -> Tuple[int, str]:
    head = item[0].split(":", 1)[0]
    return (int(head) if head.isdigit() else 999, item[0])


def _pin_brief(name: str, pin: Mapping[str, Any]) -> str:
    label = name.split(":", 1)[1]
    per = ", ".join(f"dpll {dev} {p['state'].upper() if p['state'] == 'connected' else p['state']}"
                    + (f" p{p['prio']}" if p.get("prio") is not None else "")
                    for dev, p in sorted(pin["parents"].items()))
    return f"{label} [{per}]"


def _pin_diff(then: Mapping[str, Any], now: Mapping[str, Any]) -> List[str]:
    out = []
    for name in sorted(set(then) | set(now), key=lambda n: _pin_order((n, {}))):
        label = name.split(":", 1)[1]
        a, b = then.get(name), now.get(name)
        if a is None:
            out.append(f"{label} appeared")
            continue
        if b is None:
            out.append(f"{label} is gone")
            continue
        for key, word in (("frequency", "frequency"), ("esync", "esync")):
            if a.get(key) != b.get(key):
                out.append(f"{label} {word} {a.get(key)} → {b.get(key)}")
        for dev in sorted(set(a["parents"]) | set(b["parents"])):
            pa, pb = a["parents"].get(dev), b["parents"].get(dev)
            if pa is None or pb is None:
                out.append(f"{label} → dpll {dev} {'added' if pa is None else 'removed'}")
                continue
            for key in ("state", "prio", "direction"):
                if pa.get(key) != pb.get(key):
                    out.append(f"{label} → dpll {dev} {key} {pa.get(key)} → {pb.get(key)}")
    return out


def _trend_line(key: str, points: List[Tuple[float, Optional[float], Any]]) -> str:
    phases = [(t, p) for t, p, _ in points if p is not None]
    ffos = [f for _, _, f in points if f is not None]
    span = points[-1][0] - points[0][0] if len(points) > 1 else 0.0
    if not phases:
        line = f"{key}: no phase offset reported"
    else:
        values = [p for _, p in phases]
        slope = ((phases[-1][1] - phases[0][1]) / (phases[-1][0] - phases[0][0])
                 if len(phases) > 1 and phases[-1][0] > phases[0][0] else 0.0)
        line = (f"{key}: phase {values[-1]:+.3f} ns, spread {max(values) - min(values):.3f} "
                f"ns over {span:.1f} s ({len(points)} reads), drift {slope:+.3f} ns/s")
    if ffos:
        line += (f", ffo {ffos[-1]}" if len(set(map(str, ffos))) == 1
                 else f", ffo {ffos[0]} → {ffos[-1]} (moving)")
    return line


def _dpll_baseline(c: ToolContext, name: str) -> Optional[Dict[str, Any]]:
    raw = c.host.state_read(name)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _remember(c: ToolContext, name: str, body: Dict[str, Any]) -> bool:
    """Keep this read as the healthy baseline — only on a station with no incident open."""
    if c.incident_open is not False:
        return False
    record = dict(body, at_mono_s=round(c.host.uptime_s(), 1), boot_id=c.scope.boot_id)
    return c.host.state_write(name, json.dumps(record, sort_keys=True))


def _baseline_age(c: ToolContext, base: Optional[Mapping[str, Any]]) -> str:
    if not base:
        return ""
    if base.get("boot_id") and c.scope.boot_id and base["boot_id"] != c.scope.boot_id:
        return "(from a previous boot)"
    at = base.get("at_mono_s")
    if not isinstance(at, (int, float)):
        return ""
    return f"({_age(max(0.0, c.host.uptime_s() - at))} ago)"


#: Every process that can write the system clock, and after it the ones that write a PHC.
#: Looked for by the name the kernel keeps (``comm``, cut at 15 characters — which is how
#: ``systemd-timesyncd`` appears in the table), so nothing about how one was started is
#: read. A second phc2sys is a second writer: two of them on one clock contest it exactly
#: as chronyd and phc2sys do.
_SYSTEM_CLOCK_WRITERS = ("phc2sys", "chronyd", "ntpd", "systemd-timesyncd")
_PHC_WRITERS = ("ptp4l", "ts2phc")
_WRITES = {"phc2sys": "the system clock (or a PHC)", "ptp4l": "its port's PHC",
           "ts2phc": "a PHC"}


@tool("time_sync_status",
      "what else on this station is allowed to steer the system clock: NTP, chrony, or "
      "systemd's own time synchronisation — and every process that can write the system "
      "clock or a PHC (a second phc2sys included), by name, pid, start and policy",
      {},
      max_seconds=10.0)
def _time_sync_status(c: ToolContext) -> ToolResult:
    """Who else is writing to CLOCK_REALTIME, which is a question only about phc2sys.

    ``ptp4l`` steers a PHC that nothing else touches. ``phc2sys`` steers the system
    clock, and so does chrony, and so does ntpd, and so does systemd-timesyncd — and two
    of them at once produce exactly what an out-of-budget offset looks like: a servo that
    corrects, is corrected against, and never settles. The log of either daemon shows
    the symptom and can never show the cause.

    ``systemd-timesyncd`` is deliberately not looked for with ``pgrep -x``: the name is
    16 characters, ``pgrep`` matches only the first 15 and answers with a warning and a
    non-zero status, which reads exactly like "not running". The writers come from one
    read of the process table instead, by the name the kernel keeps, and ``timedatectl``'s
    own ``NTP=`` field still counts as a writer when the table does not list one.

    A contest goes FIRST and naming the other daemon is the whole of it. This used to end
    with it: the flags, then a sentence saying that a kernel synchronised without systemd
    "is normally phc2sys, and it is expected", then the daemon list, then the reading. On a
    summary cut to a few hundred bytes — the share a full bundle leaves — an analyst read
    the reassurance and never reached the contest it was reassuring them about. So the
    reassurance is now printed only when nothing contests the clock, which is the only
    state it is true in.

    Every writer is then listed by name, pid, start and scheduling policy — the PHC's too,
    because a ts2phc or a second ptp4l steering the PHC phc2sys copies from is the same
    kind of contest one clock further down. Observation only, and never an argument list.
    """
    shown = c.host.run(["timedatectl", "show"], c.budget_s / 2)
    values: Dict[str, str] = {}
    for line in shown.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    unread = ("" if shown.ok and values else
              "timedatectl did not finish" if shown.timed_out else
              f"timedatectl unreadable (rc {shown.returncode})")
    table, table_error = _process_table(c)
    if unread and table_error:
        return ToolResult(EvidenceStatus.ERROR,
                          f"who writes this station's clocks is not known: {unread}, and "
                          f"the process table could not be read ({table_error})",
                          detail=shown.stdout + shown.stderr)

    writers = [(name, row) for name in (*_SYSTEM_CLOCK_WRITERS, *_PHC_WRITERS)
               for row in table if _named(row.comm, name)]
    system = [(name, row) for name, row in writers if name in _SYSTEM_CLOCK_WRITERS]
    ntp = values.get("NTP")
    synced = values.get("NTPSynchronized")
    flags = (f"systemd time synchronisation: NTP={ntp or 'unknown'}, "
             f"NTPSynchronized={synced or 'unknown'}, "
             f"LocalRTC={values.get('LocalRTC', 'unknown')}, "
             f"timezone {values.get('Timezone', 'unknown')}")
    timesyncd_on = ntp == "yes" and not any(name == "systemd-timesyncd"
                                            for name, _ in system)
    contested = len(system) + (1 if timesyncd_on else 0) > 1

    if table_error:
        lead = (f"which processes write the clock is not known: the process table could "
                f"not be read ({table_error})"
                + ("; systemd time synchronisation is on (NTP=yes)" if ntp == "yes"
                   else ""))
    elif contested:
        named = _writers_named(system) + (
            ["systemd time synchronisation is on (NTP=yes)"] if timesyncd_on else [])
        lead = "MORE than one process may write the system clock: " + ", beside ".join(
            named)
    elif system or timesyncd_on:
        one = (_writers_named(system) or ["systemd time synchronisation (NTP=yes)"])[0]
        present = {name for name, _ in system} | (
            {"systemd-timesyncd"} if timesyncd_on else set())
        lead = (f"one process may write the system clock: {one}; no "
                + _or_list([name for name in _SYSTEM_CLOCK_WRITERS if name not in present])
                + " process is running")
    else:
        lead = ("nothing in the process table writes the system clock: no "
                + _or_list(list(_SYSTEM_CLOCK_WRITERS)) + " process is running")
    parts = [lead + (f"; {unread}" if unread else "")]
    if contested:
        parts.append("two steering loops on one clock cannot settle, and in a servo's own "
                     "log that is indistinguishable from a servo misbehaving")
    for name, row in writers[:6]:
        state, started_s = _proc_stat(c, row.pid)
        inside = (started_s is not None
                  and c.scope.window_from_mono_s <= started_s <= c.scope.window_to_mono_s)
        parts.append(f"{name} pid {row.pid}: may write "
                     f"{_WRITES.get(name, 'the system clock')}"
                     + (f"; started at {started_s:.1f} s since boot"
                        + (" — INSIDE this incident's window" if inside else "")
                        if started_s is not None else "; start time unreadable")
                     + f"; {_policy_name(row)}"
                     + (f"; {_state_word(state)}" if state in _NOT_WORKING else ""))
    if len(writers) > 6:
        parts.append(f"and {len(writers) - 6} more clock-writing processes")
    if not unread:
        parts.append(flags)
        if not contested and synced == "yes" and ntp == "no":
            parts.append("NTPSynchronized=yes with NTP=no means something OTHER than "
                         "systemd told the kernel the clock is synchronised — on this "
                         "pipeline's stations that is normally phc2sys, and it is "
                         "expected.")
    detail = "\n".join([shown.stdout.rstrip(), *(
        f"{row.pid} {row.ppid} {row.policy} {row.rtprio} {row.comm}"
        for _, row in writers)])
    return ToolResult(EvidenceStatus.OK, "\n".join(parts), detail=detail,
                      raw_bytes=len(detail))


def _writers_named(system: List[Tuple[str, _Proc]]) -> List[str]:
    """System-clock writers in the words the headline uses: a count when one name runs
    twice, and the daemon that is not phc2sys named as RUNNING, since it is the one a
    reader of a phc2sys log does not expect."""
    named: List[str] = []
    for name in _SYSTEM_CLOCK_WRITERS:
        pids = [row.pid for found, row in system if found == name]
        if len(pids) > 1:
            named.append(f"{len(pids)} {name} processes (pids {', '.join(pids[:3])})")
        elif pids and name == "phc2sys":
            named.append(f"phc2sys (pid {pids[0]})")
        elif pids:
            named.append(f"{name} IS running (pid {pids[0]})")
    # The unexpected writer first: it is the news, and the headline is read from the left.
    return sorted(named, key=lambda said: said.startswith("phc2sys"))


def _or_list(names: List[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


#: The kernel modules whose build decides how this station keeps time: Intel's NIC
#: drivers that carry a PHC, and the DPLL drivers under them. Read from ``/sys/module``
#: rather than with ``modinfo``, which reads the module FILE on disk — the version that
#: will load next boot, not the one running now, and the two differ on exactly the station
#: somebody just upgraded.
_PTP_MODULES = ("ice", "i40e", "igc", "igb", "ixgbe",
                "zl3073x", "zl3073x_i2c", "zl3073x_spi", "ptp_ocp")

#: Drivers that register a devlink device for a clock chip rather than for a NIC. Their
#: firmware and configuration are what a DPLL's behaviour is built from, and ``dpll``
#: shows the lock state without them.
_DPLL_DRIVERS = re.compile(r"^(?:zl3073x|ptp_ocp)")

#: What a taint letter on a module says about its build, in ``/sys/module/*/taint``.
_TAINT = {"O": "out-of-tree", "E": "unsigned", "P": "proprietary", "C": "staging"}

#: The ``devlink dev info`` versions worth a clause, in reading order, with the names a PTP
#: engineer uses for them. ``fw.psid.api`` is the NVM version ``ethtool -i`` prints first,
#: ``fw.app`` the DDP package the ice driver loaded, ``fw.cgu`` the clock generation unit
#: of an E810-T; ``fw`` and ``custom_cfg`` are a zl3073x's own firmware and the
#: configuration programmed into it.
_FW_FIELDS = (("board.id", "board"), ("asic.id", "asic"), ("asic.rev", "rev"),
              ("fw.psid.api", "NVM"), ("fw.bundle_id", "EETRACK"),
              ("fw.mgmt", "fw.mgmt"), ("fw.undi", "UNDI"), ("fw.app", "DDP"),
              ("fw.netlist", "netlist"), ("fw.cgu", "CGU"),
              ("fw", "fw"), ("custom_cfg", "config"))

#: How many of the incident's ports are read in full, and how many other cards share
#: one line: a board with four quad-port cards is sixteen devlink devices.
_DRIVER_PORTS = 2
_OTHER_CARDS_KEPT = 3

#: What another card's clause keeps: enough to see that it runs a different image.
_BRIEF_FIELDS = frozenset({"board.id", "fw.psid.api", "fw.app", "fw.netlist", "fw.cgu",
                           "fw"})


@tool("ptp_driver_inventory",
      "which kernel, NIC driver, firmware (NVM, DDP, netlist) and DPLL driver builds "
      "this station is running, and which of them the incident's ports use",
      {},
      max_seconds=8.0)
def _ptp_driver_inventory(c: ToolContext) -> ToolResult:
    """The builds underneath every other measurement: what is RUNNING, not what is installed.

    Asked on every record rather than when a rule calls for it. A driver version is not
    evidence of a fault and this tool never says it is one; it is the fact every reading
    of a timing incident is conditional on, and the one an engineer reading a report a
    week later can no longer recover from the station — which may have been upgraded,
    rebooted or reflashed in between. A report that names a cause without it cannot be
    compared with the next station's.

    Running versus stored is the one comparison made: a card whose flash holds a different
    image from the one it booted is said to, as an observation. Nothing is graded.
    """
    budget = c.budget_s / 6
    raw: List[str] = []
    release = (c.host.read("/proc/sys/kernel/osrelease") or "").strip()

    ports: List[Dict[str, str]] = []
    for iface in c.scope.interfaces[:_DRIVER_PORTS]:
        info = c.host.run(["ethtool", "-i", iface], budget)
        raw.append(f"$ ethtool -i {iface}\n{info.stdout}{info.stderr}")
        fields = _colon_fields(info.stdout) if info.ok else {}
        stamping = c.host.run(["ethtool", "-T", iface], budget)
        phc = re.search(r"PTP Hardware Clock:\s*(\S+)", stamping.stdout or "")
        fields["iface"] = iface
        fields["phc"] = (f"/dev/ptp{phc.group(1)}" if phc and phc.group(1).isdigit()
                         else "none" if phc else "")
        if not info.ok:
            fields["unread"] = ("ethtool did not finish" if info.timed_out
                                else "no ethtool on this station"
                                if info.returncode == 127
                                else f"ethtool -i failed (rc {info.returncode})")
        ports.append(fields)
    port_pci = {p.get("bus-info", "") for p in ports} - {""}
    port_pci |= set(c.scope.pci_addresses)

    devlink = c.host.run(["devlink", "-j", "dev", "info"], budget)
    raw.append(f"$ devlink -j dev info\n{devlink.stdout}{devlink.stderr}")
    devices = _devlink_info(devlink.stdout) if devlink.ok else {}
    devlink_note = ("" if devlink.ok
                    else "devlink did not finish" if devlink.timed_out
                    else "no devlink on this station" if devlink.returncode == 127
                    else f"devlink dev info failed (rc {devlink.returncode})")

    wanted = list(_PTP_MODULES)
    for port in ports:
        module = port.get("driver", "").replace("-", "_")
        if module and module not in wanted:
            wanted.append(module)
    modules = [m for m in (_module_state(c, name) for name in wanted) if m]

    lines: List[str] = []
    if modules:
        lines.append("modules: " + "; ".join(m["text"] for m in modules))
    else:
        lines.append(f"/sys/module has no entry for any of {', '.join(_PTP_MODULES)}: "
                     f"not loaded, built in without parameters, or this tool cannot "
                     f"see the host's /sys")
    for port in ports:
        device = devices.get(f"pci/{port.get('bus-info', '')}")
        lines.append(_port_line(port, device))
        moved = _stored_differs(device)
        if moved:
            lines.append(f"    {port['iface']}'s flash holds a different image from the "
                         f"one running: {moved}")
    for pci in sorted(set(c.scope.pci_addresses)
                      - {p.get("bus-info", "") for p in ports}):
        if f"pci/{pci}" in devices:
            lines.append(f"{pci}: {_fw_text(devices[f'pci/{pci}'])}")
    clocks = [(name, dev) for name, dev in devices.items()
              if _DPLL_DRIVERS.match(str(dev.get("driver", "")).replace("-", "_"))]
    for name, dev in clocks:
        lines.append(f"DPLL {name}: {dev.get('driver', '?')}, {_fw_text(dev)}")
    others = _other_cards(devices, port_pci, {name for name, _ in clocks})
    if others:
        shown = others[:_OTHER_CARDS_KEPT]
        lines.append("other cards: " + "; ".join(shown)
                     + (f"; {len(others) - len(shown)} more in the detail"
                        if len(others) > len(shown) else ""))
    if devlink_note:
        lines.append(f"firmware unread: {devlink_note}. The versions above are the "
                     f"drivers' own; the cards' firmware is unknown, not absent.")

    lines.insert(0, _inventory_headline(release, ports, devices, modules, clocks))
    status = (EvidenceStatus.OK if modules or ports or devices
              else EvidenceStatus.EMPTY)
    detail = "\n".join(raw)
    return ToolResult(status, "\n".join(lines), detail=detail,
                      raw_bytes=len(detail))


def _colon_fields(text: str) -> Dict[str, str]:
    """``key: value`` lines, as ``ethtool -i`` prints them."""
    out: Dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            out[key.strip()] = value.strip()
    return out


def _devlink_info(text: str) -> Dict[str, Dict[str, Any]]:
    """``devlink -j dev info`` by device handle (``pci/0000:13:00.0``, ``i2c/…``); empty
    when it is not the JSON expected."""
    try:
        data = json.loads(text or "{}")
    except ValueError:
        return {}
    info = data.get("info") if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return {}
    return {name: dev for name, dev in info.items() if isinstance(dev, dict)}


def _versions(device: Optional[Mapping[str, Any]], kind: str) -> Dict[str, str]:
    versions = (device or {}).get("versions")
    block = versions.get(kind) if isinstance(versions, dict) else None
    return ({str(k): str(v) for k, v in block.items()}
            if isinstance(block, dict) else {})


def _fw_text(device: Optional[Mapping[str, Any]], brief: bool = False) -> str:
    """A device's identity and running firmware, by the names in ``_FW_FIELDS``."""
    known = {**_versions(device, "fixed"), **_versions(device, "running")}
    parts = []
    for key, label in _FW_FIELDS:
        value = known.get(key)
        if not value or (brief and key not in _BRIEF_FIELDS):
            continue
        if key == "fw.app" and not brief:
            name = known.get("fw.app.name")
            value = f"{value}" + (f" ({name})" if name else "")
        parts.append(f"{label} {value}")
    return ", ".join(parts) or "no firmware versions reported"


def _stored_differs(device: Optional[Mapping[str, Any]]) -> str:
    running, stored = _versions(device, "running"), _versions(device, "stored")
    moved = [f"{key} running {running[key]}, stored {value}"
             for key, value in stored.items()
             if key in running and running[key] != value]
    return "; ".join(moved)


def _module_state(c: ToolContext, name: str) -> Optional[Dict[str, str]]:
    """One module as the running kernel holds it, or ``None`` when it is not there."""
    base = f"/sys/module/{name}"
    state = c.host.read(f"{base}/initstate")
    version = (c.host.read(f"{base}/version") or "").strip()
    srcversion = (c.host.read(f"{base}/srcversion") or "").strip()
    if state is None and not version and not srcversion:
        # A built-in driver has a /sys/module entry only when it takes parameters, so
        # this is "not loaded" or "built in without parameters" — both mean no
        # separately built module to version.
        return None
    taint = (c.host.read(f"{base}/taint") or "").strip()
    build = ("built in" if state is None
             else ", ".join(_TAINT.get(letter, f"taint {letter}") for letter in taint)
             or "in-tree")
    text = f"{name} {version} {build}" if version else f"{name} {build}"
    if srcversion and version:
        text += f" (srcversion {srcversion})"
    if state is not None and state.strip() != "live":
        text += f", {state.strip()}"
    return {"name": name, "version": version, "build": build, "text": text}


def _port_line(port: Mapping[str, str], device: Optional[Mapping[str, Any]]) -> str:
    pci = port.get("bus-info", "")
    where = f"{port['iface']}{f' ({pci})' if pci else ''}"
    if port.get("unread"):
        return f"{where}: driver unread, {port['unread']}"
    line = f"{where}: {port.get('driver', '?')} {port.get('version', '')}".rstrip()
    # The driver's one-string rendering of the firmware, only when devlink has not
    # broken it down: on ice it is NVM, EETRACK and UNDI, said again.
    line += (f", {_fw_text(device)}" if device is not None
             else f", firmware-version \"{port.get('firmware-version', '')}\"")
    if port.get("phc"):
        line += f", PHC {port['phc']}"
    return line


def _other_cards(devices: Mapping[str, Mapping[str, Any]], ours: Set[str],
                 clocks: Set[str]) -> List[str]:
    """Every other card in one clause each: its functions share a firmware, so per card."""
    cards: Dict[str, List[str]] = {}
    texts: Dict[str, str] = {}
    our_cards = {pci.rsplit(".", 1)[0] for pci in ours}
    for name, dev in sorted(devices.items()):
        if name in clocks or not name.startswith("pci/"):
            continue
        pci = name[len("pci/"):]
        card = pci.rsplit(".", 1)[0]
        if pci in ours or card in our_cards:
            continue
        cards.setdefault(card, []).append(pci)
        texts.setdefault(card, f"{card} {dev.get('driver', '?')} "
                               f"{_fw_text(dev, brief=True)}")
    return [texts[card] for card in cards]


def _inventory_headline(release: str, ports: List[Mapping[str, str]],
                        devices: Mapping[str, Mapping[str, Any]],
                        modules: List[Mapping[str, str]],
                        clocks: List[Tuple[str, Mapping[str, Any]]]) -> str:
    """The builds in one line, the incident's own port first: an inventory, not a verdict."""
    by_name = {m["name"]: m for m in modules}
    clauses: List[str] = []
    for port in ports:
        driver = port.get("driver", "")
        if not driver:
            continue
        build = by_name.get(driver.replace("-", "_"), {}).get("build", "")
        running = _versions(devices.get(f"pci/{port.get('bus-info', '')}"), "running")
        clause = f"{port['iface']}: {driver} {port.get('version', '')}".rstrip()
        if build and build not in ("in-tree", "built in"):
            clause += f" ({build})"
        for key, label in (("fw.psid.api", "NVM"), ("fw.app", "DDP")):
            if running.get(key):
                clause += f", {label} {running[key]}"
        clauses.append(clause)
    for _, dev in clocks:
        running = _versions(dev, "running")
        clauses.append(f"DPLL {dev.get('driver', '?')}"
                       + (f" fw {running['fw']}" if running.get("fw") else ""))
    if not clauses:
        clauses = [m["text"].split(" (srcversion")[0] for m in modules]
    line, _ = _fit_clauses(f"kernel {release or 'unread'}", clauses, sep="; ",
                           after_head="; ")
    return line
