# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Turning linuxptp lines into events, and admitting when they were not understood.

Ingest is where a detector most easily becomes confidently wrong, because a log it
cannot read looks exactly like a log with nothing wrong in it. Two defences here.

The first is that the daemon and its timestamp are located by SEARCHING the line
rather than by anchoring at its start. The same daemon appears as
``ptp4l[1234.567]: ...`` when it writes to a file, as ``ptp4l: [1234.567] ...`` when
journald renders it, and behind a date, a hostname, a priority or a container stream
marker depending on who collected it. Anchoring at the start of the line is why a
1.4 M-line real capture once landed in the "not a PTP log" bucket.

The second is that a line which is not understood is counted, not ignored. ``OTHER``
means "a daemon said something this parser does not grade" and ``UNPARSED`` means
"this was not a daemon line at all"; only the second kind, in quantity, means the
detector is reading the wrong file, and the two must not be summed.
"""
from __future__ import annotations

import dataclasses
import enum
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple


class EventKind(str, enum.Enum):
    SAMPLE = "sample"          # one servo measurement, gradeable
    SUMMARY = "summary"        # rms/max over an interval; no servo state in it
    PORT_STATE = "port_state"  # a port transition, with the reason the daemon gave
    NOTICE = "notice"          # a named event worth counting
    CONFIG = "config"          # the daemon quoting its own configuration
    OTHER = "other"            # daemon line, not graded
    UNPARSED = "unparsed"      # no daemon and no timestamp found


@dataclass(frozen=True)
class Event:
    mono_s: Optional[float]
    process: str
    kind: EventKind
    line: str
    fields: Mapping[str, Any] = field(default_factory=dict)
    notice: str = ""
    #: Which process of that daemon wrote it, where the line says: the ``message_tag`` a
    #: multi-instance deployment prints (``[ptp4l.0.config]``, its log level stripped), else
    #: the pid a syslog or journald rendering carries. Empty when the line names neither,
    #: which is every line a daemon writes to its own file without a tag.
    instance: str = ""
    #: The pid alone, kept apart from ``instance``: a tag names a configuration and lives
    #: across restarts, a pid names a process and does not.
    pid: str = ""


#: The longest line any pattern here is run over. A real linuxptp line is under 200
#: characters; what is longer is a collector gluing lines together or a binary file, and
#: a search over it costs time proportional to its length for no event at all.
MAX_LINE_CHARS = 4096

# The daemon and its monotonic stamp, in any of the three renderings, anywhere in the
# line. Everything before the match is transport wrapping and is dropped from the quoted
# text: what the record cites should be the daemon's words, not the collector's.
#
#   ptp4l[1234.567]: body                       the daemon writing its own file
#   host phc2sys: [1234.567] body               journald, identifier without a pid
#   Sep 11 10:00:00 host ptp4l[4321]: [1234.567] body   syslog/journald with the pid
#
# The name may only START where a name can start — the beginning of the line or after
# something that is not part of one — and is at most 64 characters, so a search over a
# line that holds no daemon costs one step per character rather than one per pair.
_HEAD = re.compile(
    r"(?<![\w.+-])(?P<proc>[A-Za-z][\w.+-]{0,63})"
    r"(?:\[(?P<stamp_a>\d+\.\d+)\]\s*:"
    r"|(?:\[(?P<pid>\d+)\])?:\s*\[(?P<stamp_b>\d+\.\d+)\])"
    r"\s*(?P<body>.*)$"
)

#: A ``message_tag`` at the front of the daemon's words. linuxptp prints the configured
#: tag verbatim before the message, and deployments that run several instances of one
#: daemon set it so the instances can be told apart; the ``:6`` some builds append is the
#: line's log level, not part of the name.
_TAG = re.compile(r"^\[(?P<tag>[^\]\s:]{1,64})(?::\d+)?\]\s*")


def _capped(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS]


def body_of(line: str) -> str:
    """The daemon's own words, with its name and stamp taken off the front.

    Shared with anything that groups lines by what they SAY: ``line`` on an event still
    carries ``ptp4l[1234.567]:`` because a quoted line has to be placeable on the
    timeline, and a second regex for taking it off again would be a second definition of
    what a daemon's line looks like — the one thing in this module that has already cost
    a 1.4 M-line capture. Falls back to the whole line, so a caller never has to check.
    """
    line = _capped(line)
    head = _HEAD.search(line)
    return head.group("body").strip() if head else line.strip()


_MASTER_OFFSET = re.compile(
    r"master offset\s+(?P<offset_ns>-?\d+)\s+s(?P<servo>\d)\s+"
    r"freq\s+(?P<freq_ppb>[-+]?\d+)(?:\s+path delay\s+(?P<delay_ns>-?\d+))?")
_PHC_OFFSET = re.compile(
    r"(?P<clock>\S+)\s+(?:phc|sys) offset\s+(?P<offset_ns>-?\d+)\s+s(?P<servo>\d)\s+"
    r"freq\s+(?P<freq_ppb>[-+]?\d+)(?:\s+delay\s+(?P<delay_ns>-?\d+))?")
# One line per summary_interval, and it has no servo state: a detector that greps
# these for lock will never find it, which is how a locked station was once graded
# as never having locked.
_SUMMARY = re.compile(
    r"rms\s+(?P<rms_ns>\d+)\s+max\s+(?P<max_ns>\d+)\s+"
    r"freq\s+(?P<freq_ppb>[-+]?\d+)\s+\+/-\s+(?P<freq_dev_ppb>\d+)"
    r"(?:\s+delay\s+(?P<delay_ns>-?\d+)\s+\+/-\s+(?P<delay_dev_ns>\d+))?")
_PORT_STATE = re.compile(
    r"port\s+(?P<port>\d+)(?:\s+\((?P<iface>[^)]+)\))?:\s+"
    r"(?P<from_state>[A-Z_]+) to (?P<to_state>[A-Z_]+) on (?P<reason>\S+)")

#: Named events, in the order they are tried. Each becomes a counter the rules can
#: read; the captured groups become fields on the event.
#:
#: THE SAME EVENT HAS TWO SPELLINGS, and which one a station writes depends on its log
#: level, not on its health. At the default level linuxptp names an announce receipt
#: timeout only as the REASON on a port transition
#: (``SLAVE to LISTENING on ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES`` on a slave-only port,
#: ``SLAVE to MASTER`` on one that may serve); run with ``-l 7`` it
#: also prints the lower-case ``port 1 (eth0): announce timeout`` on every expiry, and a
#: port that is merely LISTENING prints ONLY that — there is no transition to carry the
#: reason. On the station this was measured on, 29 of those lines in one 215 s fault
#: were classified as ungraded prose, so the reference-loss rule counted zero timeouts
#: and no rule fired on a daemon that was announcing its own blindness once a second.
#: Matching both spellings is not redundancy; the second is the only one a stuck
#: LISTENING port emits.
_NOTICES: Tuple[Tuple[str, re.Pattern], ...] = (
    ("announce_timeout",
     re.compile(r"ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES|announce timeout")),
    ("fault_detected", re.compile(r"(?:SYNCHRONIZATION_FAULT|FAULT_DETECTED)")),
    ("tx_timestamp_timeout",
     re.compile(r"timed out while polling for tx timestamp")),
    # linuxptp's clockcheck, both of its complaints: the clock moved further than the
    # daemon's own corrections allow, or its frequency is not the one the daemon set —
    # somebody else adjusted it. Either way the daemon resets its servo on it.
    ("clock_step", re.compile(r"clock (?:jumped|stepped)|step of"
                              r"|clock frequency changed unexpectedly")),
    ("master_selected",
     re.compile(r"selected best master clock\s+(?P<master>[\w.]+)")),
    ("foreign_master", re.compile(r"new foreign master\s+(?P<master>[\w.]+)")),
    # "I am my own reference." The BMCA ran and the best clock it could find was the
    # local oscillator, which is the daemon stating in one line what a rule otherwise
    # has to infer from the absence of everything else. A slave-only clock prints this
    # and then stays LISTENING, so it never reaches the grandmaster-role line below.
    ("local_clock_best",
     re.compile(r"selected local clock\s+(?P<master>[\w.]+) as best master")),
    ("grandmaster_role", re.compile(r"assuming the grand master role")),
    # phc2sys -w with no synchronised ptp4l to take time from. Alive, printing once a
    # second, and producing no samples: the difference between a daemon that died and
    # one that is waiting, which is the whole diagnosis in a two-daemon station.
    ("waiting_for_source", re.compile(r"[Ww]aiting for (?P<source>ptp4l|source)")),
    ("link_change", re.compile(r"link (?P<link>up|down)")),
    ("unknown_peer", re.compile(r"(?:unknown|unexpected) (?:peer|message)")),
)

#: WHAT IS DELIBERATELY NOT A NOTICE, and the measurement that settled it. Of the 3025
#: lines ``-l 7`` wrote during one wrong-domain injection, 1221 end up ``OTHER``, and three
#: shapes account for 1162 of those. All three read like faults; all three must stay
#: ungraded:
#:
#: ``port 1 (enp27s0f0np0): delay timeout`` — 572 lines, 10 of which fall inside a 240 s
#: outage. It is the delay-request state machine ticking on a HEALTHY station at better
#: than one a second, so a rule counting it would fire hardest where nothing is wrong.
#:
#: ``received link status notification`` (17) and ``interface index 7 is up`` (12) — every
#: one sits on a ptp4l start-up or on a port re-reading its link, none on a link that went
#: down. Graded as link events they would report a flap at every restart, and a restart
#: already has a rule of its own.
#:
#: ``delay   filtered   412   raw   470`` — 561 lines; the debug spelling of a number the
#: ``master offset`` line already carries, and the sample path grades that one. Note the
#: run of spaces: a pattern written with single spaces silently matches none of them.
#:
#: The point of writing this down is that "the detector ignores 1221 lines" is a
#: defect-shaped fact, and the fix for it looks obvious right up until the lines are
#: counted against health rather than read for menace.


class Parser:
    """Line in, event out. Holds only the config patterns the profile supplied."""

    def __init__(self, config_patterns: Iterable[str] = ()) -> None:
        self._config = tuple(re.compile(p) for p in config_patterns)

    def parse(self, raw: str) -> Event:
        raw = _capped(raw)
        head = _HEAD.search(raw)
        if not head:
            return Event(None, "", EventKind.UNPARSED, raw.strip())
        stamp = head.group("stamp_a") or head.group("stamp_b")
        proc = head.group("proc")
        body = head.group("body").strip()
        line = raw[head.start():].strip()
        mono = float(stamp)
        pid = head.group("pid") or ""
        tag = _TAG.match(body)
        event = self._classify(mono, proc, body, line)
        instance = tag.group("tag") if tag else pid
        if instance or pid:
            event = dataclasses.replace(event, instance=instance, pid=pid)
        return event

    def parse_all(self, lines: Iterable[str]) -> Iterator[Event]:
        for raw in lines:
            if raw.strip():
                yield self.parse(raw)

    def _classify(self, mono: float, proc: str, body: str, line: str) -> Event:
        for pattern, kind in ((_MASTER_OFFSET, EventKind.SAMPLE),
                              (_PHC_OFFSET, EventKind.SAMPLE),
                              (_SUMMARY, EventKind.SUMMARY),
                              (_PORT_STATE, EventKind.PORT_STATE)):
            m = pattern.search(body)
            if m:
                fields = _numeric(m.groupdict())
                # A transition's REASON is the same named event as the line that reports
                # it on its own, and at the default log level it is the ONLY place the
                # event is named: ``SLAVE to LISTENING on ANNOUNCE_RECEIPT_TIMEOUT_EXPIRES``
                # is how a station that is not running ``-l 7`` says it lost its master.
                # Matched first as a transition, the reason was never counted.
                notice = (_notice_for(str(fields.get("reason", "")))
                          if kind is EventKind.PORT_STATE else "")
                return Event(mono, proc, kind, line, fields, notice=notice)
        for name, pattern in _NOTICES:
            m = pattern.search(body)
            if m:
                fields = _numeric(m.groupdict())
                port = _PORT_PREFIX.match(_TAG.sub("", body, count=1))
                if port:
                    fields.setdefault("port", int(port.group("port")))
                    if port.group("iface"):
                        fields.setdefault("iface", port.group("iface"))
                return Event(mono, proc, EventKind.NOTICE, line, fields, notice=name)
        for pattern in self._config:
            m = pattern.search(body)
            if m:
                return Event(mono, proc, EventKind.CONFIG, line, m.groupdict())
        return Event(mono, proc, EventKind.OTHER, line)


#: The port a notice is about, where the daemon says: ``port 1 (eth0): announce timeout``.
_PORT_PREFIX = re.compile(r"port\s+(?P<port>\d+)\b(?:\s+\((?P<iface>[^)\s]{1,64})\))?")

#: The notices a port transition can carry as its reason. Only the ones that name an
#: event: ``INIT_COMPLETE`` and ``RS_SLAVE`` are the state machine's own bookkeeping.
#: Whether a timeout LOST anything depends on the state the port left, which is the
#: window's to judge: see ``window._took_the_role``.
_REASON_NOTICES = ("announce_timeout", "fault_detected")


def _notice_for(reason: str) -> str:
    for name, pattern in _NOTICES:
        if name in _REASON_NOTICES and pattern.search(reason):
            return name
    return ""


def _numeric(groups: Mapping[str, Optional[str]]) -> Dict[str, Any]:
    """Numbers as numbers, so no rule has to parse a string twice."""
    out: Dict[str, Any] = {}
    for key, value in groups.items():
        if value is None:
            continue
        try:
            out[key] = float(value) if "." in value else int(value)
        except ValueError:
            out[key] = value
    return out
