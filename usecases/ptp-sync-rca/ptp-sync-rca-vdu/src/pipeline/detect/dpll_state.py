# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The station's DPLLs as the detector knows them: from a feed of their changes.

The daemons' logs say nothing about the clock tree under them. A DPLL that loses its input
while ptp4l and phc2sys stay in budget changes no line they write — measured on GNRd on
2026-10-23 (case m13: the pps DPLL in holdover for four minutes, ptp4l max 5 ns, no
incident). So the station runs ``pipeline dpll-feed`` beside its log feed. It writes one
line per change of a DPLL's lock status or of a pin's state, priority or direction —
never per phase-offset notification, which is about one a second on a healthy board — and
a snapshot every minute as a heartbeat and a resync. The lines are stamped on the
monotonic clock the daemons stamp theirs with, so they go into the same merged feed:

    dpll[664498.400]: device 3 zl3073x pps clock-id 9250238304666402546 lock-status locked-ho-acq -> holdover
    dpll[664498.401]: pin 7 1PPS_IN0 device 3 state connected -> disconnected
    dpll[664560.000]: heartbeat 4 devices 31 pins

A line without ``->`` is a state, not a change: the feed's first read, or a snapshot.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

#: The process name the feed writes its lines under.
DPLL_FEED = "dpll"

_DEVICE = re.compile(
    r"^device (?P<id>\d+) (?P<module>\S+) (?P<type>\S+) clock-id (?P<clock>\d+) "
    r"lock-status (?:(?P<was>\S+) -> )?(?P<now>\S+)\s*$")
_PIN = re.compile(
    r"^pin (?P<pin>\d+) (?P<label>\S+) device (?P<dev>\d+) "
    r"(?P<key>state|prio|direction) (?:(?P<was>\S+) -> )?(?P<now>\S+)\s*$")
_HEARTBEAT = re.compile(r"^heartbeat\b")
_BODY = re.compile(r"^\s*dpll(?:\[[^\]]*\])?:\s*(?P<body>.*)$")

#: How many pin changes are kept for a record's evidence.
PIN_EVENTS_KEPT = 16


@dataclass
class DpllDevice:
    id: str
    module: str
    type: str
    clock_id: str
    lock: str
    #: When it entered this lock status, on the feed's clock — or first seen in it.
    since_mono_s: float
    line: str


@dataclass
class DpllState:
    devices: Dict[str, DpllDevice] = field(default_factory=dict)
    #: device id -> the input (pin label) it followed, while it followed one.
    following: Dict[str, str] = field(default_factory=dict)
    #: device id -> the input it followed last, kept after it stopped: what it lost.
    last_input: Dict[str, str] = field(default_factory=dict)
    pin_events: Deque[Tuple[float, str]] = field(
        default_factory=lambda: deque(maxlen=PIN_EVENTS_KEPT))
    last_mono_s: Optional[float] = None
    lines: int = 0

    def observe(self, mono_s: Optional[float], line: str) -> bool:
        """One feed line; False when it is not one this module can read."""
        found = _BODY.match(line)
        body = found.group("body") if found else line
        if mono_s is not None:
            self.last_mono_s = mono_s if self.last_mono_s is None else max(
                self.last_mono_s, mono_s)
        self.lines += 1
        when = mono_s if mono_s is not None else (self.last_mono_s or 0.0)
        device = _DEVICE.match(body)
        if device:
            known = self.devices.get(device["id"])
            changed = known is None or known.lock != device["now"]
            self.devices[device["id"]] = DpllDevice(
                device["id"], device["module"], device["type"], device["clock"],
                device["now"], when if changed else known.since_mono_s,
                line.strip() if changed else known.line)
            return True
        pin = _PIN.match(body)
        if pin:
            dev, label = pin["dev"], pin["label"]
            if pin["key"] == "state":
                if pin["now"] == "connected":
                    self.following[dev] = label
                    self.last_input[dev] = label
                elif self.following.get(dev) == label:
                    self.following.pop(dev, None)
            elif (pin["key"] == "direction" and pin["now"] != "input"
                  and self.following.get(dev) == label):
                # An input turned into an output is no longer one the DPLL can follow.
                self.following.pop(dev, None)
            if pin["was"] is not None:
                self.pin_events.append((when, line.strip()))
            return True
        return bool(_HEARTBEAT.match(body))

    def recent_pin_lines(self, since: float) -> Tuple[str, ...]:
        return tuple(line for t, line in self.pin_events if t >= since)
