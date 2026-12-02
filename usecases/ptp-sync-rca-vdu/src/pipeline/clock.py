# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The one place that talks to the host's clocks, so the rest of the code cannot.

Two facts about time on a PTP station drive everything downstream, and both are easy
to get wrong in a way that looks right.

First, the stamps in a linuxptp log are monotonic seconds since boot — the same clock
``dmesg`` prints by default. That single coincidence is what makes a kernel log
readable in a PTP incident's own time frame, and it is destroyed the moment anything
converts either side to a date.

Second, a monotonic timestamp is meaningless without knowing which boot produced it.
State kept across a restart and compared by monotonic value alone will read a stamp
from a previous boot as being in the future, and a component that believes it has
already seen the future stops looking at anything.
"""
from __future__ import annotations

import time
from typing import Optional

_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_UPTIME_PATH = "/proc/uptime"

UNKNOWN_BOOT = "boot-unknown"


def boot_id() -> str:
    """This boot's identity, or an explicit unknown.

    Never fabricated: a synthesised id would compare unequal on every read and
    silently disable the staleness guards it exists to enable.
    """
    try:
        with open(_BOOT_ID_PATH, encoding="ascii") as fh:
            return fh.read().strip() or UNKNOWN_BOOT
    except OSError:
        return UNKNOWN_BOOT


def uptime_s() -> Optional[float]:
    """Seconds since boot, on the clock the logs are stamped in: CLOCK_MONOTONIC.

    Not ``/proc/uptime``: that one counts the time the machine was suspended and
    CLOCK_MONOTONIC, which linuxptp and the DPLL feed stamp their lines with, does
    not. After a suspend the two drift apart by the suspended time, fresh samples look
    stale against the detector's ticks, and every date formed with
    ``wall_offset_s`` is off by as much. ``/proc/uptime`` stays as the fallback for a
    platform without CLOCK_MONOTONIC.
    """
    try:
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    except (AttributeError, OSError):
        pass
    try:
        with open(_UPTIME_PATH, encoding="ascii") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def wall_offset_s() -> Optional[float]:
    """What to add to a log stamp to get a UNIX time, published so nobody guesses it.

    It is the wall time at which this boot started, so ``stamp + offset`` is a date.
    Carried in the timebase rather than applied to the timestamps, for two reasons: it
    is only valid on the host that measured it, and a reader that sees it missing then
    knows that any date it forms would be fiction rather than being handed one.
    """
    up = uptime_s()
    if up is None:
        return None
    return round(time.time() - up, 3)
