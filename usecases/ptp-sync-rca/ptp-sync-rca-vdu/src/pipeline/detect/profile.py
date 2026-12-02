# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Everything site-specific, in one file that a human writes and nothing generates.

The rules in this package contain no site constants. A station whose system clock
daemon holds a 250 ns budget instead of 100, or which logs one sample per second
instead of eight, or which runs on a NIC whose frequency adjustment range is
different, is a profile change and not a code change.

Where a threshold is arithmetic rather than site policy it has a default here, and the
default is derived from something the profile already states — a staleness grace of
three sample intervals rather than a bare number of seconds, because "late" is only
meaningful relative to how often the daemon speaks.

What is deliberately NOT defaulted: budgets, and the frequency adjustment range. A
guessed budget produces confident wrong grades, and a guessed adjustment range makes
a railed servo look healthy. When they are absent the affected rule abstains and says
so, which is a worse report and a true one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

#: What a daemon is FOR. The role decides which rules apply to it: only a daemon that
#: takes its time from the network can lose a master, and only one that drives the
#: system clock can put the operating system out of budget.
ROLE_NETWORK_SERVO = "network_servo"     # follows a master over the wire (ptp4l)
ROLE_SYSTEM_CLOCK = "system_clock"       # follows the local PHC (phc2sys)
ROLE_GNSS_SERVO = "gnss_servo"           # follows a 1PPS/GNSS source (ts2phc)

#: Roles for which the absence of any announce evidence is itself a finding worth
#: chasing with a capture.
NETWORK_ROLES = (ROLE_NETWORK_SERVO,)

#: Candidate shapes for a daemon printing its own configuration back. Kept in the
#: profile rather than in the parser because the exact wording is a property of the
#: linuxptp build a site runs, and a site that sees none of these gets an empty
#: ``reported_config`` — which is honest — instead of a wrong domain number.
#:
#: The first pattern is linuxptp's own, read off a running station rather than guessed:
#:
#:     ptp4l[8388.593]: config item (null).domainNumber is 24
#:     ptp4l[8390.456]: config item enp27s0f0np0.network_transport is 3
#:     ptp4l[8390.455]: config item /var/run/ptp4l.network_transport is 0
#:
#: Two things about that wording decide the shape here. The value comes after ``is``, so
#: a pattern that takes the next word after the key captures the literal string "is" for
#: every setting on the station — a record full of values that parsed and mean nothing.
#: And the section is part of the key and is NOT a daemon name: a global item is filed
#: under ``(null)``, a port's under its interface, and a unix-domain one under a path. It
#: is kept exactly as printed, because the same option appears in several sections with
#: different values, and a bare option name would report one section's setting as the
#: clock's. Asking by the option alone is ``Scope.config_value``'s job, which knows how
#: to say that the sections disagree.
DEFAULT_CONFIG_PATTERNS: Tuple[str, ...] = (
    r"config item (?P<key>\S+?\.\w+) is (?P<value>\S+)",
    r"(?P<key>domainNumber|transportSpecific|network_transport|slaveOnly)"
    r"\s+set to\s+(?P<value>\S+)",
)


@dataclass(frozen=True)
class ProcessProfile:
    """One daemon: how often it speaks, what it owes, and when to worry."""

    name: str
    role: str
    sample_interval_s: float = 1.0
    budget_ns: Optional[float] = None
    settle_s: float = 60.0
    stale_grace_s: Optional[float] = None
    max_adj_ppb: Optional[float] = None

    @property
    def grace_s(self) -> float:
        """How long silence is normal. Three intervals, unless the site says otherwise.

        Two intervals is one lost line and a false alarm; ten is a lost minute on a
        station that samples once a second. Three is the smallest multiple that
        survives a single dropped log line, and any site that disagrees states a
        number.
        """
        if self.stale_grace_s is not None:
            return float(self.stale_grace_s)
        return max(3.0 * self.sample_interval_s, 3.0)


@dataclass(frozen=True)
class DetectorProfile:
    """How much history a rule may look at, and how often rules run."""

    window_s: float = 120.0
    tick_s: float = 5.0
    min_samples: int = 8
    breach_of_last: Tuple[int, int] = (5, 10)   # k of the last m post-lock samples
    delay_step_ns: float = 50_000.0
    #: The smallest negative path delay worth reading as a sign rather than as jitter, when
    #: the positive delays are too small to set a band of their own. A property of the
    #: timestamping, so of the site: a direct fibre with hardware stamps prints an 8 ns
    #: path whose jitter straddles zero, and software timestamps jitter by microseconds.
    delay_noise_ns: float = 50.0
    unparsed_fraction: float = 0.3


@dataclass(frozen=True)
class Profile:
    profile_id: str
    station: str
    processes: Mapping[str, ProcessProfile]
    interfaces: Tuple[str, ...] = ()
    pci_addresses: Tuple[str, ...] = ()
    expected_rates: Mapping[str, float] = field(default_factory=dict)
    detector: DetectorProfile = field(default_factory=DetectorProfile)
    config_patterns: Tuple[str, ...] = DEFAULT_CONFIG_PATTERNS
    #: How many announce periods without one the network servo waits before it declares
    #: its master lost: linuxptp's ``announceReceiptTimeout``, 3 unless the site's
    #: configuration says otherwise. The unit a port's absence is measured against — a
    #: port back sooner than this never lost its master, and one quiet this long since its
    #: last timeout has stopped timing out — so a site running 4 that is graded against 3
    #: reads every slow return as a lost reference.
    announce_receipt_timeout: int = 3
    #: The DPLLs this station's time is built on, by clock id (``dpll device show``) — as
    #: strings, because they are 64-bit and a JSON reader in a browser rounds them. The
    #: only way to name a board-level DPLL: it is tied to no port by serial number, and on
    #: a card whose serial reads as zeros neither is the NIC's own.
    dpll_clock_ids: Tuple[str, ...] = ()
    #: DPLL inputs that are this station's OWN PHC outputs, by pin label, with what feeds
    #: them (``{"1PPS_IN0": "ptp1 SDP2"}``). Such an input is downstream of the PTP servo:
    #: it moves when the PHC does, so its loss is a consequence of a timing fault and not
    #: an explanation of one. Without this a DPLL holdover reads as a root cause.
    dpll_inputs_from_phc: Mapping[str, str] = field(default_factory=dict)
    #: The lock state each kind of station DPLL is in when the station is healthy, by DPLL
    #: type (``{"eec": ["holdover"]}``); undeclared types are normal when locked. A healthy
    #: baseline is recorded only in this state, so a DPLL fault PTP does not see cannot
    #: become "healthy".
    dpll_normal: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    @property
    def announce_interval_s(self) -> Optional[float]:
        """Announce period, the unit reference loss must be measured in.

        Not seconds. A station announcing every 8 s and one announcing every 125 ms
        both lose their master after the same NUMBER of missed announcements, and a
        detector that counts seconds is either deaf on one and hysterical on the
        other. Absent here, the rule that needs it abstains.
        """
        rate = self.expected_rates.get("announce_per_s")
        return 1.0 / rate if rate else None

    @property
    def announce_timeout_s(self) -> Optional[float]:
        """How long a port waits for an announce before it gives its master up."""
        interval = self.announce_interval_s
        return self.announce_receipt_timeout * interval if interval else None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Profile":
        procs = {
            name: ProcessProfile(name=name, **spec)
            for name, spec in (data.get("processes") or {}).items()
        }
        if not procs:
            raise ValueError("a profile with no processes cannot grade anything")
        detector = dict(data.get("detector") or {})
        if "breach_of_last" in detector:
            detector["breach_of_last"] = tuple(detector["breach_of_last"])
        det = DetectorProfile(**detector)
        timeout = data.get("announce_receipt_timeout")
        timeout = 3 if timeout is None else int(timeout)
        if timeout < 1:
            raise ValueError("announce_receipt_timeout counts announce periods and is >= 1")
        return cls(
            profile_id=str(data.get("profile_id") or "unnamed-profile"),
            station=str(data.get("station") or "unnamed-station"),
            processes=procs,
            interfaces=tuple(data.get("interfaces") or ()),
            pci_addresses=tuple(data.get("pci_addresses") or ()),
            expected_rates=dict(data.get("expected_rates") or {}),
            detector=det,
            config_patterns=tuple(data.get("config_patterns")
                                  or DEFAULT_CONFIG_PATTERNS),
            announce_receipt_timeout=timeout,
            dpll_clock_ids=tuple(str(v) for v in
                                 ((data.get("dpll") or {}).get("clock_ids") or ())),
            dpll_inputs_from_phc={str(k): str(v) for k, v in
                                  ((data.get("dpll") or {}).get("inputs_from_phc")
                                   or {}).items()},
            dpll_normal={str(k): tuple(str(s) for s in v) for k, v in
                         ((data.get("dpll") or {}).get("normal") or {}).items()},
        )

    @classmethod
    def load(cls, path: str) -> "Profile":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def limits(self) -> Dict[str, Any]:
        """The thresholds actually used, for the report to quote.

        "Out of budget" without the budget is not interpretable, and the standing
        guide cannot carry these because they differ per site. Small enough to send
        with every observation.
        """
        out: Dict[str, Any] = {}
        for name, p in self.processes.items():
            # The role is NOT here. It travels — the stages downstream have the record and
            # not the profile, and without it the evidence planner would have to recognise
            # daemons by name, which is a guess about a site in the one module whose value
            # is that it never guesses — but it travels on the daemon's own line in
            # ``servos``, beside the numbers it is the unit for, and a role in both places
            # is 44 bytes of the record's tightest budget spent saying it twice.
            if p.budget_ns is not None:
                out[f"{name}.budget_ns"] = p.budget_ns
            out[f"{name}.grace_s"] = round(p.grace_s, 3)
            out[f"{name}.sample_interval_s"] = p.sample_interval_s
            if p.max_adj_ppb is not None:
                out[f"{name}.max_adj_ppb"] = p.max_adj_ppb
        if self.announce_interval_s:
            out["announce_interval_s"] = round(self.announce_interval_s, 4)
            # The other half of the unit a port's absence is graded in, and a property of
            # the site: a report that says "out for 5 s" on a station running 4 periods of
            # 1 s has to say it was graded against 4, not against linuxptp's 3.
            out["announce_receipt_timeout"] = self.announce_receipt_timeout
        return out
