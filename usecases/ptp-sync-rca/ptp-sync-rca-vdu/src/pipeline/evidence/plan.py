# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""From what the detector could not answer to what will be measured — as a table.

No model runs in this module, on purpose. The mapping from "no announce data reached
the log" to "listen on the port for eight seconds" is a fact about PTP that does not
change between incidents, and a model asked to rediscover it every time will be right
most of the time and expensively creative the rest. What a model is good for comes
after this: noticing the case the table does not cover, which is what ``agent.py`` is
allowed to add on top.

The strongest triggers are the abstentions, and they are planned first. A rule that
fired is a measurement the detector already made; an abstention is a measurement it
could not make, and it names the one thing that would settle the question.

Every reason below is a QUESTION. The plan gathers; it does not diagnose, so no reason
names a likely cause, and none asks for a command line — a daemon's argv is the
operator's own most recent change, quoted back as if it had been discovered.

Two codes deliberately plan nothing. ``BASELINE_TOO_SHORT`` is a statement about the
window, not the station — nothing on the box can shorten it. ``SIGNAL_NOT_IN_PROFILE``
is a gap in the site data a human wrote; no measurement fills it, and running tools to
look for a threshold nobody declared would produce evidence answering no question.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from ..contracts import AbstentionCode, Observation
# The role vocabulary is defined where a human writes it — in the profile — and read
# here rather than restated, so that a site adding a fourth kind of daemon changes one
# file and this table either matches it or visibly does not.
from ..detect.profile import ROLE_SYSTEM_CLOCK
from .toolserver import ToolSpec

#: How many tool calls one observation may cause. The cost is not uniform: the capture
#: is ten seconds and the kernel read is the only other one that has to filter anything,
#: while asking the daemon, the hardware clock tree and the OS what they think takes
#: milliseconds each. Eight is what fits after those three cheap reads earned a place —
#: past that a bundle stops being something a human reads in one screen.
DEFAULT_LIMIT = 8

PRIORITY_ALWAYS = 0
PRIORITY_ABSTENTION = 10
PRIORITY_RULE = 20
PRIORITY_AGENT = 25       # after the table, before the baseline read
PRIORITY_BASELINE = 30


@dataclass(frozen=True)
class Step:
    tool: str
    args: Mapping[str, Any]
    reason: str
    requested_by: str
    priority: int = PRIORITY_RULE


@dataclass(frozen=True)
class Recipe:
    """A tool plus where its arguments come from."""

    tool: str
    takes: Tuple[str, ...]     # "iface", "process", or nothing
    reason: str
    #: Only plan this when the daemon that triggered it has this role. Some questions
    #: are about one kind of daemon and meaningless about another: nothing else on the
    #: box competes for the PHC that ``ptp4l`` steers, so asking who else steers the
    #: system clock is a real question about ``phc2sys`` and noise about ``ptp4l``.
    role: Optional[str] = None


#: What each abstention code sends somebody to look at.
BY_ABSTENTION: Dict[AbstentionCode, Tuple[Recipe, ...]] = {
    AbstentionCode.NO_ANNOUNCE_DATA: (
        Recipe("wire_ptp_capture", ("iface",),
               "the log cannot tell a silent master from a deaf receiver; only a "
               "capture on this port can"),
        Recipe("ptp_management_status", (),
               "whether the daemon has a parent at all, and in which domain it is "
               "listening"),
        Recipe("interface_counters", ("iface",),
               "whether anything at all is arriving on the port"),
    ),
    AbstentionCode.NO_SAMPLES: (
        Recipe("service_state", ("process",),
               "the daemon logged nothing gradeable; is it running"),
        Recipe("ptp_management_status", (),
               "whether a daemon that prints nothing still answers a management query, "
               "and with which state"),
        Recipe("kernel_log_window", (),
               "whether the kernel says anything about the same interval"),
    ),
    AbstentionCode.NEVER_LOCKED: (
        Recipe("wire_ptp_capture", ("iface",),
               "no post-lock statistics exist; is there a master to lock to"),
        Recipe("ptp_management_status", (),
               "whether the daemon ever selected a parent, and what that parent "
               "claims about its own reference"),
        Recipe("dpll_lock_state", (),
               "whether the hardware clock underneath is locked to anything"),
        Recipe("clock_source_state", ("iface",),
               "whether the hardware clock this servo drives can be steered at all"),
    ),
    AbstentionCode.UNRECOGNISED_FORMAT: (
        Recipe("service_state", ("process",),
               "the input could not be read; is the daemon running and writing where "
               "we are looking"),
        Recipe("ptp_management_status", (),
               "what the daemon reports directly, while its log cannot be read"),
    ),
}

#: What each rule that fired sends somebody to look at.
BY_RULE: Dict[str, Tuple[Recipe, ...]] = {
    "samples_stopped": (
        Recipe("service_state", ("process",),
               "did the daemon die, restart, or simply stop printing"),
        Recipe("ptp_management_status", (),
               "whether the daemon still answers, and what it thinks its state is "
               "while it is printing nothing"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a reset or a link event at that moment"),
        Recipe("host_load", (),
               "whether the daemon was given a CPU while it printed nothing"),
        Recipe("time_sync_status", (),
               "which processes can write this clock while the daemon that should "
               "steer it has stopped, if any", ROLE_SYSTEM_CLOCK),
    ),
    # "Doing something else entirely" was the kernel read's job and the kernel does not
    # log contention: a daemon that is not given a core writes nothing, exactly like one
    # that has stopped, and every other tool here finds it alive and sleeping. On the
    # 2026-09-17 sweep, with a real-time load pinned to the core both daemons run on, the
    # reports said "a transient stall or failure" — the only honest answer available,
    # because nothing in the plan measured the host.
    "station_silent": (
        Recipe("service_state", ("process",),
               "is the daemon running at all"),
        Recipe("host_load", (),
               "whether the daemon was given a CPU while it was silent"),
        Recipe("kernel_log_window", (),
               "what the kernel logged in the same interval"),
        Recipe("time_sync_status", (),
               "whether anything is still steering this clock while the daemon that "
               "should be is saying nothing", ROLE_SYSTEM_CLOCK),
    ),
    "process_absent": (
        Recipe("service_state", ("process",),
               "was the daemon ever started on this boot"),
        Recipe("ptp_management_status", (),
               "whether a daemon the log shows as absent answers a management query"),
        Recipe("time_sync_status", (),
               "with the daemon that should steer this clock absent, what has the clock "
               "instead: another time daemon, or nothing", ROLE_SYSTEM_CLOCK),
    ),
    "never_locked": (
        Recipe("wire_ptp_capture", ("iface",),
               "is a master advertising itself on this port"),
        Recipe("ptp_management_status", (),
               "did the daemon select a parent, and in which domain is it asking"),
        Recipe("dpll_lock_state", (),
               "is the hardware clock locked to anything at all"),
        Recipe("clock_source_state", ("iface",),
               "is the hardware clock steerable"),
    ),
    "lock_lost": (
        Recipe("wire_ptp_capture", ("iface",),
               "is the master still transmitting"),
        Recipe("ptp_management_status", (),
               "whether the daemon still has a parent, and whether that parent's "
               "advertised class dropped to holdover"),
        Recipe("dpll_lock_state", (),
               "whether the hardware clock lost its own input underneath the servo"),
        Recipe("interface_counters", ("iface",),
               "whether the port counted errors or drops around the lock loss"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a link or driver event around the lock loss"),
    ),
    # A lock that keeps breaking and re-forming has already told us the master is there:
    # it was re-selected within a second, every time. So the wire is asked one question
    # (is the reference itself stuttering) and the host is asked first, because a servo
    # that is not scheduled misses its own timestamps and declares a synchronisation
    # fault against a master that never moved.
    "lock_flapping": (
        Recipe("host_load", (),
               "whether the daemon is given a CPU while its lock breaks and re-forms"),
        Recipe("interface_counters", ("iface",),
               "whether the port counted drops, errors or link changes while the lock "
               "flapped"),
        Recipe("wire_ptp_capture", ("iface",),
               "whether the master's own announces and Sync arrive at the rate the "
               "profile expects, or in bursts"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a driver reset, a link event or a timestamp "
               "fault at the same moment"),
        Recipe("dpll_lock_state", (),
               "whether the hardware clock underneath the servo is holding its own lock"),
    ),
    "reference_lost": (
        Recipe("wire_ptp_capture", ("iface",),
               "whether announces are on the wire at all"),
        Recipe("ptp_management_status", (),
               "who the daemon still believes its master is, and how many hops away"),
        Recipe("interface_counters", ("iface",),
               "whether the port is receiving multicast"),
        Recipe("host_load", (),
               "whether the daemon was given a CPU while its reference was lost"),
    ),
    # The daemon changed its own account of itself, so the question is no longer "is the
    # station healthy" but "does the network agree with the value it now holds". Only two
    # sources can answer that: the wire, and the daemon's own management interface. A
    # capture that finds Sync in a domain the daemon is not asking in settles the
    # incident in one line, and it was already being taken — for a different reason, and
    # nothing in the record said what it was for.
    "config_changed": (
        Recipe("wire_ptp_capture", ("iface",),
               "whether the network carries PTP in the domain and role the daemon now "
               "asks for, or in a different one"),
        Recipe("ptp_management_status", (),
               "the domain, port state and parent the daemon holds NOW, from the daemon "
               "rather than from the log line that announced the change"),
        Recipe("service_state", ("process",),
               "when the process holding the new value started, and under which "
               "service unit"),
        Recipe("dpll_pin_config", (),
               "whether the clock tree's own configuration changed with it: an input "
               "made selectable, a priority swapped"),
    ),
    "daemon_restarted": (
        Recipe("service_state", ("process",),
               "when the current process started, and what its service manager "
               "recorded about the restart"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged anything about this daemon or its devices "
               "around the restart"),
        Recipe("ptp_management_status", (),
               "what the new process reports about its own state so far"),
    ),
    "offset_out_of_budget": (
        Recipe("ptp_management_status", (),
               "what the parent clock advertises about its own reference while the "
               "offset is over budget"),
        Recipe("time_sync_status", (),
               "which other processes on this station can write the same clock",
               ROLE_SYSTEM_CLOCK),
        Recipe("clock_source_state", ("iface",),
               "what the hardware clock is following while the error grows"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a clock step or driver event inside the window"),
        Recipe("interface_counters", ("iface",),
               "whether the port counted timestamping errors while the offset was over "
               "budget"),
        Recipe("wire_ptp_capture", ("iface",),
               "whether the reference is still arriving while the error grows"),
    ),
    # The detector has already measured that the movement did not come from this servo's
    # own output. What it cannot see is what else can reach the clock, so that is asked
    # first and everything else here is a way for the answer to be "nothing on the host":
    # the kernel logs a step it was asked to make, and the hardware clock tree can move
    # underneath a servo that never wrote to it.
    "offset_stepped": (
        Recipe("time_sync_status", (),
               "which other processes can write this clock, and since when each has "
               "been running", ROLE_SYSTEM_CLOCK),
        Recipe("kernel_log_window", (),
               "whether the kernel recorded a clock step, a leap second or a time "
               "adjustment in the same interval"),
        Recipe("clock_source_state", ("iface",),
               "whether the hardware clock this servo reads changed source or state "
               "at that moment"),
        Recipe("dpll_lock_state", (),
               "whether the clock tree underneath changed reference at that moment"),
        Recipe("dpll_phase_trend", (),
               "whether the phase of the input the DPLL follows moved in the same seconds"),
        Recipe("dpll_pin_config", (),
               "whether the clock tree was reconfigured: an input or a priority changed"),
    ),
    "frequency_railed": (
        Recipe("dpll_lock_state", (),
               "what the hardware clock tree is locked to while the servo runs out "
               "of adjustment range"),
        Recipe("clock_source_state", ("iface",),
               "what the oscillator is being asked to follow"),
        Recipe("time_sync_status", (),
               "whether a second process can write the same clock while this servo is "
               "at its limit", ROLE_SYSTEM_CLOCK),
        Recipe("dpll_phase_trend", (),
               "whether the frequency of the DPLL's input is drifting away under the servo"),
    ),
    "path_delay_step": (
        Recipe("interface_counters", ("iface",),
               "whether the physical port changed under the path measurement"),
        Recipe("ptp_management_status", (),
               "the path delay and hop count the daemon holds now"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a link event or renegotiation at that moment"),
    ),
    # The baseline rules below grade a daemon against its own recent past, inside its
    # budget. Each row asks the two things such a change can be: the reference or the path
    # moved, or this station did — and leads with the read that separates them cheapest.
    "offset_spread_grew": (
        Recipe("ptp_management_status", (),
               "what the parent advertises about its own quality now, against what it "
               "advertised while the offsets were tight"),
        Recipe("host_load", (),
               "whether the daemon was given a CPU on time while its offsets spread"),
        Recipe("interface_counters", ("iface",),
               "whether the port counted errors, drops or pause frames while the offsets "
               "spread"),
        Recipe("wire_ptp_capture", ("iface",),
               "whether Sync and delay responses arrive evenly spaced, and what "
               "correction the path adds to them"),
        Recipe("dpll_phase_trend", (),
               "whether the DPLL's input wanders while the offsets spread"),
    ),
    "frequency_changed": (
        Recipe("dpll_lock_state", (),
               "what the hardware clock tree is locked to, and whether that changed"),
        Recipe("clock_source_state", ("iface",),
               "what the oscillator this servo corrects is following now"),
        Recipe("time_sync_status", (),
               "whether a second process adjusts the frequency of the same clock",
               ROLE_SYSTEM_CLOCK),
        Recipe("ptp_management_status", (),
               "whether the parent or its advertised quality changed around the move"),
        Recipe("dpll_phase_trend", (),
               "whether the frequency of the input the DPLL follows is moving"),
        Recipe("dpll_pin_config", (),
               "whether the clock tree was reconfigured around the move"),
    ),
    "path_delay_changed": (
        Recipe("interface_counters", ("iface",),
               "whether the port renegotiated, counted errors or paused while the "
               "delay moved"),
        Recipe("wire_ptp_capture", ("iface",),
               "what correction the path adds to the event messages now, and whether "
               "their spacing is even"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a link, speed or FEC change at that moment"),
        Recipe("ptp_management_status", (),
               "the path delay and hop count the daemon holds now"),
    ),
    "cadence_irregular": (
        Recipe("host_load", (),
               "whether the daemon was given a CPU when its samples were due"),
        Recipe("service_state", ("process",),
               "whether the daemon restarted, and under which scheduling policy it runs"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged throttling, a stall or a driver event while "
               "the samples came late"),
        Recipe("wire_ptp_capture", ("iface",),
               "whether the master's messages arrive at the interval the profile "
               "states"),
    ),
    "master_changed": (
        Recipe("ptp_management_status", (),
               "which grandmaster the daemon follows now, and what it and the previous "
               "one advertise"),
        Recipe("wire_ptp_capture", ("iface",),
               "which clocks announce in this domain, and with what priority and class"),
        Recipe("interface_counters", ("iface",),
               "whether the port changed state or counted drops around the change"),
    ),
    "servo_downgraded": (
        Recipe("time_sync_status", (),
               "which other processes can write this clock, and whether one acted in "
               "the same seconds", ROLE_SYSTEM_CLOCK),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a clock step, a device reset or a timestamp "
               "fault in the same seconds"),
        Recipe("clock_source_state", ("iface",),
               "whether the hardware clock this servo reads changed source or state"),
        Recipe("dpll_lock_state", (),
               "whether the clock tree underneath changed reference at that moment"),
        Recipe("ptp_management_status", (),
               "the servo and port state the daemon reports now"),
    ),
    "tx_timestamp_timeout": (
        Recipe("kernel_log_window", (),
               "what the driver logged about transmit timestamps in the same seconds"),
        Recipe("interface_counters", ("iface",),
               "the driver's own counts of timestamps skipped, timed out or discarded"),
        Recipe("host_load", (),
               "whether the daemon was given a CPU while it waited for the timestamp"),
    ),
    "clock_jumped": (
        Recipe("time_sync_status", (),
               "which other processes can write this clock, and since when each has "
               "been running", ROLE_SYSTEM_CLOCK),
        Recipe("kernel_log_window", (),
               "whether the kernel recorded a clock step, a device reset or a suspend "
               "in the same interval"),
        Recipe("clock_source_state", ("iface",),
               "whether the hardware clock this daemon checks changed source or state"),
        Recipe("dpll_lock_state", (),
               "whether the clock tree underneath changed reference at that moment"),
    ),
    # The clock tree moved and the feed caught it. Its own reads first, then whether the
    # kernel saw the same moment — a driver reset takes a DPLL's inputs with it.
    "dpll_lock_changed": (
        Recipe("dpll_lock_state", (),
               "what the DPLL follows now and how that differs from the healthy station"),
        Recipe("dpll_pin_config", (),
               "whether its inputs were reconfigured — a pin disconnected, a priority "
               "changed — or simply lost their signal"),
        Recipe("dpll_phase_trend", (),
               "whether the inputs it still follows are steady"),
        Recipe("kernel_log_window", (),
               "whether the kernel logged a driver or DPLL event at the same moment"),
    ),
    "port_faulty": (
        Recipe("kernel_log_window", (),
               "what the kernel logged about this port's link and driver as it faulted"),
        Recipe("interface_counters", ("iface",),
               "whether the link dropped or the port counted errors as it faulted"),
        Recipe("ptp_management_status", (),
               "the state the daemon holds this port in now"),
    ),
}

#: What a rule this table has never heard of is sent to measure. A detector that learns
#: a new rule should not need a table edit before its incidents carry evidence, and these
#: four answer the questions every PTP incident shares: what the daemon says of itself,
#: whether the port moved, whether the daemons had a CPU, and what the kernel logged.
GENERIC: Tuple[Recipe, ...] = (
    Recipe("ptp_management_status", (),
           "what the daemon reports about its own state, parent and port now"),
    Recipe("interface_counters", ("iface",),
           "whether the port counted errors, drops or link changes while this held"),
    Recipe("host_load", (),
           "whether the daemons were given a CPU while this held"),
    Recipe("kernel_log_window", (),
           "what the kernel logged about this incident's devices in the same interval"),
)

#: Asked for on every incident. The kernel's account of the same window is cheap,
#: scoped, and is the one source that can contradict the daemons.
BASELINE: Tuple[Recipe, ...] = (
    Recipe("kernel_log_window", (),
           "the kernel's account of this incident's window"),
)


#: Asked for on every record, first, and outside ``limit``. What this station's drivers and
#: firmware are is not a question any finding raises, so no trigger would ever plan it, and
#: it is the fact every reading of the record is conditional on: a report that names a
#: cause on an ice build nobody wrote down cannot be compared with the next one. First,
#: because it takes under a second and the budget never cuts the first call.
ALWAYS: Tuple[Recipe, ...] = (
    Recipe("ptp_driver_inventory", (),
           "which driver, firmware and DPLL builds this station's timing runs on"),
)


def plan(observation: Observation, limit: int = DEFAULT_LIMIT,
         registry: Optional[Mapping[str, ToolSpec]] = None) -> List[Step]:
    """Every step this observation justifies, best first, deduplicated, capped.

    ``registry`` is the tool list as the server that will run these calls describes it.
    It changes nothing about which steps are planned — only which device a step that
    takes one is pointed at, see ``_iface_for``.

    ``ALWAYS`` comes first and does not count against ``limit``: it is not one of the
    measurements competing for a slot, it is what they are all measured on.

    Under the limit every trigger keeps its FIRST recipe, the one each table row leads
    with because it is the measurement that trigger most needs; the remaining slots go by
    priority. Filling purely by priority let the first rule of three spend every slot on
    its own follow-up reads while the third rule's decisive one was cut.
    """
    always = [step for recipe in ALWAYS
              for step in _expand(recipe, observation, "", "always",
                                  PRIORITY_ALWAYS, registry)]
    return always + [step for step in _capped(observation, limit, registry)
                     if _key(step) not in {_key(a) for a in always}]


def _groups(observation: Observation,
            registry: Optional[Mapping[str, ToolSpec]]
            ) -> List[Tuple[str, bool, List[Step]]]:
    """Each trigger with the steps it asks for: ``(trigger id, standing, steps)``.

    The id names the trigger AND what it is about (``rule:lock_lost@ptp4l``): two daemons
    abstaining with the same code are two questions, and only one of them may be new.
    """
    groups: List[Tuple[str, bool, List[Step]]] = []
    for abstention in observation.abstentions:
        groups.append((f"abstention:{abstention.code.value}@{abstention.subject}",
                       bool(getattr(abstention, "standing", False)),
                       [step for recipe in BY_ABSTENTION.get(abstention.code, ())
                        for step in _expand(recipe, observation, abstention.subject,
                                            f"abstention:{abstention.code.value}",
                                            PRIORITY_ABSTENTION, registry)]))
    for finding in observation.findings:
        groups.append((f"rule:{finding.rule}@{finding.process}", False,
                       [step for recipe in BY_RULE.get(finding.rule, GENERIC)
                        for step in _expand(recipe, observation, finding.process,
                                            f"rule:{finding.rule}", PRIORITY_RULE,
                                            registry, _device_of(finding))]))
    groups.append(("baseline", False,
                   [step for recipe in BASELINE
                    for step in _expand(recipe, observation, "", "baseline",
                                        PRIORITY_BASELINE, registry)]))
    return groups


@dataclass(frozen=True)
class Triggers:
    """Who asks for what in one record — the input to "is this call worth making again".

    ``by_key`` is every trigger asking for one call (the plan keeps only the first one's
    name on the step); ``standing`` is the triggers that are a property of how the station
    logs (``Abstention.standing``), which ask once per incident and are never "stale".
    """

    by_key: Mapping[Tuple[str, Tuple], FrozenSet[str]]
    present: FrozenSet[str]
    standing: FrozenSet[str]


def triggers(observation: Observation,
             registry: Optional[Mapping[str, ToolSpec]] = None) -> Triggers:
    by_key: Dict[Tuple[str, Tuple], set] = {}
    present, standing = set(), set()
    groups = _groups(observation, registry) + [
        ("always", False, [step for recipe in ALWAYS
                           for step in _expand(recipe, observation, "", "always",
                                               PRIORITY_ALWAYS, registry)])]
    for trigger, is_standing, steps in groups:
        present.add(trigger)
        if is_standing:
            standing.add(trigger)
        for step in steps:
            by_key.setdefault(_key(step), set()).add(trigger)
    return Triggers({k: frozenset(v) for k, v in by_key.items()},
                    frozenset(present), frozenset(standing))


#: How long one answer stands for the same question inside one incident, in seconds. A
#: record is emitted when the finding set CHANGES, often a few seconds after the last, and
#: the questions every record shares — what the daemon says of itself, the board's clock
#: tree — do not get a different answer in that time. Faster-moving reads expire sooner.
#: Inventory never does: the builds under a running station do not change while it runs.
FRESH_S: Dict[str, float] = {
    "wire_ptp_capture": 90.0, "ptp_management_status": 60.0, "interface_counters": 60.0,
    "kernel_log_window": 60.0, "host_load": 60.0, "service_state": 120.0,
    "time_sync_status": 300.0, "dpll_lock_state": 120.0, "dpll_pin_config": 600.0,
    "dpll_phase_trend": 120.0, "clock_source_state": 600.0,
    "ptp_driver_inventory": float("inf"),
}
DEFAULT_FRESH_S = 60.0

#: What a closing record still measures. Everything else would describe a station that has
#: recovered — eight calls per closing record on the 2026-10-13 sweep, none of them cited —
#: and the daemon's own word that it holds a parent again is the one read that confirms it.
ON_CLOSE: Tuple[str, ...] = ("ptp_management_status",)

INVENTORY_TOOL = "ptp_driver_inventory"

#: New findings after which the driver inventory is read again: a restarted daemon or a
#: reset port can come back on another build.
REREAD_INVENTORY: Tuple[str, ...] = ("daemon_restarted", "port_faulty")


def _capped(observation: Observation, limit: int,
            registry: Optional[Mapping[str, ToolSpec]]) -> List[Step]:
    """The triggers' own steps, best first, deduplicated, capped at ``limit``."""
    groups: List[List[Step]] = [steps for _, _, steps in _groups(observation, registry)]

    steps = [step for group in groups for step in group]
    ordered = sorted(enumerate(steps), key=lambda pair: (pair[1].priority, pair[0]))
    unique: List[Step] = []
    seen = set()
    for _, step in ordered:
        key = _key(step)
        if key in seen:
            continue
        seen.add(key)
        unique.append(step)
    if len(unique) <= limit:
        return unique

    firsts = sorted((group[0] for group in groups if group),
                    key=lambda step: step.priority)
    kept = set()
    for step in firsts:
        if len(kept) >= limit:
            break
        kept.add(_key(step))
    for step in unique:
        if len(kept) >= limit:
            break
        kept.add(_key(step))
    return [step for step in unique if _key(step) in kept]


def _key(step: Step) -> Tuple[str, Tuple]:
    return step.tool, tuple(sorted(step.args.items()))


#: The identity of one call — tool and arguments — as the incident memory keys it.
step_key = _key


def _device_of(finding: Any) -> Optional[str]:
    """The port a finding was measured on, when the detector knows it.

    A daemon's log line often names its port, and the detector records it in the
    finding's fields. That port, not the first one in the scope, is the one this finding
    is about.
    """
    fields = getattr(finding, "fields", None) or {}
    for key in ("iface", "interface", "device"):
        value = fields.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _expand(recipe: Recipe, observation: Observation, subject: str,
            requested_by: str, priority: int,
            registry: Optional[Mapping[str, ToolSpec]] = None,
            device: Optional[str] = None) -> List[Step]:
    """One recipe against one trigger, in the incident's scope.

    An argument that cannot be filled still produces a step. It will be refused by the
    tool server and recorded as DENIED, which is the honest outcome: "nothing looked at
    the wire because this incident names no interface" is a fact worth having in the
    bundle, and skipping the step silently would leave the report to guess why the
    evidence is missing.
    """
    process = _process_for(observation, subject)
    if recipe.role is not None and not _has_role(observation, process, recipe.role):
        return []
    args: Dict[str, Any] = {}
    if "process" in recipe.takes:
        args["process"] = process
    if "iface" in recipe.takes:
        args["iface"] = _iface_for(observation, recipe.tool, registry, device)
    return [Step(recipe.tool, args, recipe.reason, requested_by, priority)]


def scoped_args(observation: Observation, spec: ToolSpec,
                registry: Optional[Mapping[str, ToolSpec]] = None) -> Dict[str, Any]:
    """The device arguments this incident gives a tool, filled the way the table fills them.

    For a caller that offers tools rather than planning them — the evidence agent's menu —
    so that a tool offered there points where the table's own step would: the same port
    under the same ceiling, the same daemon. Numbers are left out, because a tool's own
    default is the value the table would have used.
    """
    args: Dict[str, Any] = {}
    for name, arg in spec.args.items():
        if arg.kind == "iface":
            value = _iface_for(observation, spec.name, registry)
        elif arg.kind == "process":
            value = _process_for(observation, "")
        else:
            continue
        if value is not None:
            args[name] = value
    return args


def _iface_for(observation: Observation, tool: str,
               registry: Optional[Mapping[str, ToolSpec]],
               device: Optional[str] = None) -> Optional[str]:
    """Which of this incident's interfaces to point a tool at.

    The triggering finding's own port comes first (``device``), when the scope names it
    and the tool will accept it: a daemon that logged its port has said which one the
    finding is about.

    The scope can name more ports than the station will let a tool touch. The detector
    adds any interface it saw a daemon bound to — that is deliberate, a profile naming
    one port while ptp4l runs on another is a misconfiguration worth surfacing — while the
    tool server holds a ceiling built from the profile and refuses the rest.

    Taking the first name in the scope therefore aimed every wire read at whichever port
    happened to appear first, and one stray ptp4l on an undeclared interface was enough to
    have every capture of the incident come back DENIED while the bundle went on saying
    somebody had asked for the wire. So: the first interface in scope this tool will
    actually accept.

    When none of them is acceptable the first is used anyway. The denial that follows is
    the honest record of an incident whose ports this station does not declare, and
    substituting a device nobody's evidence mentions would be a measurement of something
    else reported as this one.
    """
    candidates = tuple(observation.scope.interfaces)
    if not candidates:
        return None
    spec = (registry or {}).get(tool)
    arg = spec.args.get("iface") if spec is not None else None
    permitted = frozenset(arg.allowed) if arg is not None else frozenset()
    if device in candidates and (not permitted or device in permitted):
        return device
    for name in candidates:
        if name in permitted:
            return name
    return candidates[0]


def _has_role(observation: Observation, process: Optional[str], role: str) -> bool:
    """Whether this daemon has that role, according to the record.

    Unknown counts as yes. A record from a detector that does not publish roles would
    otherwise silently drop the step, and a missing measurement nobody can account for
    is worse than one extra cheap read whose own summary says what it looked at.

    ``servos`` first and ``limits`` after it: the role moved onto the daemon's own line, and
    records written before it did — a spool that survived the upgrade, a stored incident being
    re-planned — still carry it in ``limits``.
    """
    if process is None:
        return True
    for servo in observation.servos:
        if servo.process == process:
            return not servo.role or servo.role == role
    declared = observation.limits.get(f"{process}.role")
    return declared is None or declared == role


def _process_for(observation: Observation, subject: str) -> Optional[str]:
    """The daemon a trigger is about.

    An abstention's subject is usually the daemon itself, but it can be a field of one
    (``ptp4l.budget_ns``) or the ingest as a whole. The first component is the daemon
    when it is one; otherwise fall back to the first daemon in scope so the call is at
    least about this station.
    """
    if subject in observation.scope.processes:
        return subject
    head = subject.split(".", 1)[0]
    if head in observation.scope.processes:
        return head
    return (observation.scope.processes or (None,))[0]
