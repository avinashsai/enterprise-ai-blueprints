# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Running a plan on the station, and reducing it to one bundle.

This is the stage that decides what travels. Every call produces two things: a short
item that goes into the bundle next to the record, and the full output, which stays on
the station under a ref the report can ask for later. The split is the whole reason the
payload budget holds — a kernel log is worth having and is not worth shipping.

The bundle also states what did NOT happen. Steps the time budget cut are recorded as
``NOT_RUN`` rather than dropped, because a reader who sees no capture in a reference
incident will otherwise conclude that nobody thought to look.
"""
from __future__ import annotations

import collections
import dataclasses
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from .. import flow as flow_log
from .. import watch
from ..contracts import (BLIND_STATUSES, Emit, EvidenceBundle, EvidenceItem,
                         EvidenceStatus, IncidentState, Observation)
from ..llm import Chat
from . import agent as agent_stage
from .host import Host
from . import plan as plan_mod
from .plan import DEFAULT_LIMIT, PRIORITY_AGENT, Step, plan
from .toolserver import LocalTools, ToolAccess, ToolSpec

PRODUCER = "evidence-collect/1"

#: Wall-clock ceiling for one incident's evidence. A station under a sync fault is a
#: station somebody is already looking at; evidence that arrives a minute late arrives
#: after the engineer has started guessing.
TOTAL_BUDGET_S = 45.0

#: How long the evidence agent's answer is waited for, inside that total. Its calls are
#: worth having only while they can still run: an answer at 40 s of a 45 s budget adds a
#: capture the budget cuts before it starts.
AGENT_BUDGET_S = 20.0


@dataclass
class _Answer:
    item: EvidenceItem
    seq: int
    at: float                 # this process's monotonic clock when it was measured


@dataclass
class _Incident:
    answers: Dict[Tuple[str, Tuple], _Answer] = field(default_factory=dict)
    #: The triggers the previous record of this incident had; what is new is the difference.
    triggers: FrozenSet[str] = frozenset()


class IncidentMemory:
    """What this station has already measured for each incident it has open.

    A record is emitted whenever the finding set changes — seven of them in a five-minute
    fault — and planning each from scratch asked the same questions every time: on the
    2026-10-13 sweep 42 % of 1290 calls returned word for word what the same call had
    returned for the previous record. With this, a call is made again only when something
    that asks for it is new, when its last answer is older than the tool's ``FRESH_S``,
    when that answer learned nothing, or when the incident escalates; otherwise the bundle
    carries that answer, marked ``reused_from_seq``. A closing record measures only
    ``ON_CLOSE``. Forgotten when the incident closes; bounded for the ones that never do.
    """

    def __init__(self, keep: int = 16) -> None:
        self.keep = keep
        self._open: "collections.OrderedDict[str, _Incident]" = collections.OrderedDict()

    def of(self, incident_id: str) -> _Incident:
        found = self._open.pop(incident_id, None) or _Incident()
        self._open[incident_id] = found
        while len(self._open) > self.keep:
            self._open.popitem(last=False)
        return found

    def forget(self, incident_id: str) -> None:
        self._open.pop(incident_id, None)


def _reusable(step: Step, mem: _Incident, trig: "plan_mod.Triggers",
              new: FrozenSet[str], observation: Observation,
              now: float) -> Optional[_Answer]:
    """The earlier answer that still stands for this step, or ``None``: measure it."""
    key = plan_mod.step_key(step)
    prev = mem.answers.get(key)
    if prev is None or prev.item.status in BLIND_STATUSES:
        return None
    if observation.state is IncidentState.CLOSED:
        return None if step.tool in plan_mod.ON_CLOSE else prev
    wanted = trig.by_key.get(key) or frozenset({step.requested_by})
    if step.tool == plan_mod.INVENTORY_TOOL:
        renew = {f"rule:{rule}" for rule in plan_mod.REREAD_INVENTORY}
        return None if any(t.split("@")[0] in renew for t in new) else prev
    if (wanted & new) - trig.standing:
        return None
    if observation.emitted_because is Emit.ESCALATED:
        return None
    live = wanted - trig.standing - {"always"}
    fresh = plan_mod.FRESH_S.get(step.tool, plan_mod.DEFAULT_FRESH_S)
    if live and now - prev.at > fresh:
        return None
    return prev


def _reused(prev: _Answer, step: Step) -> EvidenceItem:
    return dataclasses.replace(prev.item, reason=step.reason,
                               requested_by=step.requested_by,
                               reused_from_seq=prev.item.reused_from_seq or prev.seq)


@dataclass(frozen=True)
class Collected:
    """What travels, and what stays behind under a ref."""

    bundle: EvidenceBundle
    details: Mapping[str, str] = field(default_factory=dict)


def collect(observation: Observation, host: Host, *,
            chat: Optional[Chat] = None,
            steps: Optional[Iterable[Step]] = None,
            registry: Optional[Mapping[str, ToolSpec]] = None,
            tools: Optional[ToolAccess] = None,
            limit: int = DEFAULT_LIMIT,
            total_budget_s: float = TOTAL_BUDGET_S,
            still_open: Optional[Callable[[], bool]] = None,
            flow: Optional["flow_log.FlowLog"] = None,
            agent_budget_s: float = AGENT_BUDGET_S,
            memory: Optional[IncidentMemory] = None) -> Collected:
    """Measure what this observation justifies, in one pass over one station.

    ``tools`` is where the measurements are taken: in this process by default, or on the
    MCP tool server when the station was given one. The stage does not otherwise change —
    the plan, the budget and the bundle are the same either way, which is the point of
    the seam.

    ``chat`` is asked while the table's calls run, never before them: on a CPU its answer
    takes as long as half the plan, and the capture that settles an incident does not
    need it. Its calls join what is left of the queue at their priority — ahead of the
    baseline read — and still run if they arrive after the table is done, as long as they
    arrive inside ``agent_budget_s``. After that the bundle says it did not answer.

    ``flow`` is a visualiser watching, and is the only thing in this signature that
    changes nothing. It is here rather than outside because the plan is built in this
    function: how wide the fan is, and which of its slots the budget cut, are facts no
    wrapper around the tools can see — a watcher given only the calls that happened would
    draw a plan of five where eight were intended, which is the same misreading
    ``NOT_RUN`` exists to prevent in the bundle.
    """
    # An access given to us was already decorated by whoever is watching. One made here is
    # not reachable from out there, so it is decorated here — otherwise the fan-out, the
    # stage an operator most wants to watch happen, is silently missing on a station that
    # takes its measurements in this process.
    access = (tools if tools is not None
              else watch.tools(LocalTools(host, registry), flow))
    reg = dict(registry if registry is not None else access.specs())
    # The plan is built against the specs of the process that will run it: the tool list
    # is where a remote server says which of this station's devices it will accept, and a
    # plan that ignored that pointed the wire tools at a port they were refused.
    todo: List[Step] = (list(steps) if steps is not None
                        else plan(observation, limit, reg))
    # What this incident already measured, when the caller keeps it. A caller that hands
    # in its own steps asked for exactly those, so they all run.
    mem = memory.of(observation.incident_id) if (memory is not None
                                                 and steps is None) else None
    trig = plan_mod.triggers(observation, reg) if mem is not None else None
    new = (trig.present - mem.triggers) if mem is not None else frozenset()
    reused_n = 0
    ran_any = False

    started = time.monotonic()
    asked = (agent_stage.Asked(observation, chat, todo, reg)
             if chat is not None else None)

    open_now = still_open or (lambda: observation.state is IncidentState.OPEN)

    # On the evidence agent's own stage, because that is what the plan is: the first thing
    # this stage does, whether or not a model then widens it. The beat is still the only
    # place the INTENDED width of the fan is visible; what the model adds beats when it
    # answers, below.
    flow_log.note(flow, flow_log.AGENT, label=f"plan seq{observation.record_seq}",
                  grade=observation.severity.value,
                  incident_id=observation.incident_id,
                  detail={"tools": [s.tool for s in todo],
                          "asked_by": [s.requested_by for s in todo],
                          "budget_s": total_budget_s,
                          "from_agent": asked is not None, "origin": access.origin,
                          "reused": [s.tool for s in todo
                                     if mem is not None and _reusable(
                                         s, mem, trig, new, observation,
                                         time.monotonic()) is not None]})

    items: List[EvidenceItem] = []
    details: Dict[str, str] = {}
    queue = list(todo)
    planned = len(queue)
    agent_note = ""
    agent_ms: Optional[int] = None
    agent_budget = min(agent_budget_s, total_budget_s)
    index = -1
    while True:
        if asked is not None and agent_ms is None:
            # Between calls the answer is only looked for; with nothing left to run it is
            # the one thing still worth the wait.
            answer = asked.wait(0.0 if queue
                                else agent_budget - (time.monotonic() - started))
            late = time.monotonic() - started >= agent_budget
            if answer is not None or late or not queue:
                if answer is None:
                    agent_ms = int(round((time.monotonic() - started) * 1000))
                    agent_note = f"{chat.name}: no answer within {agent_budget:g} s"
                else:
                    agent_ms = answer.took_ms
                    agent_note = f"{chat.name}: {answer.note}"
                    queue = _join(queue, answer.steps)
                    planned += len(answer.steps)
                flow_log.note(flow, flow_log.AGENT, label=chat.name,
                              incident_id=observation.incident_id,
                              detail={"note": agent_note, "agent_ms": agent_ms,
                                      "tools": [s.tool for s in
                                                (answer.steps if answer else ())],
                                      "said": answer.said if answer else ""})
        if not queue:
            break
        step = queue.pop(0)
        index += 1
        if mem is not None:
            prev = _reusable(step, mem, trig, new, observation, time.monotonic())
            if prev is not None:
                items.append(_reused(prev, step))
                reused_n += 1
                continue
        spec = reg.get(step.tool)
        expected = spec.max_seconds if spec else 0.0
        elapsed = time.monotonic() - started
        if ran_any and elapsed + expected > total_budget_s:
            items.append(_not_run(step, total_budget_s, elapsed))
            flow_log.note(flow, flow_log.TOOL, phase=flow_log.END, label=step.tool,
                          status=flow_log.NOT_RUN,
                          incident_id=observation.incident_id,
                          detail={"reason": step.reason,
                                  "requested_by": step.requested_by,
                                  "spent_s": round(elapsed, 1),
                                  "budget_s": total_budget_s})
            continue
        measurement = access.call(observation.scope, step.tool, step.args, step.reason,
                                  step.requested_by, incident_open=open_now())
        ran_any = True
        items.append(measurement.item)
        if mem is not None:
            mem.answers[plan_mod.step_key(step)] = _Answer(
                measurement.item, observation.record_seq, time.monotonic())
        if measurement.detail:
            details[_ref(observation, index, step.tool)] = measurement.detail
        for follow in (_after_timeout(measurement.item, step, reg, queue, items),
                       _after_dpll_change(measurement.item, reg, queue, items)):
            if follow is not None:
                queue = _join(queue, [follow])
                planned += 1

    if mem is not None:
        mem.triggers = trig.present
        if observation.state is IncidentState.CLOSED:
            memory.forget(observation.incident_id)
    counts = _counts(items, planned, time.monotonic() - started, details, agent_ms)
    if reused_n:
        counts["reused"] = reused_n
    bundle = EvidenceBundle(
        incident_id=observation.incident_id,
        observation_seq=observation.record_seq,
        produced_by=(PRODUCER if access.origin == "local"
                     else f"{PRODUCER} via mcp"),
        items=tuple(items),
        agent=agent_note,
        counts=counts)
    return Collected(bundle, details)


def _join(queue: List[Step], extra: Iterable[Step]) -> List[Step]:
    """The model's calls, placed in what is left to run where their priority puts them.

    Inserted rather than sorted in: a caller that handed this stage its own list of steps
    handed it an order, and a model answering is no reason to rearrange it.
    """
    at = next((i for i, step in enumerate(queue) if step.priority > PRIORITY_AGENT),
              len(queue))
    return queue[:at] + list(extra) + queue[at:]


#: What a command that outlived its own bound asks next. A read that normally takes a
#: fraction of a second and did not finish says the station is not running work when
#: asked, and that is the fault a starved box shows before any daemon misses a sample.
_STARVED = "host_load"


def _after_timeout(item: EvidenceItem, step: Step, reg: Mapping[str, ToolSpec],
                   queue: List[Step], items: List[EvidenceItem]) -> Optional[Step]:
    """The load read a timed-out call earns, unless it has been read or is on its way.

    Queued at the agent's priority, ahead of the baseline, and still subject to the
    budget: when too little is left it is recorded as not run, which says it was wanted.
    """
    if (item.status is not EvidenceStatus.TIMEOUT or step.tool == _STARVED
            or _STARVED not in reg
            or any(s.tool == _STARVED for s in queue)
            or any(i.tool == _STARVED for i in items)):
        return None
    return Step(_STARVED, {}, f"{step.tool} did not finish inside its own bound: whether "
                              f"this station's CPUs are running what it is asked to",
                f"timeout:{step.tool}", PRIORITY_AGENT)


#: What a DPLL lock read that found a change earns: the pin table, to say whether the
#: clock tree was reconfigured or simply lost what it followed.
_DPLL_LOCK, _DPLL_PINS = "dpll_lock_state", "dpll_pin_config"


def _after_dpll_change(item: EvidenceItem, reg: Mapping[str, ToolSpec],
                       queue: List[Step], items: List[EvidenceItem]) -> Optional[Step]:
    # Not for a change that is all downstream of the servo: its pin table only repeats
    # what the station's own start-up sequence did to an input its PHC feeds.
    if (item.tool != _DPLL_LOCK or not item.summary.startswith("CHANGED")
            or item.summary.startswith("CHANGED downstream")
            or _DPLL_PINS not in reg
            or any(s.tool == _DPLL_PINS for s in queue)
            or any(i.tool == _DPLL_PINS for i in items)):
        return None
    return Step(_DPLL_PINS, {}, "the DPLL's lock or input changed since the healthy "
                                "baseline: was the clock tree reconfigured, or did it lose "
                                "what it followed", "followup:dpll_lock_state",
                PRIORITY_AGENT)


def _not_run(step: Step, budget_s: float, elapsed: float) -> EvidenceItem:
    return EvidenceItem(
        tool=step.tool, reason=step.reason, requested_by=step.requested_by,
        status=EvidenceStatus.NOT_RUN, args=dict(step.args),
        summary=f"not attempted: {elapsed:.0f} s of the {budget_s:.0f} s evidence "
                f"budget was already spent")


def _ref(observation: Observation, index: int, tool: str) -> str:
    """Where the full output of one call can be found afterwards.

    Includes the record it was gathered for: the same tool run for a later observation
    of the same incident measured a different moment, and a ref that collapsed them
    would let a report cite the wrong one.
    """
    return f"seq{observation.record_seq}-{index:02d}-{tool}"


def _counts(items: List[EvidenceItem], planned: int, elapsed: float,
            details: Mapping[str, str],
            agent_ms: Optional[int] = None) -> Dict[str, int]:
    """Numbers that survive every renderer, so "what was looked at" always travels.

    ``agent_ms`` is how long the model took to answer, or how long it was waited for when
    it did not: the first number to look at when a CPU-served model starts adding nothing.
    """
    counts: Dict[str, int] = {"planned": planned, "items": len(items)}
    for status in EvidenceStatus:
        hits = sum(1 for item in items if item.status is status)
        if hits:
            counts[status.value] = hits
    redactions = sum(item.redactions for item in items)
    if redactions:
        counts["redactions"] = redactions
    if details:
        counts["stored_details"] = len(details)
    counts["elapsed_s"] = int(round(elapsed))
    if agent_ms is not None:
        counts["agent_ms"] = agent_ms
    return counts
