# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The one place a model is allowed to influence what happens on the station.

It gets a narrow job: look at the record and at what the table already plans, and pick
at most a couple of tools from a closed menu that would answer something still open.
Everything that makes that safe is elsewhere — the allowlist, the argument kinds, the
scope check, the time bound — so this module cannot widen what is possible, only choose
within it.

Three properties matter more than the quality of its suggestions.

*It fails open.* A model that is slow, unreachable, cut off or talking nonsense must cost
the pipeline nothing: the deterministic plan already covers the cases the project
understands, and evidence collection continues without the extras. What the model did
is recorded on the bundle, so "the agent added nothing" is distinguishable from "the
agent was never asked" and from "the agent did not answer in time".

*It cannot be the only reason a tool runs.* The table plans first and its steps are
kept when the cap bites. A model deciding that a capture is unnecessary is a model
deleting the evidence that would have contradicted it.

*Nothing waits for it.* It runs on a CPU and takes tens of seconds, so it is asked in a
thread (``Asked``) while the table's calls run, and what it adds joins whatever is left
of the queue.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..contracts import Finding, LineShape, Observation, ServoState, dumps
from ..llm import Chat, ChatError, extract_json
from .plan import PRIORITY_AGENT, Step, scoped_args
from .toolserver import REGISTRY, ArgSpec, ToolSpec

#: How many calls a model may add to a plan. Small on purpose: the interesting failure
#: is a station-wide read spree triggered by one confident sentence.
MAX_EXTRA_CALLS = 2

#: What the answer may cost to generate. Two calls and a sentence are well under a hundred
#: tokens; on a CPU every token past that is time the evidence budget pays for, and a reply
#: still going at the cap is read for the calls it finished (``_complete_calls``).
MAX_TOKENS = 250

_REASON_CAP = 160
#: One line of the record's facts. They are there to choose a tool by, and a line that
#: needs more than this to say which daemon did what is carrying detail no choice uses.
_LINE_CAP = 180
_KEPT = {"findings": 5, "cleared": 3, "abstentions": 3, "servos": 3, "wrote": 3,
         "questions": 3}
_FIELDS_KEPT = 6
_DEVICE_KINDS = ("iface", "process", "pci")
_NUMERIC_KINDS = ("seconds", "count")
_CALLS_OPEN = re.compile(r'"calls"\s*:\s*\[')

_TASK = """
You are the evidence agent on a PTP-synchronised radio base station. A deterministic
detector wrote the record summarised in `record`; the tools in `already_planned` will
run whatever you answer. Times are seconds on the station's monotonic clock (since
boot), which the daemons and the kernel log both stamp with.

Your only job: choose at most `max_calls` tools from `menu` that would answer a question
the record and the planned calls leave open. Prefer a measurement that could CONTRADICT
the record. An empty list is the normal answer when the plan already covers it.

Rules:
- only tools named in `menu`. Each has its arguments filled in already: name it and say
  why. Give `args` only to set one listed under `optional`, or to point the tool at
  another device from `record.devices`
- when `allowed_values` is given, a device must also be one it lists; the station
  refuses the others
- `why` is the question the call answers, in one short sentence
- `note` is one short sentence or empty; nothing in it is run

Answer with JSON only:
{"calls": [{"tool": "...", "why": "..."}], "note": ""}
""".strip()


@dataclass(frozen=True)
class Suggestion:
    """What the agent added, and what happened when it was asked.

    ``note`` travels on the bundle. It is the difference between an agent that had
    nothing to add and an agent that was never reached — which a reader of the report
    would otherwise have to guess at.
    """

    steps: Tuple[Step, ...] = ()
    note: str = ""
    #: The model's own sentence, when it wrote one. Kept off the bundle: the bundle is
    #: evidence, and an unchecked remark from the smallest model in the pipeline would
    #: reach the analyst looking like some.
    said: str = ""
    took_ms: int = 0


def system_prompt() -> str:
    """This stage's task and nothing else — not the reader's guide.

    The guide is sixteen kilobytes written for the analyst, which reads the whole record.
    This model reads a page of facts and a menu on a CPU, where every kilobyte of prompt is
    seconds of prefill the evidence budget pays before the first token of an answer.
    """
    return _TASK + "\n"


def request(observation: Observation, planned: Iterable[Step],
            registry: Optional[Mapping[str, ToolSpec]] = None,
            limit: int = MAX_EXTRA_CALLS) -> Dict[str, Any]:
    """The user turn, as data: the record's facts, what is planned, and the menu."""
    reg = dict(registry if registry is not None else REGISTRY)
    planned = list(planned)
    out: Dict[str, Any] = {
        "record": facts(observation),
        "already_planned": list(dict.fromkeys(step.tool for step in planned)),
        "menu": menu(observation, planned, reg),
        "max_calls": limit,
    }
    permitted = _allowed_values(reg)
    if permitted:
        out["allowed_values"] = permitted
    return out


def suggest(observation: Observation, chat: Chat, planned: Iterable[Step],
            registry: Optional[Mapping[str, ToolSpec]] = None,
            limit: int = MAX_EXTRA_CALLS) -> Suggestion:
    """Ask for extra calls; return the ones that survive validation."""
    started = time.monotonic()
    reg = dict(registry if registry is not None else REGISTRY)
    planned = list(planned)
    asked = request(observation, planned, reg, limit)
    offered = {entry["tool"]: entry for entry in asked["menu"]}
    if not offered:
        return Suggestion((), "not asked: every tool is already planned")

    cut_off = ""
    try:
        reply = chat.complete(system_prompt(), dumps(asked), max_tokens=MAX_TOKENS)
    except ChatError as exc:
        # A reply cut off at ``max_tokens`` arrives as an error carrying what did come
        # back. The calls it finished are as good as those of a reply that finished.
        reply = getattr(exc, "text", None) or ""
        if not reply.strip():
            return Suggestion((), f"not consulted: {exc}", took_ms=_ms(started))
        cut_off = str(exc)

    calls, said, problem = _read(reply)
    if calls is None and cut_off:
        calls = _complete_calls(reply) or None
        problem = f"asked, reply unusable: {cut_off}"
    if calls is None:
        return Suggestion((), problem, took_ms=_ms(started))

    steps, refused, dropped = _validate(calls, observation, offered, reg, planned, limit)
    note = f"added {len(steps)}"
    if cut_off:
        note += f" from a reply cut off at {MAX_TOKENS} tokens"
    if dropped:
        note += f", dropped {len(dropped)} arg ({'; '.join(dropped[:2])})"
    if refused:
        note += f", refused {len(refused)} ({'; '.join(refused[:3])})"
    return Suggestion(tuple(steps), note, said, _ms(started))


def _read(reply: str) -> Tuple[Optional[List[Any]], str, str]:
    """The reply's calls and its note — or ``None``, and what was wrong with it."""
    try:
        payload = extract_json(reply)
    except ChatError as exc:
        return None, "", f"asked, reply unusable: {exc}"
    calls = payload.get("calls")
    if not isinstance(calls, list):
        # The first object is not always the answer: a model that quotes one call before
        # writing its list has the quote read first, and its list after it is still there.
        calls = _complete_calls(reply) or None
        if calls is None:
            return None, "", "asked, reply had no calls list"
    return calls, " ".join(str(payload.get("note") or "").split())[:_REASON_CAP], ""


#: Questions still in flight, by client. A request the collection stopped waiting for
#: keeps running on the model's side — up to the client's own timeout, minutes on a CPU —
#: and asking again beside it would queue the new question behind the stale one.
_IN_FLIGHT: Dict[int, float] = {}
_IN_FLIGHT_LOCK = threading.Lock()


class Asked:
    """One question to the model, in flight beside the table's calls.

    A thread, because the answer takes tens of seconds on a CPU and the table's calls do
    not need it. Daemonic, because a model that never answers must not be what keeps a
    station's process alive at shutdown.
    """

    def __init__(self, observation: Observation, chat: Chat, planned: Iterable[Step],
                 registry: Optional[Mapping[str, ToolSpec]] = None,
                 limit: int = MAX_EXTRA_CALLS) -> None:
        self.started = time.monotonic()
        self._done = threading.Event()
        self._answer: Optional[Suggestion] = None
        key = id(chat)
        with _IN_FLIGHT_LOCK:
            since = _IN_FLIGHT.get(key)
            if since is None:
                _IN_FLIGHT[key] = self.started
        if since is not None:
            self._finish(Suggestion((), f"not asked: its previous question is still "
                                        f"unanswered after {self.started - since:.0f} s"))
            return
        threading.Thread(target=self._run, name="evidence-agent", daemon=True,
                         args=(key, observation, chat, list(planned), registry,
                               limit)).start()

    def wait(self, timeout_s: float) -> Optional[Suggestion]:
        """The answer, if there is one within ``timeout_s``; ``None`` if not yet."""
        self._done.wait(max(0.0, timeout_s))
        return self._answer

    def _run(self, key: int, observation: Observation, chat: Chat, planned: List[Step],
             registry: Optional[Mapping[str, ToolSpec]], limit: int) -> None:
        answer = Suggestion((), "not consulted: the question was abandoned")
        try:
            answer = suggest(observation, chat, planned, registry, limit)
        except Exception as exc:                 # noqa: BLE001 - fails open, see above
            answer = Suggestion((), f"not consulted: {type(exc).__name__}: {exc}",
                                took_ms=_ms(self.started))
        finally:
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT.pop(key, None)
            self._finish(answer)

    def _finish(self, answer: Suggestion) -> None:
        self._answer = answer
        self._done.set()


def facts(observation: Observation) -> Dict[str, Any]:
    """The record, cut to what choosing a tool needs.

    Not the rendered record: that is written for the analyst and costs a CPU-served model
    its whole prefill before it reaches its own task. One line per finding, abstention,
    servo and line shape, each with the numbers that say which daemon did what; how many
    of each were left out is stated, so a short list is not read as a complete one.

    A closing record's findings are all in ``cleared`` and its severity is the recovered
    station's, so both the peak and what cleared are carried: without them the record of
    a four-minute outage reads as a healthy station with nothing to measure.
    """
    scope = observation.scope
    out: Dict[str, Any] = {
        "incident_id": observation.incident_id,
        "severity": observation.severity.value,
        "state": observation.state.value,
        "headline": _clip(observation.headline),
        "onset_mono_s": round(observation.onset_mono_s, 3),
        "window_mono_s": [round(scope.window_from_mono_s, 3),
                          round(scope.window_to_mono_s, 3)],
        "devices": {"processes": list(scope.processes),
                    "interfaces": list(scope.interfaces),
                    "pci": list(scope.pci_addresses)},
    }
    if observation.peak_severity is not None:
        out["peak_severity"] = observation.peak_severity.value
    if observation.recovered_mono_s is not None:
        out["recovered_mono_s"] = round(observation.recovered_mono_s, 3)
    sections = (
        ("findings", [_finding_line(f) for f in observation.findings]),
        ("cleared", [_finding_line(f) for f in observation.cleared]),
        ("abstentions", [_clip(f"{a.code.value} {a.subject}"
                               + (f": {a.detail}" if a.detail else ""))
                         for a in observation.abstentions]),
        ("servos", [_servo_line(s) for s in observation.servos]),
        ("wrote", [_wrote_line(w) for w in observation.wrote]),
        ("questions", [_clip(q) for q in observation.questions]),
    )
    for key, lines in sections:
        if lines:
            out[key] = lines[:_KEPT[key]]
        if len(lines) > _KEPT[key]:
            out[f"{key}_not_shown"] = len(lines) - _KEPT[key]
    return out


def menu(observation: Observation, planned: Iterable[Step],
         registry: Mapping[str, ToolSpec]) -> List[Dict[str, Any]]:
    """The tools this model may choose from: every one the table has not planned.

    Closed, and filled in. A small model handed a catalogue and asked to write calls
    spends its answer on argument syntax and device names; handed the calls already
    written, it has one decision left, the one it is here for. The devices come from the
    scope the way the table's own do (``plan.scoped_args``), so a tool offered here
    points where the table would have pointed it.
    """
    taken = {step.tool for step in planned}
    entries: List[Dict[str, Any]] = []
    for spec in sorted(registry.values(), key=lambda s: s.name):
        if spec.name in taken:
            continue
        entry: Dict[str, Any] = {"tool": spec.name, "does": spec.purpose}
        args = scoped_args(observation, spec, registry)
        if args:
            entry["args"] = args
        optional = {name: f"{arg.kind}, max {_ceiling(spec, arg):g}"
                    for name, arg in spec.args.items()
                    if arg.kind in _NUMERIC_KINDS
                    and (not arg.required or arg.default is not None)}
        if optional:
            entry["optional"] = optional
        entries.append(entry)
    return entries


def _allowed_values(registry: Mapping[str, ToolSpec]) -> Dict[str, List[str]]:
    """The devices this station will accept, by kind, named once rather than per tool.

    The ceiling belongs to the station, not to any one tool, so every tool taking an
    ``iface`` offers the same list — repeating it thirteen times would spend prompt on
    saying one thing. Absent when the tools run in this process, where the scope the
    detector published is the only list there is.

    It is a hint. The mediator is what refuses a device, and its refusal is a fact worth
    keeping in the bundle; this only stops the model spending its two calls learning by
    denial what the server could have told it.
    """
    out: Dict[str, List[str]] = {}
    for spec in registry.values():
        for arg in spec.args.values():
            if arg.kind in _DEVICE_KINDS and arg.allowed:
                known = out.setdefault(arg.kind, [])
                known += [v for v in arg.allowed if v not in known]
    return out


def _validate(calls: List[Any], observation: Observation,
              offered: Mapping[str, Mapping[str, Any]],
              registry: Mapping[str, ToolSpec], planned: List[Step],
              limit: int) -> Tuple[List[Step], List[str], List[str]]:
    """Keep what is on the menu and runnable, and say why each rejection was rejected.

    Rejections are counted rather than discarded because a model that keeps asking for
    a tool this pipeline does not have is telling us something about the gap between
    the record and the question an engineer would ask of it.
    """
    taken = {step.tool for step in planned}
    seen = set()
    steps: List[Step] = []
    refused: List[str] = []
    dropped: List[str] = []
    for call in calls:
        if len(steps) >= limit:
            refused.append("over the call limit")
            break
        if not isinstance(call, Mapping):
            refused.append("not an object")
            continue
        name = str(call.get("tool", ""))
        entry = offered.get(name)
        if entry is None:
            refused.append(f"{name or '<unnamed>'}: "
                           + ("already planned" if name in taken
                              else "not on the menu" if name in registry
                              else "not a tool"))
            continue
        spec = registry[name]
        given = call.get("args") or {}
        if not isinstance(given, Mapping):
            refused.append(f"{name}: args not an object")
            continue
        unknown = sorted(set(map(str, given)) - set(spec.args))
        if unknown:
            refused.append(f"{name}: unknown arg {unknown[0]}")
            continue
        filled = dict(entry.get("args") or {})
        clean, lost, unusable = _sanitise(spec, given)
        unusable = unusable or _not_offered(observation, spec, clean, filled)
        if unusable:
            refused.append(f"{name}: {unusable}")
            continue
        dropped.extend(f"{name}.{one}" for one in lost)
        args = {**filled, **clean}
        if (name, _key(args)) in seen:
            refused.append(f"{name}: asked twice")
            continue
        seen.add((name, _key(args)))
        steps.append(Step(name, args, _reason(call.get("why", call.get("reason"))),
                          "agent", PRIORITY_AGENT))
    return steps, refused, dropped


def _sanitise(spec: ToolSpec,
              args: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
    """Keep the values the tool can take; drop an optional one it cannot.

    The failure this exists for is a model copying the catalogue's own kind back as a
    value — ``{"packets": "count?"}`` — which the mediator refuses, and refusing takes
    the whole call with it. Losing a capture over a placeholder in an argument that has
    a default is the wrong trade: the measurement is the point, and the default is the
    value the table would have used anyway.

    So an argument the tool could fill itself is dropped and reported, while one it
    cannot refuses the call. Nothing is ever substituted for a number the model failed
    to give: the alternative to dropping is inventing, and an invented capture length
    is a measurement nobody asked for reported as one somebody did.
    """
    clean: Dict[str, Any] = {}
    lost: List[str] = []
    for key, value in args.items():
        name = str(key)
        arg = spec.args[name]
        why = _unusable(spec, arg, value)
        if why is None:
            clean[name] = value
            continue
        if arg.required and arg.default is None:      # the mediator's own rule for
            return {}, [], f"{name} {why}"            # "must be supplied"
        lost.append(f"{name}={value!r} {why}")
    return clean, lost, ""


def _unusable(spec: ToolSpec, arg: ArgSpec, value: Any) -> Optional[str]:
    """Why the mediator would refuse this value, or ``None`` if it would not.

    Deliberately only the checks that need no station state: a kind echoed back as a
    value, and a number that is not one or is out of range. Which device is checked
    against the menu, in ``_not_offered``.
    """
    if value is None:
        return "is empty"
    text = str(value).strip()
    if text.rstrip("?") == arg.kind:
        return "is the argument's kind, not a value"
    if arg.kind in _NUMERIC_KINDS:
        try:
            number = float(text)
        except ValueError:
            return "is not a number"
        ceiling = _ceiling(spec, arg)
        if number <= 0 or number > ceiling:
            return f"is outside 0..{ceiling:g}"
    elif len(text) > 200 or any(c in text for c in ";|&$`\n"):
        return "is not a plain value"
    return None


def _not_offered(observation: Observation, spec: ToolSpec, args: Mapping[str, Any],
                 filled: Mapping[str, Any]) -> str:
    """Why a device the model named is not one the menu offers, or ``""``.

    The menu is closed on devices too: the record's own, under the station's ceiling
    when it has one, and whatever the menu filled in. A name outside that would be
    refused by the mediator and kept as DENIED — a slot in the bundle recording that a
    model guessed a port, where the table's own denials are facts about the station.
    """
    for name, value in args.items():
        arg = spec.args[name]
        if arg.kind not in _DEVICE_KINDS or value == filled.get(name):
            continue
        present = {"iface": observation.scope.interfaces,
                   "process": observation.scope.processes,
                   "pci": observation.scope.pci_addresses}[arg.kind]
        if str(value) not in present or (arg.allowed and str(value) not in arg.allowed):
            return f"{name} {value} is not offered"
    return ""


def _complete_calls(text: str) -> List[Any]:
    """The calls a cut-off reply finished writing, in order, and none it did not.

    Decoded one element at a time from the opening of the list, so a call is kept only
    if its closing brace arrived: half a call is not a smaller call, it is a guess at one.
    """
    match = _CALLS_OPEN.search(text)
    if match is None:
        return []
    decoder = json.JSONDecoder()
    calls: List[Any] = []
    index = match.end()
    while True:
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
        if index >= len(text) or text[index] == "]":
            return calls
        try:
            call, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return calls
        calls.append(call)


def _finding_line(finding: Finding) -> str:
    when = ("" if finding.after_onset_s is None
            else f", +{_num(finding.after_onset_s)} s after onset")
    held = "" if finding.still_true else ", no longer true"
    scalars = [(key, value) for key, value in finding.fields.items()
               if isinstance(value, (str, int, float))][:_FIELDS_KEPT]
    values = " ".join(f"{key}={_value(value)}" for key, value in scalars)
    head = f"{finding.rule} {finding.process} ({finding.severity.value}{when}{held})"
    return _clip(head + (f": {values}" if values else ""))


def _servo_line(servo: ServoState) -> str:
    parts = [] if servo.servo is None else [f"servo s{servo.servo}"]
    parts.append(f"{servo.samples} samples")
    if servo.median_abs_offset_ns is not None:
        parts.append(f"median |offset| {_num(servo.median_abs_offset_ns)} ns")
    if servo.worst_abs_offset_ns is not None:
        parts.append(f"worst {_num(servo.worst_abs_offset_ns)} ns")
    cadence = servo.cadence
    if cadence is not None:
        due = "" if cadence.due is None else f" of {cadence.due} due"
        parts.append(f"wrote {cadence.seen}{due}, longest silence "
                     f"{_num(cadence.longest_silence_s)} s"
                     + (" across a restart" if cadence.silence_spans_restart else ""))
        # A mute daemon's other lines are often it naming what it is waiting for.
        noticed = sorted(cadence.notices.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        if noticed:
            parts.append("also " + ", ".join(f"{kind} x{count}"
                                             for kind, count in noticed))
    role = f" ({servo.role})" if servo.role else ""
    return _clip(f"{servo.process}{role}: " + ", ".join(parts))


def _wrote_line(shape: LineShape) -> str:
    # The counts ahead of the shape, so a long shape is what the line cap cuts.
    factor = ("" if shape.times_baseline is None
              else f", {_num(shape.times_baseline)}x its own baseline")
    return _clip(f"{shape.process} {shape.kind}: {shape.in_window} in the window, "
                 f"{shape.versus_baseline}{factor}: \"{shape.shape}\"")


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return _num(value)
    return " ".join(str(value).split())[:60]


def _num(value: float) -> str:
    """Three decimals at most, and none that say nothing: stamps keep their milliseconds."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= _LINE_CAP else text[:_LINE_CAP - 3] + "..."


def _ceiling(spec: ToolSpec, arg: ArgSpec) -> float:
    return arg.maximum if arg.maximum is not None else spec.max_seconds


def _key(args: Mapping[str, Any]) -> Tuple:
    return tuple(sorted((str(k), str(v)) for k, v in args.items()))


def _reason(value: Any) -> str:
    text = " ".join(str(value or "").split())[:_REASON_CAP]
    return text or "requested by the evidence agent, without a stated reason"


def _ms(started: float) -> int:
    return int(round((time.monotonic() - started) * 1000))
