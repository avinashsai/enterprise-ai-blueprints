# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The mediator: every measurement on the station passes through this one function.

A model may ask for a tool. It may not choose what a tool is, which arguments are
acceptable, how long it may run, or which device it may point at. All of that is
decided here, before anything executes, and the decision is recorded — a refusal is an
``EvidenceStatus.DENIED`` item in the bundle, not a silence, because "we did not look"
and "we looked and found nothing" are different facts about a station.

FOUR CHECKS, IN THIS ORDER.

*Allowlist.* The tool name must be registered. There is no escape hatch, no pass-through
argument, no shell.

*Arguments.* Names and kinds must match the spec. Unknown keys are refused rather than
ignored: an argument the server does not understand may be one the tool does, and
silently dropping it would run a different measurement than the one that was requested.

*Scope.* An interface must be one this incident is about; a daemon must be one the
profile declares. This is what stops a request to capture on the management port, and
it is enforced against the ``Scope`` the detector published rather than against
anything the requester supplied. When the tools are reached across a process boundary
the scope arrives with the request, and ``mcp.Ceiling`` is what keeps that from being a
way to widen it — a caller may narrow the station's own devices, never add one.

*Time.* Each tool carries its own bound and the host enforces it.

WHAT NEVER COMES BACK. Command lines. A daemon's own printed configuration is evidence;
its argv is the operator's most recent change quoted back, and a pipeline that reports
it as a symptom is describing its own injected fault. Credential-shaped strings are
scrubbed on the way out and counted, so the record says redaction happened.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import (Any, Callable, Dict, List, Mapping, Optional, Protocol,
                    Tuple)

from ..contracts import EvidenceItem, EvidenceStatus, Scope
from ..render import fit_text
from .host import Host

#: How much of a tool's own summary may travel in a payload. The full output goes to
#: the store; two CPU-served models read the summary.
SUMMARY_CAP_BYTES = 1200

#: How long a summary's first line may be. It is the verdict: the one line a table, a
#: flow beat and a model skimming twelve items read, so it has to stand alone and say
#: what was found — never only which tool ran.
HEADLINE_BYTES = 150

_SECRET = re.compile(
    r"(?i)\b(pass(?:word|phrase)?|secret|token|psk|api[_-]?key|bearer)\b"
    r"\s*[:=]?\s*\S+")


@dataclass(frozen=True)
class ArgSpec:
    """What an argument may be. ``kind`` is checked against the incident's scope.

    ``allowed`` is what a server said it would accept for this argument, learned from its
    tool list — the station's own devices, not this incident's. It is a hint for whoever
    fills the argument, never a check: the check is ``_check_one`` below, against the
    scope the detector published, where nothing a caller sends can reach it. Empty when
    the tools run in this process, because there the scope is already at hand.
    """

    kind: str            # iface | process | seconds | count | pci | text
    required: bool = True
    default: Any = None
    maximum: Optional[float] = None
    allowed: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolContext:
    host: Host
    scope: Scope
    args: Mapping[str, Any]
    budget_s: float
    #: Whether an incident was open when this was asked — ``False`` only for the
    #: station's own healthy-state calls, which are the only ones allowed to update what a
    #: tool remembers as normal. ``None`` is a caller that did not say.
    incident_open: Optional[bool] = None


@dataclass(frozen=True)
class ToolResult:
    """What a tool produced: a short summary, and the full text for the store."""

    status: EvidenceStatus
    summary: str
    detail: str = ""
    raw_bytes: int = 0


@dataclass(frozen=True)
class ToolSpec:
    name: str
    purpose: str            # written for the model that may request it
    args: Mapping[str, ArgSpec]
    max_seconds: float
    fn: Callable[[ToolContext], ToolResult]


@dataclass(frozen=True)
class Measurement:
    """One completed call: the item that travels, and the detail that stays."""

    item: EvidenceItem
    detail: str = ""


REGISTRY: Dict[str, ToolSpec] = {}


def tool(name: str, purpose: str, args: Mapping[str, ArgSpec],
         max_seconds: float) -> Callable:
    def register(fn: Callable[[ToolContext], ToolResult]):
        REGISTRY[name] = ToolSpec(name, purpose, dict(args), max_seconds, fn)
        return fn
    return register


class Denied(Exception):
    """A request that will not be run, with the reason a reader needs."""


class ToolServer:
    """Bound to one incident's scope for its lifetime."""

    def __init__(self, host: Host, scope: Scope,
                 registry: Optional[Mapping[str, ToolSpec]] = None) -> None:
        self.host = host
        self.scope = scope
        self.registry = dict(registry if registry is not None else REGISTRY)

    def call(self, name: str, args: Mapping[str, Any], reason: str,
             requested_by: str, incident_open: Optional[bool] = None) -> Measurement:
        started = self._now()
        try:
            spec = self._spec(name)
            checked = self._check_args(spec, args)
        except Denied as exc:
            return self._measurement(name, dict(args), reason, requested_by,
                                     EvidenceStatus.DENIED, str(exc), started,
                                     incident_open)
        context = ToolContext(self.host, self.scope, checked, spec.max_seconds,
                              incident_open=incident_open)
        try:
            result = spec.fn(context)
        except Exception as exc:                      # a tool must not take the run down
            return self._measurement(name, checked, reason, requested_by,
                                     EvidenceStatus.ERROR,
                                     f"{type(exc).__name__}: {exc}", started,
                                     incident_open)
        summary, redactions = _scrub(result.summary)
        detail, more = _scrub(result.detail)
        item = EvidenceItem(
            tool=name, reason=reason, requested_by=requested_by,
            status=result.status, args=checked,
            started_mono_s=round(started, 3),
            duration_s=round(max(0.0, self._now() - started), 3),
            incident_open_at_capture=incident_open,
            summary=fit_text(summary, SUMMARY_CAP_BYTES, f"{name} summary"),
            raw_bytes=result.raw_bytes, redactions=redactions + more)
        return Measurement(item, detail)

    # -- checks ------------------------------------------------------------
    def _spec(self, name: str) -> ToolSpec:
        spec = self.registry.get(name)
        if spec is None:
            raise Denied(f"{name!r} is not on the allowlist "
                         f"({', '.join(sorted(self.registry))})")
        return spec

    def _check_args(self, spec: ToolSpec, args: Mapping[str, Any]) -> Dict[str, Any]:
        unknown = sorted(set(args) - set(spec.args))
        if unknown:
            raise Denied(f"{spec.name} does not take {', '.join(unknown)}")
        out: Dict[str, Any] = {}
        for key, arg in spec.args.items():
            if key not in args or args[key] is None:
                if arg.required and arg.default is None:
                    raise Denied(f"{spec.name} needs {key}{self._absent(arg)}")
                if arg.default is not None:
                    out[key] = arg.default
                continue
            out[key] = self._check_one(spec, key, arg, args[key])
        return out

    def _absent(self, arg: ArgSpec) -> str:
        """Why an argument the plan should have filled came through empty.

        A step is planned even when its argument cannot be filled, so that the bundle
        records "nothing looked at the daemon" instead of leaving a hole. That only
        helps if the denial names the missing scope rather than reading like a caller
        that forgot a field.
        """
        scope = {"process": ("daemon", self.scope.processes),
                 "iface": ("interface", self.scope.interfaces),
                 "pci": ("device", self.scope.pci_addresses)}.get(arg.kind)
        if scope is None:
            return ""
        noun, known = scope
        if not known:
            return f", and this incident names no {noun}"
        return f", one of {', '.join(known)}"

    def _check_one(self, spec: ToolSpec, key: str, arg: ArgSpec, value: Any) -> Any:
        if arg.kind == "iface":
            if str(value) not in self.scope.interfaces:
                raise Denied(f"{value!r} is not an interface of this incident "
                             f"({', '.join(self.scope.interfaces) or 'none known'})")
            return str(value)
        if arg.kind == "process":
            if str(value) not in self.scope.processes:
                raise Denied(f"{value!r} is not a daemon of this incident "
                             f"({', '.join(self.scope.processes) or 'none known'})")
            return str(value)
        if arg.kind == "pci":
            if str(value) not in self.scope.pci_addresses:
                raise Denied(f"{value!r} is not a device of this incident")
            return str(value)
        if arg.kind in ("seconds", "count"):
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise Denied(f"{key} must be a number, got {value!r}") from None
            ceiling = arg.maximum if arg.maximum is not None else spec.max_seconds
            if number <= 0 or number > ceiling:
                raise Denied(f"{key} must be between 0 and {ceiling}, got {number}")
            return number if arg.kind == "seconds" else int(number)
        text = str(value)
        if len(text) > 200 or any(c in text for c in ";|&$`\n"):
            raise Denied(f"{key} is not a plain value")
        return text

    def _now(self) -> float:
        """The station's uptime, asked of the station — see ``Host.uptime_s``.

        Zero where it cannot be read: a visibly wrong stamp beats an exception raised
        inside the mediator, because the measurement is the valuable part and it has
        already been taken.
        """
        return self.host.uptime_s()

    def _measurement(self, name: str, args: Dict[str, Any], reason: str,
                     requested_by: str, status: EvidenceStatus, summary: str,
                     started: float, incident_open: Optional[bool]) -> Measurement:
        return Measurement(EvidenceItem(
            tool=name, reason=reason, requested_by=requested_by, status=status,
            args=args, started_mono_s=round(started, 3), duration_s=0.0,
            incident_open_at_capture=incident_open, summary=summary))


class ToolAccess(Protocol):
    """How a stage reaches the tools — in this process, or over a socket.

    Everything above this asks for a measurement and is handed one. Whether that meant a
    function call or an MCP request to a server on the same box is deliberately not
    visible here: the checks, the scope and the shape of the answer are identical either
    way, because both paths end in ``ToolServer.call``.

    ``origin`` is carried into the bundle so a record says which one ran it. A
    measurement that came from another process is still this station's measurement, but a
    reader debugging a station with no evidence needs to know there was a socket in the
    way.
    """

    origin: str

    def specs(self) -> Mapping[str, ToolSpec]:
        """The tools that can be called: for the plan, and for the model's catalogue."""

    def call(self, scope: Scope, name: str, args: Mapping[str, Any], reason: str,
             requested_by: str,
             incident_open: Optional[bool] = None) -> Measurement:
        ...


class LocalTools:
    """The tools of this process, called directly. The default everywhere.

    A ``ToolServer`` is bound to one incident's scope, and this is not: it makes one per
    call, because a single station process handles several incidents and a server that
    outlived one of them would carry the wrong scope into the next.
    """

    origin = "local"

    def __init__(self, host: Host,
                 registry: Optional[Mapping[str, ToolSpec]] = None) -> None:
        self.host = host
        self.registry = dict(registry if registry is not None else REGISTRY)

    def specs(self) -> Mapping[str, ToolSpec]:
        return self.registry

    def call(self, scope: Scope, name: str, args: Mapping[str, Any], reason: str,
             requested_by: str,
             incident_open: Optional[bool] = None) -> Measurement:
        return ToolServer(self.host, scope, self.registry).call(
            name, args, reason, requested_by, incident_open=incident_open)


def catalogue(registry: Optional[Mapping[str, ToolSpec]] = None) -> List[dict]:
    """The tool list as it is shown to a model: what it does, what it takes.

    Generated from the registry for the same reason the reader's guide is: a
    hand-maintained catalogue drifts, and a model asking for a tool that no longer
    exists produces a denial nobody can explain.
    """
    reg = registry if registry is not None else REGISTRY
    return [{"tool": spec.name, "purpose": spec.purpose,
             "args": {k: a.kind + ("" if a.required else "?")
                      for k, a in spec.args.items()},
             "max_seconds": spec.max_seconds}
            for spec in sorted(reg.values(), key=lambda s: s.name)]


def _scrub(text: str) -> Tuple[str, int]:
    if not text:
        return "", 0
    scrubbed, count = _SECRET.subn(lambda m: f"{m.group(1)}=[redacted]", text)
    return scrubbed, count
