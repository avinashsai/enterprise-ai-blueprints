# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The evidence tools as their own process, reached over MCP.

Nothing in this pipeline needs a process boundary here: ``LocalTools`` calls the same
functions in the station's own process, with the same checks. This module exists because
the boundary is worth having for other reasons — the thing that touches the machine can be
restarted, watched, read and stopped on its own, it is the one window an operator looks at
when they want to know what was run on the station, and a second client (a workbench, an
agent framework, a person with ``curl``) can ask it for a measurement without a detector.

WHAT IT SPEAKS. JSON-RPC over ``POST /mcp``: ``initialize``,
``notifications/initialized``, ``tools/list``, ``tools/call``. That is the whole
streamable-HTTP shape of MCP that a tool server needs, on the stdlib, so it runs on a base
station with nothing installed. ``GET /health`` is not MCP; it is for the script that
starts it.

SCOPE, AND WHY IT IS NOT SIMPLY TRUSTED. In one process the scope comes from the record
the detector published, and no caller can widen it. Across a socket the scope has to
travel with the request, which would make "which device may I capture on" a field the
caller fills in. So the server holds a CEILING built from the station's own profile and
intersects every request with it: a caller may narrow the scope to one interface, and
cannot add one the profile does not declare. What it drops is reported, not silently
ignored — a request for the management port comes back as a refusal naming it.

The window and the daemons' printed configuration are taken as given. Both are content of
the record the caller is measuring for, neither authorises anything, and the server has no
better copy of them.

FAILURE. A transport failure is an ``EvidenceStatus.ERROR`` item, never an exception: a
tool server that is down must produce a record saying so, because a station that ships no
evidence and a station that looked and found nothing are the two things this pipeline
exists to keep apart.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .. import clock
from ..contracts import EvidenceItem, EvidenceStatus, Scope, dumps, from_dict, to_dict
from ..detect.profile import Profile
from .toolserver import REGISTRY, ArgSpec, Measurement, ToolSpec

SERVER = "np-evidence-tools"
VERSION = "1"

#: The MCP revision this speaks. Sent back from ``initialize`` as-is; a client asking for
#: another one is answered with this one rather than refused, which is what the spec's
#: version negotiation says to do and is also the only useful behaviour for a server whose
#: entire vocabulary is four methods.
PROTOCOL = "2024-11-05"

#: Where the incident travels. MCP's ``params._meta`` is the sanctioned place for data
#: that is not a tool argument, and the incident is exactly that: the scope, the reason and
#: whether the fault was still open are properties of the request, not of the measurement.
#: Keeping them out of ``arguments`` also means the argument check on the other side sees
#: precisely what a model proposed.
META_KEY = "np/incident"

#: Where a tool's native argument spec travels inside ``tools/list``. A JSON Schema cannot
#: express "this must be an interface of this incident", so the kinds are carried beside it
#: and ``RemoteTools`` rebuilds the real ``ArgSpec``. A client that ignores this key still
#: gets a usable schema.
SPEC_KEY = "np/spec"

#: How much of a window a caller gets when it supplies no incident at all — an
#: exploratory call from something that is not the station. Bounded because a tool that
#: filters by window (the kernel log) would otherwise be asked for everything since boot.
UNSCOPED_WINDOW_S = 300.0

MAX_BODY_BYTES = 4 * 1024 * 1024

_JSONRPC = "2.0"
_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602


# ---------------------------------------------------------------------------
# What may be asked about, on this station
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Ceiling:
    """The station as its profile declares it: the widest scope any caller may have.

    Built from the profile and not from a record, because it has to be knowable before
    the first incident exists — a tool server that learned its limits from the requests
    it received would have no limits.
    """

    station: str = ""
    boot_id: str = ""
    processes: Tuple[str, ...] = ()
    interfaces: Tuple[str, ...] = ()
    pci_addresses: Tuple[str, ...] = ()
    expected_rates: Mapping[str, float] = field(default_factory=dict)
    dpll_clock_ids: Tuple[str, ...] = ()
    dpll_inputs_from_phc: Mapping[str, str] = field(default_factory=dict)
    dpll_normal: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_profile(cls, profile: Profile, boot_id: str = "") -> "Ceiling":
        return cls(station=profile.station,
                   boot_id=boot_id or clock.boot_id(),
                   processes=tuple(profile.processes),
                   interfaces=tuple(profile.interfaces),
                   pci_addresses=tuple(profile.pci_addresses),
                   expected_rates=dict(profile.expected_rates),
                   dpll_clock_ids=tuple(profile.dpll_clock_ids),
                   dpll_inputs_from_phc=dict(profile.dpll_inputs_from_phc),
                   dpll_normal=dict(profile.dpll_normal))

    def narrow(self, scope: Scope) -> Tuple[Scope, Tuple[str, ...]]:
        """The requested scope with everything this station does not declare removed.

        Returns what is left and what was taken away. The caller of this function turns
        the second part into a line in the record: an interface that was asked for and
        refused is a request somebody made, and a bundle that showed only the survivors
        would read as though it had never been made.
        """
        kept: Dict[str, Tuple[str, ...]] = {}
        dropped: List[str] = []
        for field_name, noun, allowed in (
                ("processes", "daemon", self.processes),
                ("interfaces", "interface", self.interfaces),
                ("pci_addresses", "device", self.pci_addresses)):
            asked = tuple(getattr(scope, field_name))
            kept[field_name] = tuple(v for v in asked if v in allowed)
            dropped += [f"{noun} {v}" for v in asked if v not in allowed]
        # The station's DPLLs are the station's to name: what a record asks for is kept
        # where the profile declares it, and a record that names none gets the profile's.
        asked = tuple(getattr(scope, "dpll_clock_ids", ()) or ())
        kept["dpll_clock_ids"] = (tuple(v for v in asked if v in self.dpll_clock_ids)
                                  or tuple(self.dpll_clock_ids))
        dropped += [f"DPLL {v}" for v in asked if v not in self.dpll_clock_ids]
        # Facts about the station's hardware, not about the incident: the profile's.
        kept["dpll_inputs_from_phc"] = dict(self.dpll_inputs_from_phc)
        kept["dpll_normal"] = dict(self.dpll_normal)
        return replace(scope, **kept), tuple(dropped)

    def whole_station(self) -> Scope:
        """The scope a caller that named no incident gets: everything, for a short window.

        Not an empty scope: an empty one denies every tool that takes a device, and the
        denial would say "this incident names no interface" to somebody who never
        mentioned an incident. This is the honest reading of a bare tool call — measure
        this station, now.
        """
        now = clock.uptime_s() or 0.0
        return Scope(boot_id=self.boot_id,
                     window_from_mono_s=max(0.0, now - UNSCOPED_WINDOW_S),
                     window_to_mono_s=now,
                     processes=self.processes, interfaces=self.interfaces,
                     pci_addresses=self.pci_addresses,
                     expected_rates=dict(self.expected_rates),
                     dpll_clock_ids=tuple(self.dpll_clock_ids),
                     dpll_inputs_from_phc=dict(self.dpll_inputs_from_phc),
                     dpll_normal=dict(self.dpll_normal))

    def describe(self) -> Dict[str, Any]:
        return {"station": self.station, "boot_id": self.boot_id,
                "processes": list(self.processes),
                "interfaces": list(self.interfaces),
                "pci_addresses": list(self.pci_addresses)}


@dataclass(frozen=True)
class Incident:
    """The part of a call that is about the fault rather than about the tool."""

    scope: Optional[Scope] = None
    incident_id: str = ""
    reason: str = ""
    requested_by: str = ""
    incident_open: Optional[bool] = None

    @staticmethod
    def parse(meta: Any) -> "Incident":
        """Read ``params._meta['np/incident']``, tolerating anything.

        A malformed incident block is not worth refusing a measurement over: what is
        readable is used, the rest falls back to the whole-station scope, and the item
        that comes back records who asked and why.
        """
        if not isinstance(meta, Mapping):
            return Incident()
        raw = meta.get(META_KEY)
        if not isinstance(raw, Mapping):
            return Incident()
        scope = None
        if isinstance(raw.get("scope"), Mapping):
            try:
                scope = from_dict(Scope, raw["scope"])
            except (TypeError, ValueError, KeyError):
                scope = None
        open_at = raw.get("incident_open")
        return Incident(
            scope=scope,
            incident_id=str(raw.get("incident_id", ""))[:120],
            reason=" ".join(str(raw.get("reason", "")).split())[:200],
            requested_by=str(raw.get("requested_by", ""))[:60],
            incident_open=None if open_at is None else bool(open_at))

    def to_meta(self) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if self.scope is not None:
            body["scope"] = to_dict(self.scope)
        for key, value in (("incident_id", self.incident_id), ("reason", self.reason),
                           ("requested_by", self.requested_by)):
            if value:
                body[key] = value
        if self.incident_open is not None:
            body["incident_open"] = self.incident_open
        return {META_KEY: body}


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def tool_list(ceiling: Ceiling,
              registry: Optional[Mapping[str, ToolSpec]] = None) -> List[Dict[str, Any]]:
    """The registry as MCP tool descriptors, generated — never hand-written.

    The device arguments come out as enums of what this station has. That is not a second
    check (the check is in the toolserver, where it cannot be bypassed); it is so a model
    reading the list proposes a device that exists, instead of spending a call learning
    that ``eth0`` is not one of them.
    """
    reg = registry if registry is not None else REGISTRY
    enums = {"iface": ceiling.interfaces, "process": ceiling.processes,
             "pci": ceiling.pci_addresses}
    out: List[Dict[str, Any]] = []
    for spec in sorted(reg.values(), key=lambda s: s.name):
        properties: Dict[str, Any] = {}
        required: List[str] = []
        for name, arg in spec.args.items():
            properties[name] = _json_schema(arg, enums.get(arg.kind, ()))
            if arg.required and arg.default is None:
                required.append(name)
        schema: Dict[str, Any] = {"type": "object", "properties": properties,
                                  "additionalProperties": False}
        if required:
            schema["required"] = required
        out.append({
            "name": spec.name,
            "description": f"{spec.purpose.strip().rstrip('.')}. Read-only, at most "
                           f"{spec.max_seconds:g} s.",
            "inputSchema": schema,
            "_meta": {SPEC_KEY: {
                "max_seconds": spec.max_seconds,
                "args": {name: {"kind": arg.kind, "required": arg.required,
                                "default": arg.default, "maximum": arg.maximum}
                         for name, arg in spec.args.items()}}},
        })
    return out


def _json_schema(arg: ArgSpec, allowed: Tuple[str, ...]) -> Dict[str, Any]:
    if arg.kind in ("seconds", "count"):
        body: Dict[str, Any] = {
            "type": "number" if arg.kind == "seconds" else "integer",
            "exclusiveMinimum": 0,
            "description": f"{arg.kind}, at most {arg.maximum:g}"
                           if arg.maximum is not None else arg.kind}
        if arg.maximum is not None:
            body["maximum"] = arg.maximum
    else:
        body = {"type": "string", "description": arg.kind}
        if allowed:
            body["enum"] = list(allowed)
    if arg.default is not None:
        body["default"] = arg.default
    return body


class ToolNode(ThreadingHTTPServer):
    """The listening socket, with the tools and the ceiling attached."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: Tuple[str, int], tools, ceiling: Ceiling,
                 registry: Optional[Mapping[str, ToolSpec]] = None,
                 verbose: int = 0) -> None:
        super().__init__(address, _Handler)
        self.tools = tools
        self.ceiling = ceiling
        self.registry = dict(registry if registry is not None else tools.specs())
        self.verbose = verbose
        self.calls = 0

    # -- the four methods --------------------------------------------------
    def dispatch(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        """One JSON-RPC method into its result, or raise ``_Error``."""
        if method == "initialize":
            return {"protocolVersion": PROTOCOL,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER, "version": VERSION,
                                   "station": self.ceiling.station}}
        if method == "tools/list":
            return {"tools": tool_list(self.ceiling, self.registry)}
        if method == "tools/call":
            return self.call(params)
        if method == "ping":
            return {}
        raise _Error(_METHOD_NOT_FOUND, f"this server has no method {method!r}; it has "
                                       "initialize, tools/list, tools/call")

    def call(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        name = str(params.get("name", "")).strip()
        if not name:
            raise _Error(_INVALID_PARAMS, "tools/call needs a name")
        args = params.get("arguments") or {}
        if not isinstance(args, Mapping):
            raise _Error(_INVALID_PARAMS, "arguments must be an object")
        incident = Incident.parse(params.get("_meta"))
        scope, dropped = self.ceiling.narrow(
            incident.scope if incident.scope is not None
            else self.ceiling.whole_station())
        reason = incident.reason or "asked for over MCP"
        if dropped:
            # In the reason, so it lands in the record next to the measurement it
            # changed. The tool still runs: the rest of the scope is legitimate, and a
            # refusal of the whole call would hide which part was the problem.
            reason = f"{reason} [outside this station: {', '.join(dropped)}]"
        measurement = self.tools.call(
            scope, name, args, reason, incident.requested_by or "mcp-client",
            incident_open=incident.incident_open)
        self.calls += 1
        self._say(measurement, name, args, incident)
        item = measurement.item
        body: Dict[str, Any] = {"item": to_dict(item)}
        if measurement.detail:
            # The full output travels back so the station can keep it under a ref. Both
            # processes are on the same box; the payload budget is about what leaves it.
            body["detail"] = measurement.detail
        return {"content": [{"type": "text",
                             "text": item.summary or f"{name}: no output"}],
                "structuredContent": body,
                "isError": item.status is not EvidenceStatus.OK}

    def _say(self, measurement: Measurement, name: str, args: Mapping[str, Any],
             incident: Incident) -> None:
        item = measurement.item
        inner = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
        print(f"[tools] {item.status.value:8} {name}({inner}) "
              f"{item.duration_s or 0.0:.1f} s "
              f"{len(measurement.detail)} B detail "
              f"for {incident.incident_id or 'no incident'} "
              f"({item.requested_by})", flush=True)
        if self.verbose:
            for line in (item.summary or "").splitlines():
                print(f"[tools]   {line}", flush=True)


class _Error(Exception):
    """A JSON-RPC error: the request could not be understood.

    A DENIED tool call is not one of these. It is a result — the server understood
    perfectly and refused, and that refusal belongs in the record rather than in a
    protocol error the caller is free to retry.
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _Handler(BaseHTTPRequestHandler):
    server_version = f"{SERVER}/{VERSION}"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:                                   # noqa: N802
        if self.path.split("?")[0] == "/health":
            node = self.server
            return self._json(200, {"ok": True, "server": SERVER, "version": VERSION,
                                    "protocol": PROTOCOL,
                                    "tools": sorted(node.registry),
                                    "calls": node.calls,
                                    "scope_ceiling": node.ceiling.describe()})
        self._text(404, f"no such path: {self.path}; this server speaks MCP on POST /mcp")

    def do_POST(self) -> None:                                  # noqa: N802
        if self.path.split("?")[0] != "/mcp":
            return self._text(404, f"no such path: {self.path}")
        body = self._body()
        if body is None:
            return
        try:
            request = json.loads(body)
        except json.JSONDecodeError as exc:
            return self._json(200, _error_envelope(None, _PARSE_ERROR, str(exc)))
        if isinstance(request, list):
            # Refused rather than half-supported: a client that batches and gets one
            # answer would silently lose measurements.
            return self._json(200, _error_envelope(
                None, _INVALID_REQUEST, "this server takes one request per POST"))
        if not isinstance(request, Mapping):
            return self._json(200, _error_envelope(None, _INVALID_REQUEST,
                                                   "not a JSON-RPC object"))
        self._one(request)

    def _one(self, request: Mapping[str, Any]) -> None:
        ident = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}
        if not isinstance(params, Mapping):
            params = {}
        if ident is None:
            # A notification: no id, so by JSON-RPC there is nothing to answer, and 202
            # with an empty body is what the MCP HTTP transport says to send.
            return self._empty(202)
        try:
            result = self.server.dispatch(method, params)
        except _Error as exc:
            return self._json(200, _error_envelope(ident, exc.code, exc.message))
        except Exception as exc:                     # noqa: BLE001 - stay up
            # The tools already fail soft one by one; this catches the rest, because a
            # traceback that kills the connection tells the station nothing it can put in
            # a record.
            return self._json(200, _error_envelope(
                ident, _INVALID_REQUEST, f"{type(exc).__name__}: {exc}"))
        self._json(200, {"jsonrpc": _JSONRPC, "id": ident, "result": result})

    # -- plumbing ----------------------------------------------------------
    def _body(self) -> Optional[str]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._text(400, "Content-Length is not a number")
            return None
        if length <= 0:
            self._text(400, "empty body")
            return None
        if length > MAX_BODY_BYTES:
            self._text(413, f"body over {MAX_BODY_BYTES} B")
            return None
        return self.rfile.read(length).decode("utf-8", "replace")

    def _json(self, status: int, payload: Mapping[str, Any]) -> None:
        self._send(status, dumps(dict(payload)).encode("utf-8"), "application/json")

    def _text(self, status: int, text: str) -> None:
        self._send(status, text.encode("utf-8"), "text/plain; charset=utf-8")

    def _empty(self, status: int) -> None:
        self._send(status, b"", "text/plain; charset=utf-8")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        if getattr(self.server, "verbose", 0) >= 2:
            print(f"[tools] {self.address_string()} {fmt % args}", flush=True)


def _error_envelope(ident: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": _JSONRPC, "id": ident,
            "error": {"code": code, "message": message}}


def serve(host: str, port: int, tools, ceiling: Ceiling,
          registry: Optional[Mapping[str, ToolSpec]] = None,
          verbose: int = 0) -> None:
    node = ToolNode((host, port), tools, ceiling, registry=registry, verbose=verbose)
    print(f"[tools] {SERVER}/{VERSION} on {host}:{port}/mcp, protocol {PROTOCOL}",
          flush=True)
    print(f"[tools] station {ceiling.station or 'unnamed'}, boot {ceiling.boot_id}, "
          f"{len(node.registry)} tools: {', '.join(sorted(node.registry))}", flush=True)
    print(f"[tools] may be asked about: "
          f"{', '.join(ceiling.processes) or 'no daemon'} / "
          f"{', '.join(ceiling.interfaces) or 'no interface'}"
          f"{' / ' + ', '.join(ceiling.pci_addresses) if ceiling.pci_addresses else ''}",
          flush=True)
    try:
        node.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[tools] stopped after {node.calls} call(s)", flush=True)
    finally:
        node.server_close()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class RemoteTools:
    """The tools of another process, as a ``ToolAccess``.

    Stateless on purpose — one HTTP request per measurement, no session to keep alive.
    MCP wants an ``initialize`` handshake and this sends one the first time it needs the
    tool list, but nothing here depends on it having happened: a server restarted between
    two measurements answers the second one normally instead of failing until somebody
    reconnects.
    """

    def __init__(self, url: str, timeout_s: float = 90.0,
                 fallback: Optional[Mapping[str, ToolSpec]] = None) -> None:
        self.url = url if url.rstrip("/").endswith("/mcp") else \
            f"{url.rstrip('/')}/mcp"
        self.timeout_s = timeout_s
        self.origin = f"mcp {self.url}"
        self.fallback = REGISTRY if fallback is None else dict(fallback)
        self._specs: Optional[Dict[str, ToolSpec]] = None
        self._next_id = 0
        # Never through a proxy. The tool server is on this box, and a station that
        # exports ``http_proxy`` globally sends even a loopback request to it — which
        # refuses it, and every measurement of the incident is recorded as unreachable.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # -- ToolAccess --------------------------------------------------------
    def specs(self) -> Mapping[str, ToolSpec]:
        """What the server says it has, asked once, and cached only when it answered.

        When it does not answer, the registry in this tree is used for the SHAPES only —
        the same code the server runs, so the plan and the model's catalogue stay
        correct — and every call then returns the transport failure as its own item. The
        alternative, an empty catalogue, would produce a bundle that says nothing was
        worth measuring.
        """
        if self._specs is not None:
            return self._specs
        try:
            self.initialize()
            listed = self.request("tools/list", {})
        except _Unreachable as exc:
            print(f"[tools] {exc} — using the local tool shapes for planning; "
                  f"measurements will record the failure", flush=True)
            return dict(self.fallback)
        specs = {}
        for entry in listed.get("tools") or []:
            spec = _spec_from_entry(entry)
            if spec is not None:
                specs[spec.name] = spec
        self._specs = specs or dict(self.fallback)
        return self._specs

    def call(self, scope: Scope, name: str, args: Mapping[str, Any], reason: str,
             requested_by: str,
             incident_open: Optional[bool] = None) -> Measurement:
        incident = Incident(scope=scope, reason=reason, requested_by=requested_by,
                            incident_open=incident_open,
                            incident_id=_incident_hint(scope))
        params = {"name": name, "arguments": dict(args),
                  "_meta": incident.to_meta()}
        try:
            result = self.request("tools/call", params)
        except _Unreachable as exc:
            return self._unreachable(name, args, reason, requested_by, incident_open,
                                     str(exc))
        body = result.get("structuredContent")
        if not isinstance(body, Mapping) or not isinstance(body.get("item"), Mapping):
            # A server that answered something else is not a measurement. Recorded as
            # an error with what it said, because "the tool server speaks a different
            # protocol" is a fact an operator needs and a model cannot infer.
            text = _text_of(result)[:300]
            return self._unreachable(name, args, reason, requested_by, incident_open,
                                     f"the tool server answered without a "
                                     f"measurement: {text or result}")
        try:
            item = from_dict(EvidenceItem, body["item"])
        except (TypeError, ValueError, KeyError) as exc:
            return self._unreachable(name, args, reason, requested_by, incident_open,
                                     f"unreadable measurement: {exc}")
        return Measurement(item, str(body.get("detail") or ""))

    # -- transport ---------------------------------------------------------
    def initialize(self) -> Dict[str, Any]:
        result = self.request("initialize", {
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "np-station", "version": VERSION}})
        self.notify("notifications/initialized", {})
        return result

    def request(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        self._next_id += 1
        payload = {"jsonrpc": _JSONRPC, "id": self._next_id, "method": method,
                   "params": dict(params)}
        raw = self._post(payload)
        try:
            answer = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise _Unreachable(f"{self.url} answered unparseable JSON: {exc}") from None
        if not isinstance(answer, Mapping):
            raise _Unreachable(f"{self.url} answered {type(answer).__name__}, "
                               "not a JSON-RPC object")
        if "error" in answer:
            error = answer["error"] or {}
            raise _Unreachable(f"{method} refused by {self.url}: "
                               f"{error.get('message', error)}")
        result = answer.get("result")
        return dict(result) if isinstance(result, Mapping) else {}

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        try:
            self._post({"jsonrpc": _JSONRPC, "method": method, "params": dict(params)})
        except _Unreachable:
            pass          # a notification nobody heard changes nothing

    def _post(self, payload: Mapping[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body,
            headers={"Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                return response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise _Unreachable(f"{self.url} answered HTTP {exc.code}: "
                               f"{detail or exc.reason}") from None
        except Exception as exc:                     # noqa: BLE001 - see the docstring
            raise _Unreachable(f"{self.url} did not answer: "
                               f"{type(exc).__name__}: {exc}") from None

    def _unreachable(self, name: str, args: Mapping[str, Any], reason: str,
                     requested_by: str, incident_open: Optional[bool],
                     why: str) -> Measurement:
        return Measurement(EvidenceItem(
            tool=name, reason=reason, requested_by=requested_by or "station",
            status=EvidenceStatus.ERROR, args=dict(args),
            started_mono_s=round(clock.uptime_s() or 0.0, 3), duration_s=0.0,
            incident_open_at_capture=incident_open,
            summary=f"not measured: {why}"))


class _Unreachable(Exception):
    """The server did not produce an answer this client can use."""


def _spec_from_entry(entry: Any) -> Optional[ToolSpec]:
    """One ``tools/list`` entry back into a ``ToolSpec``.

    ``fn`` is a function that raises. These specs describe a tool that runs in another
    process, and calling one here would be a bug of exactly the kind that is invisible
    otherwise — a measurement taken on the wrong box.

    The schema's ``enum`` is read back into ``ArgSpec.allowed``. It is the only place the
    server says which devices its ceiling permits, and dropping it left the station
    planning captures on a port the server refused: every wire read of that incident came
    back DENIED while the plan went on asking for it.
    """
    if not isinstance(entry, Mapping):
        return None
    name = str(entry.get("name", "")).strip()
    if not name:
        return None
    native = ((entry.get("_meta") or {}).get(SPEC_KEY)
              if isinstance(entry.get("_meta"), Mapping) else None)
    if not isinstance(native, Mapping):
        native = {}
    schema = entry.get("inputSchema")
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        properties = {}
    args: Dict[str, ArgSpec] = {}
    for arg_name, raw in (native.get("args") or {}).items():
        if not isinstance(raw, Mapping):
            continue
        args[str(arg_name)] = ArgSpec(
            kind=str(raw.get("kind", "text")),
            required=bool(raw.get("required", True)),
            default=raw.get("default"),
            maximum=raw.get("maximum"),
            allowed=_allowed(properties.get(str(arg_name))))
    try:
        max_seconds = float(native.get("max_seconds", 0.0))
    except (TypeError, ValueError):
        max_seconds = 0.0
    return ToolSpec(name=name,
                    purpose=str(entry.get("description", "")),
                    args=args, max_seconds=max_seconds, fn=_elsewhere)


def _allowed(prop: Any) -> Tuple[str, ...]:
    """The values one property of a tool's schema restricts itself to, if any."""
    if not isinstance(prop, Mapping):
        return ()
    values = prop.get("enum")
    if not isinstance(values, list):
        return ()
    return tuple(str(v) for v in values if isinstance(v, (str, int, float)))


def _elsewhere(context) -> None:
    raise RuntimeError("this tool runs on the MCP tool server, not in this process")


def _text_of(result: Mapping[str, Any]) -> str:
    parts = [str(block.get("text", "")) for block in (result.get("content") or [])
             if isinstance(block, Mapping)]
    return "\n".join(p for p in parts if p)


def _incident_hint(scope: Scope) -> str:
    """Something to print beside a call. The scope carries no incident id."""
    return f"{scope.boot_id[:8]}@{scope.window_to_mono_s:.0f}s" if scope.boot_id else ""


__all__ = ["Ceiling", "Incident", "PROTOCOL", "RemoteTools", "SERVER", "ToolNode",
           "serve", "tool_list"]
