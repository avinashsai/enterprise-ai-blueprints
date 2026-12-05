# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation control plane for the banking MCP server (usecases/agent-optimizer).

OFF by default: with EVAL_CONTROL_ENABLED unset the tools are registered
unchanged and no extra port is opened, so a normal deployment behaves exactly
as shipped.

When enabled (evaluation slots only), a second listener runs INSIDE this MCP
server process, on its own host / port (EVAL_CONTROL_HOST / EVAL_CONTROL_PORT),
sharing the data objects and ONE lock with the tool functions:

  POST /begin {"rollout_id"}            idle -> reserved(rollout_id) + reset to the fixture
  POST /end   {"rollout_id", "task_id", "assertion_set_hash",
               "reads": [{"tool", "args"}, ...]}
                                        reserved -> verifying (new tool calls are refused);
                                        the frozen READ specifications are executed by calling the
                                        read implementations directly (never a write tool, never
                                        through the tool lock); the snapshot (raw results) is returned
  POST /release {"rollout_id", "snapshot_id"}
                                        verifying -> idle, after the driver has persisted the snapshot
                                        (echoes snapshot_id; a repeat of the last release is acknowledged again)
  GET  /state                           the slot state and its identity

A tool call outside reserved(rollout_id) is refused with an error result and
counted. Every acknowledgement carries: release, pod uid, rollout id, fixture
version / hash and (for /end) task id, assertion set hash and snapshot id.

Fixture: EVAL_FIXTURE_PATH (optional) is a JSON overlay
{"version", "users", "accounts", "balances", "transactions", "loans"} that
extends the seed data once at start; every /begin resets the working set to it.
The listener is a control channel only: it is never a model tool.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import logging
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable

from . import data

logger = logging.getLogger(__name__)

ENABLED = os.getenv("EVAL_CONTROL_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
CONTROL_HOST = os.getenv("EVAL_CONTROL_HOST", "0.0.0.0")  # nosec B104
CONTROL_PORT = int(os.getenv("EVAL_CONTROL_PORT", "8100"))
FIXTURE_PATH = os.getenv("EVAL_FIXTURE_PATH", "")

# Read tools the verification may execute (a fixed allow list; no write tool).
READ_TOOLS = frozenset({"get_user", "find_user", "get_accounts", "get_account_balance", "get_balances",
                        "get_transactions", "get_loans", "get_loan_summary"})

LOCK = threading.Lock()
RAW: dict[str, Callable[..., Any]] = {}        # tool name -> the undecorated implementation
_STATE: dict[str, Any] = {"state": "idle", "rollout_id": None, "active": 0, "refused": 0, "calls": 0,
                          "snapshot_id": None}
_FIXTURE: dict[str, Any] = {"version": "shipped-seed", "hash": None}


def _fixture_hash() -> str:
    snap = {"users": data.USERS, "accounts": data.ACCOUNTS, "balances": data.BALANCES,
            "transactions": data.TRANSACTIONS, "loans": data.LOANS}
    return hashlib.md5(json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()  # nosec B324


def _reset() -> None:
    data.reset()
    data._txn_counter = itertools.count(1000)   # the same confirmation ids in every rollout
    _FIXTURE["hash"] = _fixture_hash()


def load_fixture() -> None:
    """Extend the seed with the overlay (once, at start) and reset the working set."""
    if FIXTURE_PATH:
        with open(FIXTURE_PATH, encoding="utf-8") as fh:
            fx = json.load(fh)
        data._SEED_USERS.extend(fx.get("users", []))
        data._SEED_ACCOUNTS.extend(fx.get("accounts", []))
        data._SEED_BALANCES.update(fx.get("balances", {}))
        data._SEED_TRANSACTIONS.extend(fx.get("transactions", []))
        data._SEED_LOANS.extend(fx.get("loans", []))
        _FIXTURE["version"] = str(fx.get("version", "overlay"))
    _reset()


def identity() -> dict[str, Any]:
    return {"release": os.getenv("EVAL_RELEASE", ""), "pod_uid": os.getenv("POD_UID", ""),
            "fixture_version": _FIXTURE["version"], "fixture_hash": _FIXTURE["hash"]}


def guard(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a tool implementation. Disabled: the function itself (shipped behaviour)."""
    RAW[fn.__name__] = fn
    if not ENABLED:
        return fn

    @functools.wraps(fn)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        with LOCK:
            if _STATE["state"] != "reserved":
                _STATE["refused"] += 1
                return {"error": "This banking service is not available right now."}
            _STATE["active"] += 1
            _STATE["calls"] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                _STATE["active"] -= 1
    return guarded


class _Conflict(Exception):
    pass


def begin(rollout_id: str) -> dict[str, Any]:
    with LOCK:
        if _STATE["state"] != "idle":
            raise _Conflict(f"slot is {_STATE['state']}({_STATE['rollout_id']}), not idle")
        _reset()
        _STATE.update(state="reserved", rollout_id=rollout_id, refused=0, calls=0)
        return {"ok": True, "state": "reserved", "rollout_id": rollout_id, **identity()}


def end(rollout_id: str, task_id: str, assertion_set_hash: str, reads: list[dict[str, Any]]) -> dict[str, Any]:
    for r in reads:
        if not isinstance(r, dict) or r.get("tool") not in READ_TOOLS or not isinstance(r.get("args", {}), dict):
            raise ValueError(f"read spec not allowed: {r!r:.200}")
    with LOCK:
        if _STATE["state"] != "reserved" or _STATE["rollout_id"] != rollout_id:
            raise _Conflict(f"slot is {_STATE['state']}({_STATE['rollout_id']}), not reserved({rollout_id})")
        if _STATE["active"]:    # defensive only: the guard holds LOCK for the whole call, so this cannot be > 0 here
            raise _Conflict(f"{_STATE['active']} tool call(s) still active")
        _STATE["state"] = "verifying"            # from here new tool calls are refused
        calls, refused = _STATE["calls"], _STATE["refused"]
    results = []
    for r in reads:                               # direct calls: no tool lock, no reentry
        try:
            results.append({"tool": r["tool"], "args": r.get("args", {}), "data": RAW[r["tool"]](**r.get("args", {}))})
        except Exception as e:  # noqa: BLE001  # reported to the driver as evidence failure
            results.append({"tool": r["tool"], "args": r.get("args", {}), "error": f"{type(e).__name__}: {e}"})
    snapshot_id = uuid.uuid4().hex
    with LOCK:
        _STATE["snapshot_id"] = snapshot_id
        refused = _STATE["refused"]               # includes calls refused while verifying
    return {"ok": True, "state": "verifying", "rollout_id": rollout_id, "task_id": task_id,
            "assertion_set_hash": assertion_set_hash, "snapshot_id": snapshot_id, "results": results,
            "tool_calls": calls, "refused_calls": refused, **identity()}


def release(rollout_id: str, snapshot_id: str) -> dict[str, Any]:
    """Idempotent for the LAST release: a repeat of the same (rollout_id, snapshot_id) gets the same acknowledgement
    (a lost ack can be retried once); anything else that is not verifying(rollout_id, snapshot_id) is a conflict."""
    with LOCK:
        last = _STATE.get("last_release")
        if last and last["rollout_id"] == rollout_id and last["snapshot_id"] == snapshot_id:
            return dict(last)
        if (_STATE["state"] != "verifying" or _STATE["rollout_id"] != rollout_id
                or _STATE["snapshot_id"] != snapshot_id):
            raise _Conflict(f"slot is {_STATE['state']}({_STATE['rollout_id']}), not verifying({rollout_id})")
        ack = {"ok": True, "state": "idle", "rollout_id": rollout_id, "snapshot_id": snapshot_id,
               "tool_calls": _STATE["calls"], "refused_calls": _STATE["refused"], **identity()}
        _STATE.update(state="idle", rollout_id=None, snapshot_id=None, last_release=ack)
        return dict(ack)


def state() -> dict[str, Any]:
    with LOCK:
        return {"state": _STATE["state"], "rollout_id": _STATE["rollout_id"], "active": _STATE["active"],
                **identity()}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        logger.debug("eval-control " + fmt, *args)

    def _send(self, code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/state":
            self._send(200, state())
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/begin":
                self._send(200, begin(str(body["rollout_id"])))
            elif self.path == "/release":
                self._send(200, release(str(body["rollout_id"]), str(body["snapshot_id"])))
            elif self.path == "/end":
                self._send(200, end(str(body["rollout_id"]), str(body["task_id"]),
                                    str(body.get("assertion_set_hash", "")), list(body.get("reads", []))))
            else:
                self._send(404, {"ok": False, "error": "not found"})
        except _Conflict as e:
            self._send(409, {"ok": False, "error": str(e), **identity()})
        except (KeyError, ValueError, TypeError) as e:
            self._send(400, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def start() -> None:
    """Load the fixture and start the control listener (one worker) in a daemon thread. The control state lives in
    THIS process: the MCP server must run as one process (it does: python -m mcp_server.server); a second process
    would fail to bind the control port and exit."""
    load_fixture()
    server = HTTPServer((CONTROL_HOST, CONTROL_PORT), _Handler)
    threading.Thread(target=server.serve_forever, name="eval-control", daemon=True).start()
    logger.info("Evaluation control listener on %s:%s (fixture %s %s)", CONTROL_HOST, CONTROL_PORT,
                _FIXTURE["version"], _FIXTURE["hash"])
