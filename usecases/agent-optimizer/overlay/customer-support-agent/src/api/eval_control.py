# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation control plane for the customer support API (usecases/agent-optimizer).

OFF by default: with EVAL_CONTROL_ENABLED unset nothing is installed (no tool guard, no extra port, the real clock),
so a normal deployment behaves exactly as shipped.

When enabled (evaluation slots only), a second listener runs INSIDE the API process (the data layer's process), on
its own host / port, sharing ONE lock with the tool execution (tools.registry.EXECUTION_GUARD):

  POST /begin {"rollout_id", "seed"}  idle -> reserved: the DB file is replaced by the fixture copy (WAL / SHM files
                                      removed), the tools' id generator is reseeded
  POST /end {"rollout_id", "task_id", "assertion_set_hash", "queries": [sql, ...]}
                                      reserved -> verifying, only when no agent request and no tool call is active;
                                      each query must be ONE SELECT and runs on a READ ONLY connection; returns the
                                      snapshot (the first column of the first row per query, ordered as given)
  POST /release {"rollout_id", "snapshot_id"}   verifying -> idle (after the driver persisted the snapshot); echoes
                                      snapshot_id; a repeat of the last release is acknowledged again
  GET  /state                         also the last run_agent exception (type, message) for the driver's records

Fixture (EVAL_FIXTURE_PATH): a gzip compressed SQLite DB (key fixture.db.gz of an evaluation ConfigMap). Its
fixture_meta table gives the version and the frozen "now"; while enabled, the tool modules' clock returns that
"now" and their uuid4() comes from a generator seeded per rollout (as in the offline evaluation runs). Every ack
carries release, pod uid, rollout id and the fixture version / content hash.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import random
import shutil
import sqlite3
import sys
import threading
import uuid as _uuid
from datetime import datetime as _dt
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)

ENABLED = os.getenv("EVAL_CONTROL_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
CONTROL_HOST = os.getenv("EVAL_CONTROL_HOST", "0.0.0.0")  # nosec B104
CONTROL_PORT = int(os.getenv("EVAL_CONTROL_PORT", "8100"))
FIXTURE_PATH = os.getenv("EVAL_FIXTURE_PATH", "")

LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"state": "idle", "rollout_id": None, "active_requests": 0, "active_tools": 0,
                          "calls": 0, "refused": 0, "snapshot_id": None}
_FIXTURE: Dict[str, Any] = {"version": None, "hash": None, "master": None, "now": None}
_rng = random.Random(0)


class _FrozenDateTime(_dt):
    @classmethod
    def now(cls, tz=None):
        now = _FIXTURE["now"]
        return now if tz is None else now.replace(tzinfo=tz)

    @classmethod
    def utcnow(cls):
        return _FIXTURE["now"]


class _UUID:
    UUID = _uuid.UUID

    @staticmethod
    def uuid4():
        return _uuid.UUID(int=_rng.getrandbits(128), version=4)


def _content_hash(db: str) -> str:
    """Per table, all rows sorted, values as JSON (independent of the sqlite build)."""
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tot = hashlib.md5()  # nosec B324
    for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        rows = sorted(json.dumps(list(r), default=str) for r in c.execute(f'SELECT * FROM "{t}"'))  # nosec B608
        tot.update(f"{t}:{hashlib.md5(chr(10).join(rows).encode()).hexdigest()}\n".encode())  # nosec B324
    c.close()
    return tot.hexdigest()


def _db_path() -> str:
    from config import DB_PATH
    return DB_PATH


def load_fixture() -> None:
    """Unpack the fixture next to the DB, read its version / frozen clock, and freeze the tool modules."""
    if not FIXTURE_PATH:
        raise RuntimeError("EVAL_CONTROL_ENABLED needs EVAL_FIXTURE_PATH (the evaluation fixture)")
    master = os.path.join(os.path.dirname(_db_path()) or ".", ".eval-fixture-master.db")
    with gzip.open(FIXTURE_PATH, "rb") as src, open(master, "wb") as dst:
        shutil.copyfileobj(src, dst)
    c = sqlite3.connect(f"file:{master}?mode=ro", uri=True)
    meta = dict(c.execute("SELECT k, v FROM fixture_meta").fetchall())
    c.close()
    _FIXTURE.update(master=master, version=meta.get("version"), now=_dt.fromisoformat(meta["now"]),
                    hash=_content_hash(master))
    for name, mod in list(sys.modules.items()):
        if name.startswith("tools.") or name == "backend.seed_data":
            if hasattr(mod, "datetime"):
                mod.datetime = _FrozenDateTime
            if hasattr(mod, "uuid"):
                mod.uuid = _UUID


def identity() -> Dict[str, Any]:
    return {"release": os.getenv("EVAL_RELEASE", ""), "pod_uid": os.getenv("POD_UID", ""),
            "fixture_version": _FIXTURE["version"], "fixture_hash": _FIXTURE["hash"],
            "fixture_now": _FIXTURE["now"].isoformat() if _FIXTURE["now"] else None}


def guard_tool(name: str, arguments: Dict[str, Any], run: Callable[..., Dict[str, Any]]) -> Dict[str, Any]:
    """tools.registry.EXECUTION_GUARD: a tool runs only inside reserved(rollout_id)."""
    with LOCK:
        if _STATE["state"] != "reserved":
            _STATE["refused"] += 1
            return {"error": "This service is not available right now."}
        _STATE["active_tools"] += 1
        _STATE["calls"] += 1
    try:
        return run(name, arguments)
    finally:
        with LOCK:
            _STATE["active_tools"] -= 1


def track(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap the API's run_agent: counts active agent executions (end() waits for none). Disabled: fn itself."""
    if not ENABLED:
        return fn

    def tracked(*args: Any, **kwargs: Any) -> Any:
        with LOCK:
            _STATE["active_requests"] += 1
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            # evidence for the driver (the API itself answers a bare HTTP 500): e.g. a model 400 for a too long prompt
            with LOCK:
                _STATE["last_agent_error"] = {"rollout_id": _STATE["rollout_id"], "type": type(e).__name__,
                                              "message": str(e)[:1000]}
            raise
        finally:
            with LOCK:
                _STATE["active_requests"] -= 1
    return tracked


class _Conflict(Exception):
    pass


def begin(rollout_id: str, seed: int) -> Dict[str, Any]:
    with LOCK:
        if _STATE["state"] != "idle":
            raise _Conflict(f"slot is {_STATE['state']}({_STATE['rollout_id']}), not idle")
        if _STATE["active_requests"] or _STATE["active_tools"]:
            raise _Conflict("an agent request or tool call is still active")
        db = _db_path()
        for ext in ("-wal", "-shm", "-journal"):
            try:
                os.unlink(db + ext)
            except FileNotFoundError:
                pass
        shutil.copyfile(_FIXTURE["master"], db)
        _rng.seed(seed)
        _STATE.update(state="reserved", rollout_id=rollout_id, calls=0, refused=0)
        return {"ok": True, "state": "reserved", "rollout_id": rollout_id, "seed": seed, **identity()}


def _one_select(q: str) -> str:
    s = q.strip().rstrip(";").strip()
    if not s.lower().startswith("select") or ";" in s:
        raise ValueError(f"not a single SELECT: {q[:120]!r}")
    return s


def end(rollout_id: str, task_id: str, assertion_set_hash: str, queries: List[str]) -> Dict[str, Any]:
    qs = [_one_select(q) for q in queries]
    with LOCK:
        if _STATE["state"] != "reserved" or _STATE["rollout_id"] != rollout_id:
            raise _Conflict(f"slot is {_STATE['state']}({_STATE['rollout_id']}), not reserved({rollout_id})")
        if _STATE["active_requests"] or _STATE["active_tools"]:
            raise _Conflict(f"{_STATE['active_requests']} agent request(s) / {_STATE['active_tools']} tool call(s) active")
        _STATE["state"] = "verifying"
        calls = _STATE["calls"]
    results = []
    c = sqlite3.connect(f"file:{_db_path()}?mode=ro", uri=True)   # read only: the snapshot cannot change state
    try:
        for q in qs:
            try:
                row = c.execute(q).fetchone()
                results.append({"query": q, "found": row is not None, "value": row[0] if row else None})
            except sqlite3.Error as e:
                results.append({"query": q, "error": f"{type(e).__name__}: {e}"})
    finally:
        c.close()
    snapshot_id = _uuid.uuid4().hex
    with LOCK:
        _STATE["snapshot_id"] = snapshot_id
        refused = _STATE["refused"]
    return {"ok": True, "state": "verifying", "rollout_id": rollout_id, "task_id": task_id,
            "assertion_set_hash": assertion_set_hash, "snapshot_id": snapshot_id, "results": results,
            "tool_calls": calls, "refused_calls": refused, **identity()}


def release(rollout_id: str, snapshot_id: str) -> Dict[str, Any]:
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


def state() -> Dict[str, Any]:
    with LOCK:
        return {"state": _STATE["state"], "rollout_id": _STATE["rollout_id"],
                "active_requests": _STATE["active_requests"], "active_tools": _STATE["active_tools"],
                "last_agent_error": _STATE.get("last_agent_error"), **identity()}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("eval-control " + fmt, *args)

    def _send(self, code: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        self._send(200, state()) if self.path == "/state" else self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/begin":
                self._send(200, begin(str(body["rollout_id"]), int(body.get("seed", 0))))
            elif self.path == "/end":
                self._send(200, end(str(body["rollout_id"]), str(body["task_id"]),
                                    str(body.get("assertion_set_hash", "")), list(body.get("queries", []))))
            elif self.path == "/release":
                self._send(200, release(str(body["rollout_id"]), str(body["snapshot_id"])))
            else:
                self._send(404, {"ok": False, "error": "not found"})
        except _Conflict as e:
            self._send(409, {"ok": False, "error": str(e), **identity()})
        except (KeyError, ValueError, TypeError) as e:
            self._send(400, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def start() -> None:
    """Install the fixture, the clock / id freeze and the tool guard, then the listener (one worker). The control
    state lives in THIS process: the API must run as ONE uvicorn process (startup.sh starts one, no --workers); a
    second worker would fail to bind the control port and exit."""
    from tools import registry
    load_fixture()
    registry.EXECUTION_GUARD = guard_tool
    server = HTTPServer((CONTROL_HOST, CONTROL_PORT), _Handler)
    threading.Thread(target=server.serve_forever, name="eval-control", daemon=True).start()
    logger.info("Evaluation control listener on %s:%s (fixture %s %s, now %s)", CONTROL_HOST, CONTROL_PORT,
                _FIXTURE["version"], _FIXTURE["hash"], _FIXTURE["now"])
