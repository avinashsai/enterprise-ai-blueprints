# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The harness identity a slot MUST attest for an arm, computed offline by the blueprint's own code (from the same
blueprint source the slots run), never read from the slot itself.

  banking-assistant       src/agent.py's own tool path: its MCP server (src/mcp_server) on a free localhost port,
                          agent.build_banking_tools() (the HARNESS_PATH subclass), one tool load -> agent's
                          LAST_ATTESTATION (artifact / instructions / tool spec hashes, tool names).
  customer-support-agent  agent.harness_loader.attest() after the tool registry is imported.
Each runs in its own subprocess with HARNESS_PATH = the arm's artifact (unset for the default); "pod" is dropped.
The helper runs in its own session: on a timeout, an interruption or any exit, the whole process group (the helper
and banking's MCP child) is killed and reaped before this function returns or raises."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import tempfile
from pathlib import Path

_BANK = r'''
import asyncio, json, os, subprocess, sys, time, urllib.request
port = int(os.environ["PROBE_MCP_PORT"])
env = dict(os.environ, MCP_HOST="127.0.0.1", MCP_PORT=str(port))
env.pop("EVAL_CONTROL_ENABLED", None)
mcp = subprocess.Popen([sys.executable, "-B", "-m", "mcp_server.server"], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            import socket
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            break
        except OSError:
            time.sleep(0.25)
    import agent
    tools = agent.build_banking_tools()
    if not tools:
        raise SystemExit("build_banking_tools() returned no tool")
    async def load():
        async with tools[0]:
            pass
    asyncio.run(load())
    att = dict(agent.LAST_ATTESTATION or {})
    att.pop("pod", None)
    print("ATT " + json.dumps(att, sort_keys=True), flush=True)
    print("DEF " + json.dumps({"text": agent.INSTRUCTIONS}), flush=True)
finally:
    mcp.terminate()
    try:
        mcp.wait(10)
    except subprocess.TimeoutExpired:
        mcp.kill()
        mcp.wait()
'''

_CSA = r'''
import json
from tools.registry import import_all_tools
import_all_tools()
from agent import harness_loader
a = harness_loader.attest()
a.pop("pod")
print("ATT " + json.dumps(a, sort_keys=True))
from agent.prompt_builder import SYSTEM_PROMPT_TEMPLATE as T
i_tools, i_rules, i_ctx = (T.index(h) for h in ("## Available Tools", "## Rules", "## Customer Context"))
print("DEF " + json.dumps({"text": T[:i_tools] + T[i_rules:i_ctx]}))   # the editable policy: role text + rules
'''


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _kill_group(proc):
    """Kill and reap the helper's whole process group (it leads its own session)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.communicate(timeout=10)
    except (subprocess.TimeoutExpired, ValueError):
        pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:     # wait until no process of the group is left
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise RuntimeError(f"process group {proc.pid} did not exit after SIGKILL")


def default_fields(blueprint, src, python=sys.executable, timeout=180):
    """The blueprint's own default editable text (banking: agent.INSTRUCTIONS; customer support: the policy = the
    system prompt template's role text + "## Rules" section) and the default tool names. -> {text, tools}."""
    att, d = _run(blueprint, src, None, python, timeout)
    return {"text": d["text"], "tools": att["tools"]}


def expected_attestation(blueprint, src, artifact=None, python=sys.executable, timeout=180):
    """-> {artifact_sha256, instructions_sha256, tools_sha256, tools, memory[, executor]}. artifact: a dict
    (written to a temp file), a path, or None (the default: HARNESS_PATH unset)."""
    return _run(blueprint, src, artifact, python, timeout)[0]


def _run(blueprint, src, artifact, python, timeout):
    """-> (the attestation without "pod", the helper's default text record)."""
    env = {k: v for k, v in os.environ.items()          # the blueprint venv sees no driver PYTHONPATH
           if k not in ("HARNESS_PATH", "POD_UID", "EVAL_CONTROL_ENABLED", "PYTHONPATH")}
    tmp = None
    if isinstance(artifact, dict):
        fd, tmp = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(artifact, f)
        artifact = tmp
    if artifact:
        env["HARNESS_PATH"] = str(Path(artifact).resolve())   # resolved before cwd becomes the blueprint src
    if blueprint == "banking-assistant":
        env.update(ENABLE_MEMORY="false", PROBE_MCP_PORT=str(_free_port()), OPENAI_API_KEY="not-needed",
                   no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
        env["MCP_SERVER_URL"] = f"http://127.0.0.1:{env['PROBE_MCP_PORT']}/mcp"
        code = _BANK
    elif blueprint == "customer-support-agent":
        env.update(MEMORY_ENABLED="false", DB_PATH=os.devnull)
        code = _CSA
    else:
        raise ValueError(f"unknown blueprint {blueprint!r}")
    out = err = ""
    proc = subprocess.Popen([python, "-B", "-c", code], cwd=src, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        err = f"timed out after {timeout} s"
    finally:
        _kill_group(proc)
        if tmp:
            Path(tmp).unlink(missing_ok=True)
    lines = [ln for ln in (out or "").splitlines() if ln.startswith("ATT ")]
    if proc.returncode or not lines:
        raise RuntimeError(f"expected attestation ({blueprint}) failed: {(err or '')[-800:]}")
    att = json.loads(lines[-1][4:])
    att["tools"] = sorted(att.get("tools") or [])
    defs = [ln for ln in (out or "").splitlines() if ln.startswith("DEF ")]
    return att, (json.loads(defs[-1][4:]) if defs else None)
