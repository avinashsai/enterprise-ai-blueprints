# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Local slots: evaluation slots that run the blueprint as plain processes on this machine (no Kubernetes).

LocalSlotGroup has the same contract as cluster.SlotGroup (apply / recover / images), so the optimize step drives
either one. Each slot is the blueprint's own entry point, started from its source directory with evaluation on:
  banking-assistant       the MCP server (python -m mcp_server.server, control listener inside) + the DevUI
                          (python main.py), like the two containers of the pod
  customer-support-agent  the API (python -m uvicorn api.server:app, control listener inside)
Every start is a new GENERATION with its own identity (a fresh uuid in POD_UID, like a pod uid) and its own ports,
log files and data directory under the work directory. A slot is healthy only after the same checks as on the
cluster: the control listener reports idle, this slot and this generation, then a discarded probe rollout passes as
valid evidence with the arm's expected attestation (read from the generation's own log).
  apply(arm)     every slot is stopped and started again with the arm's harness file (HARNESS_PATH; unset for the
                 default), then verified; a slot that fails is excluded and recorded
  recover(slot)  the slot's processes are stopped and started again with the same harness, then verified
  close()        stops every process
Each slot runs in its own process session; stopping it terminates (then kills) the whole process group.
The source tree hash of the blueprint (source_manifest) is the slot identity recorded in `images`."""
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import bank_rollout, csa_rollout
from .cluster import BLUEPRINTS, LiveSlot, SlotGroup, SlotUnhealthy, canonical
from .control import Control, ControlError
from .source_manifest import manifest
from .transport import TransportError, request

TOOL_DIR = Path(__file__).resolve().parent
FIXTURE = {"banking-assistant": TOOL_DIR / "banking" / "fixture.json",
           "customer-support-agent": TOOL_DIR / "csa" / "fixture.db.gz"}
_DROP_ENV = ("HARNESS_PATH", "POD_UID", "EVAL_RELEASE", "PYTHONPATH", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
             "LANGFUSE_HOST", "LANGFUSE_BASE_URL")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _stop_group(proc, grace=10):
    """Terminate, then kill, the process group a slot process leads; reap it."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"slot process {proc.pid} did not exit after SIGKILL") from None


class _Generation:
    """The processes of one start of one slot."""

    def __init__(self, name, gen, workdir):
        self.name, self.gen = name, gen
        self.uid = str(uuid.uuid4())
        self.dir = Path(workdir) / name / f"gen-{gen:04d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.procs, self.ports = [], {}
        self.agent_log = None

    def pod(self):
        return {"metadata": {"name": f"{self.name}-gen-{self.gen}", "uid": self.uid}}

    def alive(self):
        return bool(self.procs) and all(p.poll() is None for p in self.procs)

    def stop(self):
        for p in reversed(self.procs):
            _stop_group(p)

    def attestation(self):
        out = []
        if self.agent_log is None or not self.agent_log.exists():
            return out
        for ln in self.agent_log.read_text(encoding="utf-8", errors="replace").splitlines():
            i = ln.find("harness_attestation {")
            if i >= 0:
                try:
                    a = json.loads(ln[i + len("harness_attestation "):])
                except ValueError:
                    continue
                if a.get("pod") == self.uid:
                    out.append(a)
        return out

    def log_mark(self):
        return self.agent_log.stat().st_size if self.agent_log.exists() else 0

    def log_since(self, mark):
        with open(self.agent_log, "rb") as f:
            f.seek(mark)
            return f.read().decode("utf-8", "replace")


class LocalSlotGroup(SlotGroup):
    def __init__(self, blueprint, src, n_slots, journal, model, workdir, python=sys.executable, probe_task=None,
                 wait_s=180, poll_s=0.5, deadline_s=900, images=None, name_prefix=None):
        """model: {"base_url": an OpenAI compatible /v1 URL, "model": the served model name, "api_key": str or None}.
        workdir: a directory for the slots' harness files, logs and data (one subdirectory per slot); it is created
        by the first apply, so it may lie inside a run directory that the search creates."""
        if blueprint not in BLUEPRINTS:
            raise ValueError(f"unknown blueprint {blueprint!r}")
        self.bp, self.cfg = blueprint, BLUEPRINTS[blueprint]
        self.src, self.python = Path(src).resolve(), python
        self.model, self.dir = model, Path(workdir)        # created by the first start, not here
        prefix = name_prefix or self.cfg["short"]
        self.releases = [f"{prefix}-local-{i:02d}" for i in range(1, n_slots + 1)]
        self.journal = journal
        self.wait_s, self.poll_s, self.deadline_s = wait_s, poll_s, deadline_s
        self.fixture = None
        self.probe_task = probe_task or (bank_rollout.TASKS["BANK-001"] if blueprint == "banking-assistant"
                                         else csa_rollout.TASKS["TASK-021"])
        self.arm = None
        self.token = secrets.token_hex(16)              # the local DevUI token (banking); never written to disk
        self.lock = threading.Lock()
        self.current = {}                               # release -> _Generation
        self.gens = {r: 0 for r in self.releases}
        src_id = manifest([(f"usecases/{blueprint}/src", self.src)])["tree_sha256"]
        self.images = images if images is not None else {"lock": threading.Lock(), "baseline": None}
        self._check_images({"source": f"local:{src_id}"})

    # ------------------------------------------------------------------ processes
    def _base_env(self):
        env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
        env.update(no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
        return env

    def _harness_file(self):
        _, artifact, _, _, sha = self.arm
        if artifact is None:
            return None
        path = self.dir / "harness" / f"{sha}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(canonical(artifact), encoding="utf-8")
        return path

    def _spawn(self, g, cmd, env, log):
        f = open(log, "ab")
        try:
            p = subprocess.Popen(cmd, cwd=self.src, env=env, stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        finally:
            f.close()
        g.procs.append(p)
        return p

    def _start(self, release):
        with self.lock:
            self.gens[release] += 1
            g = _Generation(release, self.gens[release], self.dir)
        harness = self._harness_file()
        env = self._base_env()
        ctl = g.ports["control"] = free_port()
        env.update(EVAL_CONTROL_ENABLED="true", EVAL_CONTROL_HOST="127.0.0.1", EVAL_CONTROL_PORT=str(ctl),
                   EVAL_FIXTURE_PATH=str(FIXTURE[self.bp]), EVAL_RELEASE=release, POD_UID=g.uid)
        if harness:
            env["HARNESS_PATH"] = str(harness)
        key = self.model.get("api_key") or "not-needed"
        try:
            if self.bp == "banking-assistant":
                mcp = g.ports["mcp"] = free_port()
                ui = g.ports["api"] = free_port()
                mcp_env = {k: v for k, v in env.items() if k != "HARNESS_PATH"}
                mcp_env.update(MCP_HOST="127.0.0.1", MCP_PORT=str(mcp))
                self._spawn(g, [self.python, "-B", "-m", "mcp_server.server"], mcp_env, g.dir / "mcp.log")
                self._wait_tcp(g, mcp)
                ui_env = {k: v for k, v in env.items() if not k.startswith("EVAL_")}
                ui_env.update(OPENAI_BASE_URL=self.model["base_url"], OPENAI_API_KEY=key,
                              MODEL_NAME=self.model["model"], MCP_SERVER_URL=f"http://127.0.0.1:{mcp}/mcp",
                              ENABLE_MEMORY="false", DEVUI_AUTH_TOKEN=self.token, DEVUI_HOST="127.0.0.1",
                              DEVUI_PORT=str(ui), AUTO_OPEN_BROWSER="false")
                g.agent_log = g.dir / "devui.log"
                self._spawn(g, [self.python, "-B", "main.py"], ui_env, g.agent_log)
                self._wait_http(g, f"http://127.0.0.1:{ui}/health")
            else:
                api = g.ports["api"] = free_port()
                env.update(LLM_BASE_URL=self.model["base_url"], LLM_API_KEY=key, LLM_MODEL=self.model["model"],
                           MEMORY_ENABLED="false", TOOL_EXECUTOR="local", DB_PATH=str(g.dir / "store.db"))
                g.agent_log = g.dir / "api.log"
                self._spawn(g, [self.python, "-B", "-m", "uvicorn", "api.server:app", "--host", "127.0.0.1",
                                "--port", str(api)], env, g.agent_log)
                self._wait_http(g, f"http://127.0.0.1:{api}/api/v1/health")
        except BaseException:
            g.stop()
            raise
        with self.lock:
            self.current[release] = g
        return g

    def _wait_tcp(self, g, port):
        end = time.monotonic() + self.wait_s
        while time.monotonic() < end:
            if not g.alive():
                raise SlotUnhealthy(f"{g.name}: a process exited during start (logs in {g.dir})")
            try:
                socket.create_connection(("127.0.0.1", port), 0.5).close()
                return
            except OSError:
                time.sleep(self.poll_s)
        raise SlotUnhealthy(f"{g.name}: port {port} not listening after {self.wait_s} s")

    def _wait_http(self, g, url):
        end = time.monotonic() + self.wait_s
        last = None
        while time.monotonic() < end:
            if not g.alive():
                raise SlotUnhealthy(f"{g.name}: a process exited during start (logs in {g.dir})")
            try:
                request("GET", url, time.monotonic() + 5)
                return
            except TransportError as e:
                if e.kind == "http":            # it answers: the server is up
                    return
                last = e
            time.sleep(self.poll_s)
        raise SlotUnhealthy(f"{g.name}: {url} not answering after {self.wait_s} s: {last}")

    def _stop(self, release):
        with self.lock:
            g = self.current.pop(release, None)
        if g is not None:
            g.stop()

    # ------------------------------------------------------------------ verify / apply / recover
    def _rollout_slot(self, release, g):
        api = f"http://127.0.0.1:{g.ports['api']}"
        ctl = f"http://127.0.0.1:{g.ports['control']}"
        if self.bp == "customer-support-agent":
            return csa_rollout.Slot(release, api, ctl, release, g.uid, g.attestation)
        return bank_rollout.Slot(release, api, ctl, self.token, release, g.uid, g.attestation, g.log_mark,
                                 g.log_since)

    def _verify_gen(self, release, g):
        if not g.alive():
            raise SlotUnhealthy(f"{release}: a slot process is not running (logs in {g.dir})")
        st = self._first_state(Control(f"http://127.0.0.1:{g.ports['control']}", timeout=30))
        ident = self.cfg["rollout"].identity({"rollout_id": None, "release": release, "pod_uid": g.uid})
        ident.pop("rollout_id")
        want = {"state": "idle", **ident}
        bad = {k: st.get(k) for k in want if st.get(k) != want[k]}
        if bad:
            raise SlotUnhealthy(f"control state {bad} != {want}")
        live = LiveSlot(release, g.pod(), self._rollout_slot(release, g), {"source": self.images["baseline"]["source"]})
        live.restarts = {}
        rec = self._probe(live, self.arm[2])
        if rec["status"] != "ok":
            raise SlotUnhealthy(f"probe {rec['status']}: {rec['termination']}")
        return live

    def verify(self, release):
        with self.lock:
            g = self.current.get(release)
        if g is None:
            raise SlotUnhealthy(f"{release}: not running")
        return self._verify_gen(release, g)

    def _restart(self, release):
        self._stop(release)
        return self._verify_gen(release, self._start(release))

    def _apply_one(self, release):
        try:
            return self._restart(release)
        except (SlotUnhealthy, ControlError) as e:
            self._stop(release)
            return {"release": release, "reason": f"{type(e).__name__}: {str(e)[:300]}"}

    def apply(self, arm_name, artifact, expected):
        """Start every slot on the arm's harness. -> (healthy LiveSlots, excluded [{release, reason}], seconds)."""
        t0 = time.monotonic()
        sha = expected["artifact_sha256"]
        self.arm = (arm_name, artifact, expected, None, sha)
        with ThreadPoolExecutor(len(self.releases)) as ex:
            outs = list(ex.map(self._apply_one, self.releases))
        healthy = [o for o in outs if isinstance(o, LiveSlot)]
        excluded = [o for o in outs if isinstance(o, dict)]
        secs = round(time.monotonic() - t0, 1)
        self.journal({"event": "apply", "blueprint": self.bp, "arm": arm_name, "artifact_sha256": sha,
                      "mode": "local", "healthy": [{"release": s.release, "pod_uid": s.pod_uid} for s in healthy],
                      "excluded": excluded, "seconds": secs})
        return healthy, excluded, secs

    def recover(self, live):
        """Restart the slot on the same harness. -> a new LiveSlot, or raises SlotUnhealthy (the slot is lost)."""
        t0 = time.monotonic()
        ok, why = False, "fatal"
        try:
            new = self._restart(live.release)
            ok, why = True, None
            return new
        except (SlotUnhealthy, ControlError) as e:
            self._stop(live.release)
            ok, why = False, f"{type(e).__name__}: {str(e)[:300]}"
            raise SlotUnhealthy(why) from e
        finally:
            self.journal({"event": "recover", "blueprint": self.bp, "release": live.release,
                          "old_pod_uid": live.pod_uid, "ok": ok, "reason": why,
                          "seconds": round(time.monotonic() - t0, 1)})

    def close(self):
        for r in list(self.current):
            self._stop(r)
