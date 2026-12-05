# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline integration test of the customer support slot path (no cluster, no real model): the blueprint's API
(uvicorn api.server:app, usecases/customer-support-agent/src) with the evaluation control listener + a scripted fake
model, driven by agent_optimizer.csa_rollout.
Run from usecases/agent-optimizer with a Python that has the customer-support-agent requirements:
  python -B tests/test_csa_local.py"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CS = ROOT / "agent_optimizer" / "csa"
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
SRC = prepared.src("customer-support-agent")
import fake_model  # noqa: E402
from agent_optimizer import csa_rollout as R  # noqa: E402

RESULTS = []
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:700]}"), flush=True)


def get(url):
    return json.loads(OP.open(url, timeout=10).read())


def wait_port(url, n=80):
    for _ in range(n):
        try:
            OP.open(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            time.sleep(0.5)
    return False


def call(name, args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


class LocalSlot:
    """The API container of one slot (uvicorn api.server:app, as startup.sh starts it)."""

    def __init__(self, i, model_port, tmp, harness=None, enabled=True, startup_sh=False):
        self.i = i
        self.api_port, self.ctl_port = 18900 + 10 * i, 18901 + 10 * i
        self.pod = f"pod-{i}-{os.urandom(3).hex()}"
        self.dbdir = Path(tmp) / f"db-{i}"
        self.dbdir.mkdir()
        env = {k: v for k, v in os.environ.items() if k != "HARNESS_PATH"}
        env.update(no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost", LLM_BASE_URL=f"http://127.0.0.1:{model_port}/v1",
                   LLM_API_KEY="x", LLM_MODEL="fake-4b", MEMORY_ENABLED="false", TOOL_EXECUTOR="local",
                   DB_PATH=str(self.dbdir / "techgadgets.db"), POD_UID=self.pod, EVAL_RELEASE=f"slot-{i}")
        if enabled:
            env.update(EVAL_CONTROL_ENABLED="true", EVAL_CONTROL_HOST="127.0.0.1", EVAL_CONTROL_PORT=str(self.ctl_port),
                       EVAL_FIXTURE_PATH=str(CS / "fixture.db.gz"))
        if harness:
            env["HARNESS_PATH"] = str(harness)
        self.log = Path(tmp) / f"api-{i}.log"
        if startup_sh:      # the shipped entry point (the image's CMD); the venv's bin first for uvicorn
            env.update(API_PORT=str(self.api_port), PATH=f"{Path(sys.executable).parent}:{env.get('PATH', '')}")
            cmd = ["bash", "startup.sh"]
        else:
            cmd = [sys.executable, "-B", "-m", "uvicorn", "api.server:app", "--host", "127.0.0.1", "--port",
                   str(self.api_port)]
        self.proc = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        try:
            assert wait_port(f"http://127.0.0.1:{self.api_port}/api/v1/health"), self.log.read_text()[-2000:]
            assert self.proc.poll() is None, f"API {i} exited: {self.log.read_text()[-2000:]}"
        except BaseException:
            self.stop()                     # a partially started slot leaves no process behind
            raise

    def attestation(self):
        lines = [ln for ln in self.log.read_text().splitlines() if ln.startswith("harness_attestation ")]
        return [a for a in (json.loads(ln.split(" ", 1)[1]) for ln in lines) if a.get("pod") == self.pod]

    def slot(self):
        return R.Slot(f"slot-{self.i}", f"http://127.0.0.1:{self.api_port}", f"http://127.0.0.1:{self.ctl_port}",
                      f"slot-{self.i}", self.pod, self.attestation)

    def state(self):
        return get(f"http://127.0.0.1:{self.ctl_port}/state")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)


def main():
    tmp = tempfile.mkdtemp(prefix="ao-csa-")
    T21 = R.TASKS["TASK-021"]
    TICKET = call("create_support_ticket", {"customer_id": "CUST-0001", "subject": "Smart lock WiFi disconnects",
                                            "description": "Recurring WiFi disconnects", "priority": "high",
                                            "category": "product_defect"})
    exp_default = R.expected_attestation(SRC)
    pick0 = CS / "artifacts" / "pick_0.json"
    exp_pick0 = R.expected_attestation(SRC, pick0)
    srv = fake_model.start(18990, text_tools=True)
    slots = []
    try:
        a = LocalSlot(0, 18990, tmp)
        slots.append(a)
        saved = []

        def persist(ev):                        # the journal: JSON copies of the snapshot and the final record
            saved.append((ev["stage"], ev["record"], a.state()["state"]))

        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i = 0
        r1 = R.rollout(a.slot(), T21, 0, "default", exp_default, persist, seed=6000)
        tid1 = ((r1["calls"][0]["result"] or {}).get("data") or {}).get("ticket_id") if r1["calls"] else None
        check("default TASK-021: status ok, passed, end state [1], 1 call, fixture csa-fixture-v1 / 89cfd9ed",
              r1["status"] == "ok" and r1.get("passed") and r1["end_state"] == [1] and r1["n_calls"] == 1
              and r1["begin_ack"]["fixture_hash"] == R.FIXTURE_HASH, (r1["status"], r1["termination"], r1.get("category")))
        check("journal: the snapshot while verifying (before release), then ONE final record (status ok) once idle",
              [x[0] for x in saved] == ["snapshot", "final"] and saved[0][2] == "verifying" and saved[1][2] == "idle"
              and saved[1][1]["status"] == "ok" and saved[1][1]["begin_ack"]["fixture_now"] == "2026-11-15T12:00:00",
              [(x[0], x[2]) for x in saved])
        check("attestation from the current pod = the driver's expected default identity",
              r1.get("harness_attestations") and all(r1["harness_attestations"][0].get(k) == v for k, v in exp_default.items()),
              (r1.get("harness_attestations"), exp_default))

        # reset + determinism: the same task again on the same slot, same seed -> the DB is the fixture again
        # (count stays 1) and the ticket id is the same; the clock is the fixture's frozen "now"
        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i = 0
        r2 = R.rollout(a.slot(), T21, 1, "default", exp_default, lambda ev: None, seed=6000)
        tid2 = ((r2["calls"][0]["result"] or {}).get("data") or {}).get("ticket_id") if r2["calls"] else None
        c = sqlite3.connect(f"file:{a.dbdir / 'techgadgets.db'}?mode=ro", uri=True)
        created = c.execute("select created_at from support_tickets where id=?", (tid2,)).fetchone()
        c.close()
        check("begin resets the DB (end state [1] again), seeded ids repeat (same ticket id), frozen clock "
              "(created_at = 2026-11-15T12:00:00)",
              r2["status"] == "ok" and r2["end_state"] == [1] and tid1 and tid1 == tid2
              and created and created[0] == "2026-11-15T12:00:00", (r2["termination"], tid1, tid2, created))

        # model unreachable -> the API answers 500 -> infra, the slot stays reserved
        dead = fake_model.start(18991)
        dead.server_close()
        b = LocalSlot(1, 18991, tmp)
        slots.append(b)
        r3 = R.rollout(b.slot(), T21, 0, "default", exp_default, lambda ev: None, deadline_s=120)
        check("model unreachable -> status infra, needs_recovery, the slot stays reserved; the API's run_agent "
              "exception is recorded as agent_error",
              r3["status"] == "infra" and r3["needs_recovery"] and b.state()["state"] == "reserved"
              and (r3.get("agent_error") or {}).get("type") == "APIConnectionError",
              (r3["status"], r3["termination"], r3.get("agent_error"), b.state()))

        # a tool call while verifying (the API's own tool endpoint) -> refused -> invalid_evidence
        sl = a.slot()
        real_end = sl.ctl.end

        def end_then_late_call(*args, **kw):
            snap = real_end(*args, **kw)
            rq = urllib.request.Request(f"http://127.0.0.1:{a.api_port}/api/v1/tools/get_order_details", method="POST",
                                        headers={"Content-Type": "application/json"},
                                        data=json.dumps({"arguments": {"order_id": "ORD-2025-000502"}}).encode())
            try:
                OP.open(rq, timeout=10)
            except urllib.error.HTTPError:
                pass
            return snap
        sl.ctl.end = end_then_late_call
        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i = 0
        r4 = R.rollout(sl, T21, 2, "default", exp_default, lambda ev: None, seed=6000)
        check("a tool call while verifying is refused and makes the record invalid_evidence (never a pass)",
              r4["status"] == "invalid_evidence" and "refused" in (r4["termination"] or ""), (r4["status"], r4["termination"]))

        # the converted s0 pick via HARNESS_PATH: attested = expected; the overrides reach the model's system prompt
        d = LocalSlot(2, 18990, tmp, harness=pick0)
        slots.append(d)
        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i, n0 = 0, len(srv.state.log)
        r5 = R.rollout(d.slot(), T21, 0, "pick_0", exp_pick0, lambda ev: None, seed=6000)
        sysmsg = srv.state.log[n0]["messages"][0]["content"]
        over = json.loads(pick0.read_text())["fields"]["tool_docs"]
        check("pick_0 artifact: status ok, attested = the driver's expected pick_0 identity, every tool_docs "
              "override in the model's system prompt",
              r5["status"] == "ok" and all(f"  {k}: {v}\n" in sysmsg for k, v in over.items())
              and exp_pick0["artifact_sha256"] != "default", (r5["status"], r5["termination"]))
        bad = R.validate(dict(r5), T21, exp_default)
        check("the same record against the DEFAULT expectation -> invalid_evidence (attestation mismatch)",
              bad and "attestation" in bad, bad)

        # two slots at once: each rollout sees only its own DB
        e = LocalSlot(3, 18990, tmp)
        f = LocalSlot(4, 18992, tmp)
        slots += [e, f]
        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i = 0
        srv2 = fake_model.start(18992, [{"content": TICKET}, {"content": TICKET},
                                        {"content": "Your high priority tickets TKT- have been created."}], text_tools=True)
        out = {}
        th = [threading.Thread(target=lambda: out.__setitem__("e", R.rollout(e.slot(), T21, 0, "default", exp_default,
                                                                             lambda ev: None, seed=1))),
              threading.Thread(target=lambda: out.__setitem__("f", R.rollout(f.slot(), T21, 0, "default", exp_default,
                                                                             lambda ev: None, seed=2)))]
        [t.start() for t in th]
        [t.join(120) for t in th]
        check("two concurrent rollouts on two slots: 1 ticket vs 2 tickets, each snapshot sees only its own DB",
              out.get("e", {}).get("end_state") == [1] and out.get("f", {}).get("end_state") == [2]
              and out["e"]["status"] == "ok" and out["f"]["status"] == "ok",
              ({k: (v.get("status"), v.get("termination"), v.get("end_state")) for k, v in out.items()}))
        srv2.shutdown()

        # disabled (the default deployment): no control port, tools run unguarded, the attestation is still logged
        g = LocalSlot(5, 18990, tmp, enabled=False)
        slots.append(g)
        rq = urllib.request.Request(f"http://127.0.0.1:{g.api_port}/api/v1/tools/get_order_details", method="POST",
                                    headers={"Content-Type": "application/json"},
                                    data=json.dumps({"arguments": {"order_id": "ORD-2024-000151"}}).encode())
        try:
            res, err = json.loads(OP.open(rq, timeout=10).read()), None
        except urllib.error.HTTPError as ex:
            res, err = None, ex.read()
        closed = not wait_port(f"http://127.0.0.1:{g.ctl_port}/state", n=2)
        check("EVAL_CONTROL_ENABLED unset: no control listener, a tool call runs normally, attestation logged",
              closed and res is not None and "This service is not available" not in json.dumps(res)
              and g.attestation(), (closed, res, err))
        # the shipped startup.sh on an evaluation slot starts the API only (no Streamlit process)
        h = LocalSlot(6, 18990, tmp, startup_sh=True)
        slots.append(h)
        time.sleep(2)
        kids = subprocess.run(["pgrep", "-P", str(h.proc.pid), "-a"], capture_output=True, text=True).stdout
        own = subprocess.run(["ps", "-o", "args=", "-p", str(h.proc.pid)], capture_output=True, text=True).stdout
        srv.state.script[:] = [{"content": TICKET}, {"content": "Your high priority ticket TKT- has been created."}]
        srv.state.i = 0
        r8 = R.rollout(h.slot(), T21, 0, "default", exp_default, lambda ev: None, seed=6000)
        check("startup.sh with EVAL_CONTROL_ENABLED: one process = uvicorn (exec), no streamlit; a rollout passes",
              "uvicorn" in own and "streamlit" not in (own + kids) and r8["status"] == "ok" and r8.get("passed"),
              (own, kids, r8["status"], r8["termination"]))
    finally:
        for s in slots:
            s.stop()
        srv.shutdown()
    print(f"{sum(ok for _, ok in RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
