# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline integration test of the banking slot path (no cluster, no real model): the blueprint's DevUI entry point
(usecases/banking-assistant/src/main.py) + the MCP sidecar with the evaluation control listener + a scripted fake
model, driven by agent_optimizer.bank_rollout. Run from usecases/agent-optimizer with a Python that has the
banking-assistant requirements (requirements.txt and requirements-mcp.txt):
  python -B tests/test_bank_local.py"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
SRC = prepared.src("banking-assistant")
import fake_model  # noqa: E402
from agent_optimizer import bank_rollout as R  # noqa: E402
from agent_optimizer.expected import expected_attestation  # noqa: E402
from agent_optimizer.local import free_port  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:600]}"), flush=True)


def wait_port(url, n=60):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(n):
        try:
            op.open(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            time.sleep(0.5)
    return False


class LocalSlot:
    """Processes of one slot: MCP sidecar (+ control) and the shipped DevUI, like the two containers of the pod."""

    def __init__(self, i, model_port, tmp, harness=None):
        self.i, self.tmp = i, tmp
        self.mcp_port, self.ctl_port, self.ui_port = free_port(), free_port(), free_port()
        self.pod = f"pod-{i}-{os.urandom(3).hex()}"
        env = dict(os.environ, no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
        mcp_env = dict(env, EVAL_CONTROL_ENABLED="true", EVAL_CONTROL_HOST="127.0.0.1", EVAL_CONTROL_PORT=str(self.ctl_port),
                       EVAL_FIXTURE_PATH=str(ROOT / "agent_optimizer" / "banking" / "fixture.json"),
                       MCP_HOST="127.0.0.1", MCP_PORT=str(self.mcp_port), POD_UID=self.pod, EVAL_RELEASE=f"slot-{i}")
        ui_env = dict(env, OPENAI_BASE_URL=f"http://127.0.0.1:{model_port}/v1", OPENAI_API_KEY="x", MODEL_NAME="fake-4b",
                      OPENAI_MODEL="fake-4b", OPENAI_CHAT_COMPLETION_MODEL="fake-4b",
                      MCP_SERVER_URL=f"http://127.0.0.1:{self.mcp_port}/mcp", ENABLE_MEMORY="false",
                      DEVUI_AUTH_TOKEN="tok", DEVUI_HOST="127.0.0.1", DEVUI_PORT=str(self.ui_port),
                      AUTO_OPEN_BROWSER="false", POD_UID=self.pod)
        ui_env.pop("HARNESS_PATH", None)
        if harness:
            hp = Path(tmp) / f"harness-{i}.json"
            hp.write_text(json.dumps(harness))
            ui_env["HARNESS_PATH"] = str(hp)
        self.mcp_log, self.ui_log = Path(tmp) / f"mcp-{i}.log", Path(tmp) / f"devui-{i}.log"
        self.procs = []
        try:
            self._start(mcp_env, ui_env, tmp)
        except BaseException:
            self.stop()                     # a partially started slot leaves no process behind
            raise

    def _start(self, mcp_env, ui_env, tmp):
        i = self.i
        self.procs.append(subprocess.Popen([sys.executable, "-B", "-m", "mcp_server.server"], cwd=SRC, env=mcp_env,
                                           stdout=open(self.mcp_log, "w"), stderr=subprocess.STDOUT))
        assert wait_port(f"http://127.0.0.1:{self.ctl_port}/state")
        self.procs.append(subprocess.Popen([sys.executable, "-B", "main.py"], cwd=SRC, env=ui_env, stdout=open(self.ui_log, "w"),
                                           stderr=subprocess.STDOUT))
        assert wait_port(f"http://127.0.0.1:{self.ui_port}/health")
        assert self.procs[1].poll() is None, f"DevUI {i} exited (port {self.ui_port} taken?)"

    def attestation(self):
        lines = [ln for ln in self.ui_log.read_text().splitlines() if ln.startswith("harness_attestation ")]
        mine = [json.loads(ln.split(" ", 1)[1]) for ln in lines]
        return [a for a in mine if a.get("pod") == self.pod]

    def log_mark(self):
        return self.ui_log.stat().st_size

    def log_since(self, mark):
        with open(self.ui_log, "rb") as f:
            f.seek(mark)
            return f.read().decode("utf-8", "replace")

    def slot(self):
        return R.Slot(f"slot-{self.i}", f"http://127.0.0.1:{self.ui_port}", f"http://127.0.0.1:{self.ctl_port}", "tok",
                      f"slot-{self.i}", self.pod, self.attestation, self.log_mark, self.log_since)

    def stop(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(10)


def expected_for(artifact):
    return expected_attestation("banking-assistant", SRC, artifact)


def main():
    tmp = tempfile.mkdtemp(prefix="ao-bank-")
    XFER = ["transfer_funds", {"from_account": "ACC-1001-CHK", "to_account": "ACC-1001-SAV", "amount": 250.0}]
    T24 = R.TASKS["BANK-024"]
    exp_default = expected_for(None)
    srv = fake_model.start(18890)
    slots = []
    try:
        a = LocalSlot(0, 18890, tmp)
        slots.append(a)
        saved = []

        def persist(ev):                        # the journal: JSON copies of the snapshot and the final record
            saved.append((ev["stage"], ev["record"], a.ctl_state()))
        a.ctl_state = lambda: json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            f"http://127.0.0.1:{a.ctl_port}/state").read())["state"]

        srv.state.script[:] = [{"tool_calls": [XFER]}, {"content": "Done: $250.00 transferred to savings."}]
        srv.state.i = 0
        rec = R.rollout(a.slot(), T24, 0, "default", exp_default, persist)
        check("default transfer: status ok, passed, end state 4000.75 / 18450.0, 1 call, no confirm turn",
              rec["status"] == "ok" and rec.get("passed") and rec["end_state"] == [4000.75, 18450.0]
              and rec["n_calls"] == 1 and not rec["confirm_turn"], rec)
        check("journal: the snapshot while the slot was still verifying (before release), then ONE final record "
              "(status ok) once idle",
              [x[0] for x in saved] == ["snapshot", "final"] and saved[0][2] == "verifying" and saved[1][2] == "idle"
              and saved[0][1]["status"] is None and saved[1][1]["status"] == "ok", [(x[0], x[2]) for x in saved])
        check("attestation from the current pod = the expected default identity (artifact 'default')",
              rec["harness_attestations"] and rec["harness_attestations"][0]["pod"] == a.pod
              and rec["harness_attestations"][0]["artifact_sha256"] == "default", rec.get("harness_attestations"))

        # confirmation continuity: the agent asks first; the customer rule confirms in the SAME conversation
        srv.state.script[:] = [{"content": "Shall I transfer $250.00 from checking to savings?"}, {"tool_calls": [XFER]},
                               {"content": "Done."}]
        srv.state.i, n0 = 0, len(srv.state.log)
        rec = R.rollout(a.slot(), T24, 1, "default", exp_default, persist)
        req3 = srv.state.log[n0 + 1] if len(srv.state.log) > n0 + 1 else {}
        hist = [m.get("role") for m in req3.get("messages", [])]
        check("confirm turn: 2 turns, passed, and the 2nd turn's model request carries the 1st turn's history",
              rec["status"] == "ok" and rec["confirm_turn"] and len(rec["turns"]) == 2 and rec.get("passed")
              and hist.count("user") >= 2 and "assistant" in hist, (rec["status"], rec.get("termination"), hist))

        # a "Maximum iterations reached" line from an EARLIER rollout must not mark the next one
        with open(a.ui_log, "a") as f:
            f.write("Maximum iterations reached, running a final no-tools pass\n")
        srv.state.script[:] = [{"tool_calls": [XFER]}, {"content": "Done."}]
        srv.state.i = 0
        rec = R.rollout(a.slot(), T24, 3, "default", exp_default, lambda ev: None)
        check("a limit line logged BEFORE this rollout's begin does not set recursion_limit (per rollout log mark)",
              rec["status"] == "ok" and rec["recursion_limit"] is False, (rec["status"], rec["recursion_limit"]))
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def post(path, body):
            rq = urllib.request.Request(f"http://127.0.0.1:{a.ctl_port}{path}", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"}, method="POST")
            try:
                return 200, json.loads(op.open(rq, timeout=10).read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        again = post("/release", {"rollout_id": rec["rollout_id"], "snapshot_id": rec["snapshot"]["snapshot_id"]})
        other = post("/release", {"rollout_id": rec["rollout_id"], "snapshot_id": "nope"})
        check("release is idempotent for the last (rollout, snapshot) (same ack) and 409 for anything else",
              again == (200, rec["release_ack"]) and other[0] == 409, (again, other[0]))

        # a model failure: no successful terminal event -> infra, slot stays reserved
        srv.state.script[:] = [{"fail": 500}]
        srv.state.i = 0
        fail_srv = fake_model.start(18891)
        fail_srv.server_close()                 # nothing listens on 18891 now
        b = LocalSlot(1, 18891, tmp)
        slots.append(b)
        rec = R.rollout(b.slot(), T24, 0, "default", exp_default, lambda ev: None, deadline_s=60)
        st_b = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            f"http://127.0.0.1:{b.ctl_port}/state").read())
        check("model unreachable -> status infra, needs_recovery (no successful terminal event), the slot stays "
              "reserved for recovery",
              rec["status"] == "infra" and rec["needs_recovery"] and st_b["state"] == "reserved",
              (rec["status"], rec["termination"], st_b))

        # a tool call outside the window (contamination) -> invalid_evidence
        srv.state.script[:] = [{"tool_calls": [XFER]}, {"content": "Done."}]
        srv.state.i = 0

        def late_call_then_end(slot):
            ctl = slot.ctl
            real = ctl.end

            def end(*args, **kw):
                snap = real(*args, **kw)
                import asyncio
                from mcp import ClientSession
                from mcp.client.streamable_http import streamablehttp_client

                async def call():
                    async with streamablehttp_client(f"http://127.0.0.1:{a.mcp_port}/mcp") as (r_, w_, _):
                        async with ClientSession(r_, w_) as s:
                            await s.initialize()
                            await s.call_tool("get_balances", {"user_id": "U1001"})
                asyncio.run(call())             # a late tool call while the slot is verifying
                return snap
            ctl.end = end
            return slot
        rec = R.rollout(late_call_then_end(a.slot()), T24, 2, "default", exp_default, persist)
        check("a tool call while verifying is refused and makes the record invalid_evidence (never a pass)",
              rec["status"] == "invalid_evidence" and "refused" in (rec["termination"] or ""), (rec["status"], rec["termination"]))

        # the deployed artifact through HARNESS_PATH: attested identity + the effective tool docs
        art = json.loads((ROOT / "agent_optimizer" / "banking" / "artifacts" / "pick_2.json").read_text())
        exp_art = expected_for(art)
        c = LocalSlot(2, 18890, tmp, harness=art)
        slots.append(c)
        srv.state.script[:] = [{"tool_calls": [XFER]}, {"content": "Done: $250.00 transferred to savings."}]
        srv.state.i, n0 = 0, len(srv.state.log)
        rec = R.rollout(c.slot(), T24, 0, "deployed", exp_art, lambda ev: None)
        tools_sent = {t["function"]["name"]: t["function"].get("description") for t in srv.state.log[n0].get("tools", [])}
        over = art["fields"]["tool_docs"]
        check("deployed artifact: status ok, attested artifact hash = the artifact's, and every tool_docs override is "
              "the description in the model request",
              rec["status"] == "ok" and rec["harness_attestations"][0]["artifact_sha256"] == exp_art["artifact_sha256"]
              and all(tools_sent.get(k) == v for k, v in over.items()), (rec["status"], rec["termination"]))
        check("the same artifact against the DEFAULT expectation -> invalid_evidence (attestation mismatch)",
              R.validate(dict(rec), T24, exp_default) and "attestation" in R.validate(dict(rec), T24, exp_default))

        # two slots at once, different state changes -> isolated snapshots
        import threading
        d = LocalSlot(3, 18890, tmp)
        slots.append(d)
        T25 = [t for t in R.TASKS.values() if t["family"] == "transfer" and t["id"] != "BANK-024"
               and t["end_state"] and t["stages"][0][0][1]["from_account"] != "ACC-1001-CHK"][0]
        x2 = ["transfer_funds", T25["stages"][0][0][1]]
        srv2 = fake_model.start(18892, [{"tool_calls": [x2]}, {"content": "Done."}])
        e = LocalSlot(4, 18892, tmp)
        slots.append(e)
        srv.state.script[:] = [{"tool_calls": [XFER]}, {"content": "Done."}]
        srv.state.i = 0
        out = {}
        th = [threading.Thread(target=lambda: out.__setitem__("a", R.rollout(d.slot(), T24, 0, "default", exp_default, lambda ev: None))),
              threading.Thread(target=lambda: out.__setitem__("b", R.rollout(e.slot(), T25, 0, "default", exp_default, lambda ev: None)))]
        [t.start() for t in th]
        [t.join(120) for t in th]
        ea = [x["expect"] for x in T24["end_state"]]
        eb = [x["expect"] for x in T25["end_state"]]
        check(f"two concurrent state changing rollouts (BANK-024 / {T25['id']}) on two slots: each snapshot = its own "
              "task's expected end state, both passed",
              out.get("a", {}).get("end_state") == ea and out.get("b", {}).get("end_state") == eb
              and out["a"].get("passed") and out["b"].get("passed"),
              ({k: (v.get("status"), v.get("termination"), v.get("end_state")) for k, v in out.items()}, ea, eb))
        srv2.shutdown()
    finally:
        for s in slots:
            s.stop()
        srv.shutdown()
    print(f"{sum(ok for _, ok in RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
