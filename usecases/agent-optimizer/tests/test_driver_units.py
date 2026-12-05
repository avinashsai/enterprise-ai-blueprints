# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests of the driver's boundaries (no cluster, no model):
  - the agent process's attested memory / executor settings are checked (invalid_evidence otherwise)
  - transport.WorkerNotStopped through the real banking adapter: one fatal final record, then it propagates;
    through Measure._run_pool: fatal, no recovery, no further attempt
  - WorkerNotStopped in the apply probe (cluster.SlotGroup.apply -> verify -> probe -> banking rollout)
  - expected_attestation: a helper that times out leaves no process (the helper AND its MCP child) and no port;
    a relative artifact path resolves against the caller's cwd
  - the Kubernetes client: non JSON 2xx, truncated body, 404, a good answer (a local HTTP API server)
  - pinned warmup: a fast and a slow slot each run exactly their own quota
  - an existing candidate ConfigMap must be immutable; image drift is SlotUnhealthy
  - run_kind: a confirmatory measure needs the default + 3 artifacts
  - levels and releases must be distinct; a summary withholds an arm whose record count differs from the declared
  - the pool's scheduling boundary: two workers, one fails (fatal / failed recovery) while the other waits to reserve
  - transport: a plain response is bounded by the deadline, not SOCKET_TIMEOUT; a silent stream still is
Run from usecases/agent-optimizer with a Python that has the banking-assistant and customer-support-agent requirements:
  python -B tests/test_driver_units.py"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
import test_slot_units as U  # noqa: E402
from agent_optimizer import bank_rollout as B, cluster, csa_rollout as C, measure  # noqa: E402
from agent_optimizer.expected import expected_attestation  # noqa: E402
from agent_optimizer.kube import Kube, KubeError  # noqa: E402
from agent_optimizer.measure import Measure  # noqa: E402
from agent_optimizer.transport import WorkerNotStopped  # noqa: E402

CSA_SRC = prepared.src("customer-support-agent")
check, RESULTS = U.check, U.RESULTS


class RaisingUI(U.StubUI):
    def __init__(self):
        super().__init__([])

    def turn(self, eid, conv, text, deadline=None):
        raise WorkerNotStopped("request worker POST http://x did not stop after it was cancelled")


class FakeGroup:
    def __init__(self):
        self.recovered = 0

    def recover(self, live):
        self.recovered += 1
        return live


class Live:
    def __init__(self, release, slot=None):
        self.release, self.slot, self.pod_uid = release, slot, "pod-a"


def bare_measure(rollout):
    m = Measure.__new__(Measure)
    m._rollout = rollout
    return m


class UnitKube:
    """Just enough of the Kube interface for one banking slot that is already on the default harness."""
    ns = "eval"

    def __init__(self, image="img@sha256:a", cm_immutable=True):
        self.fn = cluster.fullname("rel-a", "banking-assistant")
        self.image, self.cm_immutable = image, cm_immutable
        self.deleted = []                 # a deleted pod is gone for one list, then "replaced" (the stubs keep its uid)

    def get_deployment(self, name):
        return {"spec": {"replicas": 1, "strategy": {"type": "Recreate"},
                         "template": {"metadata": {"annotations": {cluster.ANNOTATION: "default"}},
                                      "spec": {"volumes": [], "containers": []}}}}

    def get_configmap(self, name):
        if name == f"{self.fn}-config":
            return {"data": {"ENABLE_MEMORY": "false"}}
        return {"data": {"harness.json": "{}"}, "immutable": self.cm_immutable}

    def delete_pod(self, name):
        self.deleted.append(name)

    def list_pods(self, selector):
        if len(self.deleted) > getattr(self, "_seen", 0):
            self._seen = len(self.deleted)
            return []
        return [{"metadata": {"name": "p1", "uid": "pod-a"},
                 "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}],
                            "containerStatuses": [{"name": "banking-assistant", "imageID": self.image,
                                                   "restartCount": 0}]}}]

    def get_endpoints(self, svc):
        return {"subsets": [{"addresses": [{"targetRef": {"uid": "pod-a"}}]}]}

    def pod_log(self, *a, **k):
        return ""


class StateCtl:
    def __init__(self, url, timeout=30):
        pass

    def state(self, timeout=None):
        return {"state": "idle", "release": "rel-a", "pod_uid": "pod-a", "fixture_version": B.FIXTURE_VERSION,
                "fixture_hash": B.FIXTURE_HASH}


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ao-drv-"))

    # / V2 the process's own settings
    ctl, (ev, j) = U.StubCtl("rel-a", "pod-a"), U.journal()
    s = U.bank_slot(ctl, U.StubUI([U.xfer_turn()]))
    s.attestation = lambda: [{"pod": "pod-a", "tools": B.TOOL_NAMES, **U.EXP, "memory": True}]
    r = B.rollout(s, U.T24, 0, "default", U.EXP, j)
    check("banking: the agent attests memory true -> invalid_evidence", r["status"] == "invalid_evidence"
          and "memory" in r["termination"], (r["status"], r["termination"]))
    T21 = C.TASKS["TASK-021"]
    att = {"artifact_sha256": "d", "instructions_sha256": "i", "tools_sha256": "t", "tools": ["create_support_ticket"]}

    class CsaCtl:
        def _id(self, rid):
            return {"rollout_id": rid, "release": "rel", "pod_uid": "p", "fixture_version": C.FIXTURE_VERSION,
                    "fixture_hash": C.FIXTURE_HASH, "fixture_now": C.FIXTURE_NOW}

        def begin(self, rid, seed=None, timeout=None):
            return {"ok": True, "state": "reserved", **self._id(rid), "seed": seed}

        def end(self, rid, tid, ash, reads=None, queries=None, timeout=None):
            res = [{"query": q.strip().rstrip(";").strip(), "found": True, "value": 1} for q in queries]
            return {"ok": True, "state": "verifying", **self._id(rid), "task_id": tid, "assertion_set_hash": ash,
                    "snapshot_id": "s1", "results": res, "tool_calls": 1, "refused_calls": 0}

        def release(self, rid, sid, timeout=None):
            return {"ok": True, "state": "idle", **self._id(rid), "snapshot_id": sid, "tool_calls": 1,
                    "refused_calls": 0}
    resp = {"response": "Ticket TKT-1 created.", "metadata": {},
            "tool_calls": [{"name": "create_support_ticket", "arguments": T21["stages"][0][0][1],
                            "result": {"success": True, "data": {"ticket_id": "TKT-1"}}}]}
    outs = {}
    for name, extra in (("ray", {"memory": False, "executor": "ray"}), ("memory", {"memory": True, "executor": "local"}),
                        ("good", {"memory": False, "executor": "local"})):
        s_ = C.Slot("s", "http://x", "http://x", "rel", "p", lambda extra=extra: [{"pod": "p", **att, **extra}])
        s_.ctl, s_.chat = CsaCtl(), (lambda *a, **k: resp)
        outs[name] = C.rollout(s_, T21, 0, "default", att, U.journal()[1], seed=1)
    check("customer support: the API attests executor ray / memory true -> invalid_evidence; local + off -> ok",
          outs["ray"]["status"] == "invalid_evidence" and outs["memory"]["status"] == "invalid_evidence"
          and outs["good"]["status"] == "ok", {n: (o["status"], o["termination"]) for n, o in outs.items()})

    # the fatal cleanup error through the real banking adapter, then through the pool
    ctl, (ev, j) = U.StubCtl("rel-a", "pod-a"), U.journal()
    raised = None
    try:
        B.rollout(U.bank_slot(ctl, RaisingUI()), U.T24, 0, "default", U.EXP, j)
    except WorkerNotStopped as e:
        raised = e
    finals = [e for e in ev if e["stage"] == "final"]
    check("banking adapter: WorkerNotStopped propagates (not turned into infra) after ONE final record "
          "(infra, fatal = true)", raised is not None and len(finals) == 1 and finals[0]["record"]["fatal"] is True,
          (raised, [(e["stage"], e["record"].get("termination")) for e in ev]))
    g = FakeGroup()
    calls = []

    def ro(live, task, trial, arm, journal, seed):
        calls.append(trial)
        return B.rollout(U.bank_slot(U.StubCtl("rel-a", "pod-a"), RaisingUI()), task, trial, arm, U.EXP, journal)
    m = bare_measure(ro)
    alive, lost, fatal, left, _ = m._run_pool(g, [Live("rel-a")], [(U.T24, 0, 0), (U.T24, 1, 1)], lambda e: None,
                                              "default", lambda r: None)
    check("pool: the fatal error is returned for the caller to raise; no recovery, the 2nd attempt never starts",
          isinstance(fatal, WorkerNotStopped) and g.recovered == 0 and calls == [0] and left == 1,
          (fatal, g.recovered, calls, left))

    # the same error inside the apply probe
    saved = (cluster.Control, B.DevUI, B.Control)
    cluster.Control, B.DevUI, B.Control = StateCtl, lambda url, tok: RaisingUI(), lambda url: U.StubCtl("rel-a", "pod-a")
    try:
        grp = cluster.SlotGroup("banking-assistant", UnitKube(), ["rel-a"], lambda e: None, poll_s=0.01, wait_s=1)
        raised = None
        try:
            grp.apply("default", None, dict(U.EXP, artifact_sha256="default"))
        except WorkerNotStopped as e:
            raised = e
        check("apply -> verify -> probe: WorkerNotStopped propagates out of apply (not an excluded slot)",
              raised is not None, raised)

        # image drift and a mutable ConfigMap
        cluster.Control = StateCtl
        imgs = {"lock": threading.Lock(), "baseline": {"banking-assistant": "img@sha256:a"}}
        g2 = cluster.SlotGroup("banking-assistant", UnitKube(image="img@sha256:b"), ["rel-a"], lambda e: None,
                               poll_s=0.01, wait_s=1, images=imgs)
        g2.arm = ("default", None, U.EXP, None, "default")
        try:
            g2.verify("rel-a")
            drift = None
        except cluster.SlotUnhealthy as e:
            drift = str(e)
        check("a pod whose imageID differs from the run's baseline -> SlotUnhealthy before any probe",
              drift and "image drift" in drift, drift)
        g3 = cluster.SlotGroup("banking-assistant", UnitKube(cm_immutable=False), ["rel-a"], lambda e: None)
        try:
            g3.ensure_configmap({}, "ab" * 32)
            mut = None
        except RuntimeError as e:
            mut = str(e)
        check("an existing candidate ConfigMap that is not immutable is refused", mut and "immutable" in mut, mut)
    finally:
        cluster.Control, B.DevUI, B.Control = saved

    # the helper times out: no helper, no MCP child, the port is released
    stub = tmp / "stub-src"
    (stub / "mcp_server").mkdir(parents=True)
    (stub / "mcp_server" / "__init__.py").write_text("")
    pidfile = tmp / "mcp.pid"
    (stub / "mcp_server" / "server.py").write_text(
        "import os, socket, time\n"
        f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "s.bind(('127.0.0.1', int(os.environ['MCP_PORT']))); s.listen(); time.sleep(600)\n")
    (stub / "agent.py").write_text("import time\ntime.sleep(600)\n")
    t0 = time.monotonic()
    try:
        expected_attestation("banking-assistant", stub, None, timeout=4)
        err = None
    except RuntimeError as e:
        err = str(e)
    dt = time.monotonic() - t0
    pid = int(pidfile.read_text()) if pidfile.exists() else None
    alive = pid is not None and Path(f"/proc/{pid}").exists() and "zombie" not in \
        Path(f"/proc/{pid}/status").read_text().lower()
    check(f"helper timeout -> RuntimeError in {dt:.1f} s; the MCP child (pid {pid}) is gone",
          err and "timed out" in err and pid is not None and not alive and dt < 20, (err, pid, alive))

    # a relative artifact path
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        rel = expected_attestation("customer-support-agent", CSA_SRC, "agent_optimizer/csa/artifacts/pick_0.json")
    finally:
        os.chdir(cwd)
    want = expected_attestation("customer-support-agent", CSA_SRC,
                                json.loads((ROOT / "agent_optimizer/csa/artifacts/pick_0.json").read_text()))
    check("a relative artifact path (cwd = optimizer) gives the same identity as the loaded dict",
          rel == want and rel["artifact_sha256"] != "default", (rel, want))

    # the Kube client's error boundary
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if "bad-json" in self.path:
                body = b"<html>nope</html>"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif "truncated" in self.path:
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b'{"data": ')
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR)
            elif "missing" in self.path:
                self.send_response(404)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
            else:
                body = json.dumps({"data": {"k": "v"}, "auth": self.headers.get("Authorization")}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
    srv = serve(H)
    tok = tmp / "token"
    tok.write_text("t0k\n")
    k = Kube("eval", timeout=5, base=f"http://127.0.0.1:{srv.server_port}", token_path=str(tok))
    outs = {}
    for name in ("bad-json", "truncated", "missing", "good"):
        try:
            outs[name] = k.get_configmap(name)
        except KubeError as e:
            outs[name] = e
        except Exception as e:  # noqa: BLE001  # recorded: escaping the boundary is the failure
            outs[name] = ("escaped", type(e).__name__)
    srv.shutdown()
    check("Kube: non JSON 2xx and a truncated body -> KubeError(None); 404 -> not_found; a good answer is "
          "decoded with the bearer token",
          isinstance(outs["bad-json"], KubeError) and outs["bad-json"].status is None
          and isinstance(outs["truncated"], KubeError) and outs["truncated"].status is None
          and isinstance(outs["missing"], KubeError) and outs["missing"].not_found
          and isinstance(outs["good"], dict) and outs["good"]["auth"] == "Bearer t0k",
          {n: repr(v)[:120] for n, v in outs.items()})

    # pinned warmup quotas
    who = []

    def ro2(live, task, trial, arm, journal, seed):
        if live.release == "slow":
            time.sleep(0.3)
        who.append(live.release)
        return {"status": "ok", "needs_recovery": False}
    m = bare_measure(ro2)
    m._run_pool(FakeGroup(), [Live("fast"), Live("slow")], [(None, -1, 0)], lambda e: None, "a", lambda r: None,
                pinned=True)
    pinned = sorted(who)
    who.clear()
    m._run_pool(FakeGroup(), [Live("fast"), Live("slow")], [(None, -1, 0), (None, -2, 0)], lambda e: None, "a",
                lambda r: None)
    check("pinned warmup: each slot runs exactly its own quota (fast 1, slow 1) although one is 0.3 s slower",
          pinned == ["fast", "slow"], (pinned, who))

    # two workers: b is paused right before its first reservation until a has failed and returned
    def two_workers(kind):
        calls = []
        g = FakeGroup()
        if kind == "recovery":
            g.recover = lambda live: (_ for _ in ()).throw(cluster.SlotUnhealthy("new pod never ready"))

        def ro3(live, task, trial, arm, journal, seed):
            calls.append((live.release, trial))
            if kind == "fatal":
                raise WorkerNotStopped("request worker did not stop")
            return {"status": "infra", "needs_recovery": True}

        def pre(release):
            if release == "b":
                while any(t.name == "slot a" and t.is_alive() for t in threading.enumerate()):
                    time.sleep(0.01)
        m = bare_measure(ro3)
        m._pre_reserve = pre
        a_, b_ = Live("a"), Live("b")
        try:
            out = m._run_pool(g, [a_, b_], [(None, 0, 0), (None, 1, 1)], lambda e: None, "x", lambda r: None)
        except Exception as e:  # noqa: BLE001  # an incidental exception is the failure being tested
            return calls, ("escaped", type(e).__name__, str(e))
        return calls, out
    for kind in ("fatal", "recovery"):
        calls, out = two_workers(kind)
        if isinstance(out, tuple) and out and out[0] == "escaped":
            check(f"{kind}: no incidental exception from the pool", False, out)
            continue
        alive, lost, fatal, left, _ = out
        want_fatal = isinstance(fatal, WorkerNotStopped) if kind == "fatal" else fatal is None
        want_lost = [x["release"] for x in lost] == ([] if kind == "fatal" else ["a"])
        check(f"{kind} on slot a while b waits to reserve: b reserves nothing (calls {calls}), 1 attempt "
              f"unstarted, the typed outcome kept, b stays a defined healthy slot (no KeyError)",
              calls == [("a", 0)] and left == 1 and want_fatal and want_lost
              and [s.release for s in alive] == (["a", "b"] if kind == "fatal" else ["b"]),
              (calls, left, fatal, lost, [s.release for s in alive]))

    # run_kind
    arms3 = [{"name": "default", "artifact": None}, {"name": "a", "artifact": {}}, {"name": "b", "artifact": {}}]
    cfg = {"blueprint": "customer-support-agent", "releases": [f"r{i}" for i in range(16)], "arms": arms3,
           "levels": [4, 16]}
    errs = {}
    for kind in ("confirmatory", None, "calibration"):
        try:
            Measure({**cfg, "run_kind": kind}, None, tmp / "x", lambda a: {})
            errs[kind] = None
        except ValueError as e:
            errs[kind] = str(e)
    check("3 arms: confirmatory refused, a missing run_kind refused, calibration accepted",
          errs["confirmatory"] and errs[None] and errs["calibration"] is None, errs)

    # levels and releases: distinct, and a summary never publishes a rate over another count
    errs = {}
    for name, extra in (("duplicate levels", {"levels": [1, 1]}), ("level 0", {"levels": [0]}),
                        ("empty levels", {"levels": []}), ("duplicate releases", {"releases": ["r1", "r1"]})):
        try:
            Measure({**cfg, "run_kind": "calibration", "levels": [1], **extra}, None, tmp / "x", lambda a: {})
            errs[name] = None
        except ValueError as e:
            errs[name] = str(e)
    recs = tmp / "records-dup.jsonl"
    rec = {"arm": "default", "passed": True, "status": "ok", "timings": {"total": 1.0}, "task": "TASK-021",
           "family": "f"}
    recs.write_text("".join(json.dumps({"stage": "final", "level": 1, "round": 0, "record": rec}) + "\n"
                            for _ in range(2)))
    blocks = [{"level": 1, "arm": "default", "round": 0, "status": "complete", "apply_seconds": 0.0,
               "wall_seconds": 1.0, "utilization": 1.0}]
    summ = measure.summarize("customer-support-agent", recs, blocks, ["default"], [1], 1)["levels"]["1"]["default"]
    check("duplicate levels, level 0, empty levels and duplicate releases are refused; 2 final records for 1 "
          "declared attempt -> withheld (no pass rate above 100%)",
          all(errs.values()) and summ["withheld"] and "pass_rate" not in summ, (errs, summ))

    # a confirmatory measure needs the source manifest; calibration does not
    arms4 = arms3 + [{"name": "c", "artifact": {}}]
    man = tmp / "SOURCE.json"
    man.write_text(json.dumps({"schema": "agent-optimizer-source/1", "files": [], "n_files": 0, "tree_sha256": "t"}))
    res = {}
    for name, extra in (("confirmatory, no manifest", {"run_kind": "confirmatory", "source_manifest": str(tmp / "none")}),
                        ("confirmatory, manifest", {"run_kind": "confirmatory", "source_manifest": str(man)}),
                        ("calibration, no manifest", {"run_kind": "calibration", "source_manifest": str(tmp / "none")})):
        try:
            m = Measure({**cfg, "arms": arms4, **extra}, None, tmp / "x", lambda a: {})
            res[name] = m.source
        except ValueError as e:
            res[name] = f"refused: {e}"
    check("confirmatory without a source manifest is refused; with one it records the tree hash; calibration "
          "without one is accepted (source null)",
          str(res["confirmatory, no manifest"]).startswith("refused") and "source manifest" in res["confirmatory, no manifest"]
          and res["confirmatory, manifest"] == {"schema": "agent-optimizer-source/1", "tree_sha256": "t", "n_files": 0}
          and res["calibration, no manifest"] is None, res)

    # the first /state read of a new pod: connection failures retried, nothing else
    from types import SimpleNamespace
    from agent_optimizer.control import Control, ControlError

    def server(script):
        """script: a list of actions per request: "drop" (close, no response), "ok", "500", "notjson"."""
        hits = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                act = script[min(len(hits), len(script) - 1)]
                hits.append(act)
                if act == "drop":
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                body = {"ok": b'{"state": "idle"}', "500": b'{"error": "x"}', "notjson": b"<html>"}[act]
                self.send_response(500 if act == "500" else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, hits

    out = {}
    for name, script, wait in (("2 drops then ok", ["drop", "drop", "ok"], 10), ("http 500", ["500", "ok"], 10),
                               ("not json", ["notjson", "ok"], 10), ("drops past wait_s", ["drop"], 1.5)):
        srv, hits = server(script)
        g = SimpleNamespace(wait_s=wait, poll_s=0.2)
        t0 = time.monotonic()
        try:
            res = cluster.SlotGroup._first_state(g, Control(f"http://127.0.0.1:{srv.server_address[1]}", timeout=5))
        except ControlError as e:
            res = f"ControlError {e.code}"
        out[name] = (res, len(hits), round(time.monotonic() - t0, 1))
        srv.shutdown()
        srv.server_close()
    refused = socket.socket()
    refused.bind(("127.0.0.1", 0))
    port = refused.getsockname()[1]
    refused.close()
    g = SimpleNamespace(wait_s=1.0, poll_s=0.2)
    try:
        cluster.SlotGroup._first_state(g, Control(f"http://127.0.0.1:{port}", timeout=5))
        out["refused"] = "returned"
    except ControlError as e:
        out["refused"] = f"ControlError {e.code}"
    check("first /state: dropped connections are retried (2 drops then ok -> 3 requests, the state), an HTTP 500 and "
          "a non JSON answer are not (1 request, raised), drops past wait_s and a refused port raise",
          out["2 drops then ok"][:2] == ({"state": "idle"}, 3) and out["http 500"][:2] == ("ControlError 500", 1)
          and out["not json"][:2] == ("ControlError None", 1) and out["drops past wait_s"][0] == "ControlError None"
          and out["drops past wait_s"][2] <= 3 and out["refused"] == "ControlError None", out)

    # a plain response may stay silent longer than SOCKET_TIMEOUT (a nonstreaming agent turn); a stream may not
    from agent_optimizer import transport as T

    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            stream = self.path == "/stream"
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: 1\n\n")
                self.wfile.flush()
            time.sleep(1.5)
            body = b'{"answer": "done"}'
            try:
                if not stream:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                self.wfile.write(body)
            except OSError:               # the client already gave up (the stream and past deadline cases)
                pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    saved, T.SOCKET_TIMEOUT = T.SOCKET_TIMEOUT, 0.5
    res = {}
    try:
        for name, path, budget, on_line in (("plain", "/chat", 10, None), ("plain past deadline", "/chat", 1.0, None),
                                            ("stream", "/stream", 10, lambda line: None)):
            t0 = time.monotonic()
            try:
                res[name] = T.request("POST", base + path, time.monotonic() + budget, body={}, on_line=on_line)
            except T.TransportError as e:
                res[name] = e.kind
            res[name + " s"] = round(time.monotonic() - t0, 1)
    finally:
        T.SOCKET_TIMEOUT = saved
        srv.shutdown()
        srv.server_close()
    check("a plain response silent 1.5 s with SOCKET_TIMEOUT 0.5 s -> its body; past the deadline -> timeout; "
          "a stream silent 1.5 s -> io (the stream idle bound is unchanged)",
          res["plain"] == b'{"answer": "done"}' and res["plain past deadline"] == "timeout"
          and res["plain past deadline s"] <= 1.6 and res["stream"] == "io" and res["stream s"] <= 1.2, res)

    print(f"{sum(ok for _, ok in RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
