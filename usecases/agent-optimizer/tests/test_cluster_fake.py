# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline test of the driver's cluster layer (cluster.py + measure.py) against a FAKE Kubernetes API whose pods are
real local processes: the customer support API (uvicorn api.server:app) with the evaluation control listener and a
scripted fake model. The fake implements what the driver uses: Deployments (strategic merge patch of the harness
volume / env / mount, Recreate: a template change replaces the pod), ConfigMaps (immutable), pods (list / delete; a
deleted pod is recreated from the CURRENT template), Endpoints (the Ready pod only), pods/log with timestamps.
A slot already on the arm with a reserved pod is restarted by the apply.
Run from usecases/agent-optimizer with a Python that has the customer-support-agent requirements:
  python -B tests/test_cluster_fake.py"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CS = ROOT / "agent_optimizer" / "csa"
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
SRC = prepared.src("customer-support-agent")
import fake_model  # noqa: E402
from agent_optimizer import cluster, csa_rollout as R  # noqa: E402
from agent_optimizer.expected import expected_attestation  # noqa: E402
from agent_optimizer.kube import KubeError, rfc3339, parse_rfc3339  # noqa: E402
from agent_optimizer.measure import Measure  # noqa: E402
from agent_optimizer.transport import WorkerNotStopped  # noqa: E402

RESULTS = []
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CHART = "customer-support-agent"
MODEL_PORT = 19390
_PORTS = iter(range(19400, 19800, 2))


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:900]}"), flush=True)


def _merge_list(cur, patch, key):
    out = [copy.deepcopy(x) for x in cur]
    for p in patch:
        i = next((n for n, x in enumerate(out) if x.get(key) == p.get(key)), None)
        if p.get("$patch") == "delete":
            if i is not None:
                out.pop(i)
        elif i is None:
            out.append(copy.deepcopy(p))
        else:
            out[i] = {**out[i], **copy.deepcopy(p)}
    return out


class Pod:
    def __init__(self, kube, release, template, tmp):
        self.release, self.uid = release, str(uuid.uuid4())
        self.name = f"{cluster.fullname(release, CHART)}-{self.uid[:5]}"
        self.api_port = next(_PORTS)
        self.ctl_port = self.api_port + 1
        self.log = Path(tmp) / f"{self.name}.log"
        self.dead = False
        spec = template["spec"]
        c = next(x for x in spec["containers"] if x["name"] == CHART)
        env = {k: v for k, v in os.environ.items() if k != "HARNESS_PATH"}
        env.update(no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost",
                   LLM_BASE_URL=f"http://127.0.0.1:{MODEL_PORT}/v1", LLM_API_KEY="x", LLM_MODEL="fake-4b",
                   MEMORY_ENABLED="false", TOOL_EXECUTOR="local", POD_UID=self.uid, EVAL_RELEASE=release,
                   EVAL_CONTROL_ENABLED="true", EVAL_CONTROL_HOST="127.0.0.1", EVAL_CONTROL_PORT=str(self.ctl_port),
                   EVAL_FIXTURE_PATH=str(CS / "fixture.db.gz"))
        dbdir = Path(tmp) / f"db-{self.name}"
        dbdir.mkdir()
        env["DB_PATH"] = str(dbdir / "techgadgets.db")
        hp = next((e["value"] for e in c.get("env", []) if e["name"] == "HARNESS_PATH"), None)
        vol = next((v for v in spec["volumes"] if v["name"] == "harness"), None)
        mount = next((m for m in c.get("volumeMounts", []) if m["mountPath"] == cluster.HARNESS_MOUNT), None)
        if release in kube.ignore_harness:
            hp = None                                   # a pod that does not run what its template says
        if hp:
            assert vol and mount, "HARNESS_PATH without the harness volume / mount"
            d = Path(tmp) / f"harness-{self.name}"
            d.mkdir()
            for k, v in kube.configmaps[vol["configMap"]["name"]]["data"].items():
                (d / k).write_text(v)
            env["HARNESS_PATH"] = str(d / Path(hp).name)
        self.proc = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn", "api.server:app", "--host", "127.0.0.1",
                                      "--port", str(self.api_port)], cwd=SRC, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):                                    # the kubelet's log: one timestamp per line
        with open(self.log, "a") as f:
            for raw in self.proc.stdout:
                f.write(f"{rfc3339()} {raw.decode('utf-8', 'replace').rstrip()}\n")
                f.flush()

    def ready(self):
        if self.dead or self.proc.poll() is not None:
            return False
        try:
            OP.open(f"http://127.0.0.1:{self.api_port}/api/v1/health", timeout=2).read()
            return True
        except Exception:
            return False

    def kill(self):
        self.dead = True
        self.proc.kill()
        self.proc.wait(10)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)


class FakeKube:
    def __init__(self, releases, tmp):
        self.ns, self.tmp, self.lock = "eval", tmp, threading.RLock()
        self.configmaps, self.deployments, self.pods = {}, {}, {}
        self.broken, self.ignore_harness, self.calls, self.image_of = set(), set(), [], {}
        for r in releases:
            fn = cluster.fullname(r, CHART)
            self.configmaps[f"{fn}-config"] = {"data": {"MEMORY_ENABLED": "false", "TOOL_EXECUTOR": "local"}}
            self.deployments[fn] = {"metadata": {"name": fn}, "spec": {
                "replicas": 1, "strategy": {"type": "Recreate"},
                "template": {"metadata": {"labels": {"app.kubernetes.io/instance": r}},
                             "spec": {"volumes": [{"name": "fixture", "configMap": {"name": "csa-fixture"}}],
                                      "containers": [{"name": CHART, "env": [{"name": "TZ", "value": "UTC"}],
                                                      "volumeMounts": [{"name": "fixture", "mountPath": "/fixture"}]}]}}}}
            self._start(r)

    def _release(self, dep_name):
        return self.deployments[dep_name]["spec"]["template"]["metadata"]["labels"]["app.kubernetes.io/instance"]

    def _start(self, release):
        if release in self.broken:
            self.pods[release] = None                   # the controller cannot create the pod (Pending forever)
            return
        tpl = self.deployments[cluster.fullname(release, CHART)]["spec"]["template"]
        self.pods[release] = Pod(self, release, tpl, self.tmp)

    def _replace(self, release):
        old = self.pods.get(release)
        if old is not None:
            old.stop()
        self._start(release)

    # ---- the Kube interface
    def get_configmap(self, name):
        with self.lock:
            if name not in self.configmaps:
                raise KubeError(404, "not found")
            return copy.deepcopy(self.configmaps[name])

    def create_configmap(self, name, data, labels=None, immutable=True):
        with self.lock:
            self.calls.append(("create_configmap", name, immutable))
            if name in self.configmaps:
                raise KubeError(409, "exists")
            self.configmaps[name] = {"data": dict(data), "immutable": immutable, "labels": labels}

    def get_deployment(self, name):
        with self.lock:
            return copy.deepcopy(self.deployments[name])

    def patch_deployment(self, name, patch):
        with self.lock:
            self.calls.append(("patch", name))
            dep = self.deployments[name]
            before = json.dumps(dep["spec"]["template"], sort_keys=True)
            tp, pp = dep["spec"]["template"], patch["spec"]["template"]
            tp["metadata"].setdefault("annotations", {}).update(pp["metadata"].get("annotations", {}))
            tp["spec"]["volumes"] = _merge_list(tp["spec"]["volumes"], pp["spec"].get("volumes", []), "name")
            for pc in pp["spec"].get("containers", []):
                c = next(x for x in tp["spec"]["containers"] if x["name"] == pc["name"])
                c["env"] = _merge_list(c.get("env", []), pc.get("env", []), "name")
                c["volumeMounts"] = _merge_list(c.get("volumeMounts", []), pc.get("volumeMounts", []), "mountPath")
            if json.dumps(tp, sort_keys=True) != before:   # Recreate: the old pod goes, then the new one
                self._replace(self._release(name))
            return copy.deepcopy(dep)

    def _pod_obj(self, release, pod):
        ready = pod.ready()
        return {"metadata": {"name": pod.name, "uid": pod.uid},
                "status": {"phase": "Running" if not pod.dead else "Failed",
                           "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
                           "containerStatuses": [{"name": CHART, "restartCount": 0,
                                                  "imageID": self.image_of.get(release, "fake://csa@sha256:0")}]}}

    def list_pods(self, selector):
        sel = dict(kv.split("=", 1) for kv in selector.split(","))
        assert sel.get("app.kubernetes.io/name") == CHART, selector
        with self.lock:
            pod = self.pods.get(sel["app.kubernetes.io/instance"])
            return [] if pod is None else [self._pod_obj(sel["app.kubernetes.io/instance"], pod)]

    def delete_pod(self, name):
        with self.lock:
            self.calls.append(("delete_pod", name))
            rel = next((r for r, p in self.pods.items() if p is not None and p.name == name), None)
            if rel is None:
                raise KubeError(404, "not found")
            self._replace(rel)

    def get_endpoints(self, svc):
        rel = next(r for r in self.pods if svc in (cluster.fullname(r, CHART), cluster.fullname(r, CHART) + "-eval-control"))
        pod = self.pods[rel]
        if pod is None:
            return {"subsets": []}
        addr = {"targetRef": {"uid": pod.uid}}
        key = "addresses" if pod.ready() else "notReadyAddresses"
        n = 1 if svc.endswith("-eval-control") else 2         # the agent Service has two ports (streamlit + api)
        return {"subsets": [{key: [addr]} for _ in range(n)]}

    def pod_log(self, name, container, since_time=None):
        assert container == CHART
        pod = next(p for p in self.pods.values() if p is not None and p.name == name)
        text = pod.log.read_text() if pod.log.exists() else ""
        if since_time:
            cut = int(parse_rfc3339(since_time))
            text = "\n".join(ln for ln in text.splitlines() if parse_rfc3339(ln.split(" ", 1)[0]) >= cut)
        return text

    def url_for(self, svc, port):
        rel = next(r for r in self.pods if svc in (cluster.fullname(r, CHART), cluster.fullname(r, CHART) + "-eval-control"))
        pod = self.pods[rel]
        p = 1 if pod is None else (pod.ctl_port if svc.endswith("-eval-control") else pod.api_port)
        return f"http://127.0.0.1:{p}"

    def stop(self):
        for p in self.pods.values():
            if p is not None:
                p.stop()


def run_measure(kube, cfg, run_dir, expected, wrap=None):
    m = Measure(cfg, kube, run_dir, lambda art: expected[json.dumps(art, sort_keys=True)])
    if wrap:
        m._rollout = wrap(m._rollout, m)
    # url_for follows the CURRENT pod's ports (a real Service name is stable; the fake's ports are per pod)
    return m.run(url_for=lambda svc, port: kube.url_for(svc, port))


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def main():
    tmp = tempfile.mkdtemp(prefix="ao-fake-")
    pick0 = json.loads((CS / "artifacts" / "pick_0.json").read_text())
    expected = {json.dumps(None): expected_attestation(CHART, SRC, None),
                json.dumps(pick0, sort_keys=True): expected_attestation(CHART, SRC, pick0)}
    arms = [{"name": "default", "artifact": None}, {"name": "pick_0", "artifact": pick0}]
    base = {"blueprint": CHART, "run_kind": "calibration", "arms": arms, "tasks": ["TASK-021", "TASK-002"], "k": 2, "k_per_block": 1,
            "warmup_per_slot": 1, "deadline_s": 120, "wait_s": 60, "poll_s": 0.3}
    srv = fake_model.start(MODEL_PORT, text_tools=True)
    kubes = []
    try:
        # ---------------------------------------------------------------- a full run, 2 levels, ABBA
        k1 = FakeKube(["s1", "s2"], tmp)
        kubes.append(k1)
        run1 = Path(tmp) / "run1"
        from agent_optimizer import source_manifest
        man = source_manifest.manifest([("usecases/customer-support-agent/src", SRC)])
        (Path(tmp) / "SOURCE.json").write_text(json.dumps(man))
        s1 = run_measure(k1, {**base, "releases": ["s1", "s2"], "levels": [1, 2],
                              "source_manifest": str(Path(tmp) / "SOURCE.json")}, run1, expected)
        ident = {"schema": man["schema"], "tree_sha256": man["tree_sha256"], "n_files": man["n_files"]}
        check("the driver source identity (the image's SOURCE.json) is in config.json and summary.json, the full "
              "manifest copied to source.json",
              json.loads((run1 / "config.json").read_text())["source"] == ident and s1["source"] == ident
              and json.loads((run1 / "source.json").read_text()) == man, (s1.get("source"), ident))
        ev = lines(run1 / "events.jsonl")
        blocks = [e for e in ev if e["event"] == "block"]
        check("8 blocks in ABBA order per level, all complete; COMPLETE written",
              [(b["level"], b["arm"]) for b in blocks] == [(1, "default"), (1, "pick_0"), (1, "pick_0"), (1, "default"),
                                                            (2, "default"), (2, "pick_0"), (2, "pick_0"), (2, "default")]
              and all(b["status"] == "complete" for b in blocks) and (run1 / "COMPLETE").exists(),
              [(b["level"], b["arm"], b["status"], b.get("reason")) for b in blocks])
        recs = [e for e in lines(run1 / "records.jsonl") if e["stage"] == "final"]
        check("exactly one final record per scheduled attempt (2 levels x 2 arms x 2 tasks x K=2 = 16), all ok",
              len(recs) == 16 and all(r["record"]["status"] == "ok" for r in recs)
              and len({r["record"]["rollout_id"] for r in recs}) == 16,
              [(r["record"]["status"], r["record"]["termination"]) for r in recs])
        att_ok = all(r["record"]["harness_attestations"]
                     and r["record"]["harness_attestations"][-1]["artifact_sha256"] == r["record"]["candidate_sha"]
                     and r["record"]["harness_attestations"][-1]["pod"] == r["record"]["pod_uid"] for r in recs)
        check("every record attests its arm's artifact from its own pod", att_ok)
        lv = s1["levels"]
        check("summary: every arm at both levels reported, attempted = declared = 4, solved/h and latency present",
              all(not lv[lvl][a]["withheld"] and lv[lvl][a]["attempted"] == 4 and lv[lvl][a]["declared"] == 4
                  and lv[lvl][a]["latency_p50"] is not None and lv[lvl][a]["solved_per_hour"] is not None
                  for lvl in ("1", "2") for a in ("default", "pick_0")), json.dumps(lv)[:900])
        cms = [c for c in k1.calls if c[0] == "create_configmap"]
        check("the candidate ConfigMap is created once, immutable, named by the artifact hash",
              len(cms) == 1 and cms[0][2] is True
              and cms[0][1] == cluster.configmap_name(CHART, expected[json.dumps(pick0, sort_keys=True)]["artifact_sha256"]),
              cms)
        tpl = k1.deployments[cluster.fullname("s2", CHART)]["spec"]["template"]["spec"]
        c = tpl["containers"][0]
        check("the default restore removes the harness volume, HARNESS_PATH and the mount; others kept",
              [v["name"] for v in tpl["volumes"]] == ["fixture"] and [e["name"] for e in c["env"]] == ["TZ"]
              and [m["mountPath"] for m in c["volumeMounts"]] == ["/fixture"], tpl)
        probes = [e for e in ev if e["event"] == "probe"]
        check("one probe per slot per apply (12 slot applies), each ok",
              len(probes) == 12 and all(p["status"] == "ok" for p in probes), [(p["arm"], p["status"]) for p in probes])
        k1.stop()

        # ---------------------------------------------------------------- a pod dies mid block -> recovered
        k2 = FakeKube(["r1"], tmp)
        kubes.append(k2)
        run2 = Path(tmp) / "run2"
        n = {"timed": 0}

        def crash_once(fn, m):
            def wrapped(live, task, trial, arm, journal, seed):
                if trial >= 0:
                    n["timed"] += 1
                    if n["timed"] == 2:
                        k2.pods[live.release].kill()
                return fn(live, task, trial, arm, journal, seed)
            return wrapped
        s2 = run_measure(k2, {**base, "releases": ["r1"], "levels": [1], "arms": arms[:1], "k_per_block": 2},
                         run2, expected, crash_once)
        ev = lines(run2 / "events.jsonl")
        b = [e for e in ev if e["event"] == "block"]
        rv = [e for e in ev if e["event"] == "recover"]
        check("the killed pod's attempt is infra, the slot is recovered inside the block, the block completes",
              len(b) == 1 and b[0]["status"] == "complete" and b[0]["statuses"] == {"ok": 3, "infra": 1}
              and len(rv) == 1 and rv[0]["ok"] and any(c[0] == "delete_pod" for c in k2.calls),
              (b, rv))
        check("the summary counts infra in the declared denominator (4 attempted, statuses ok 3 / infra 1)",
              s2["levels"]["1"]["default"]["attempted"] == 4 and s2["levels"]["1"]["default"]["statuses"]
              == {"ok": 3, "infra": 1}, s2["levels"]["1"]["default"])
        k2.stop()

        # ---------------------------------------------------------------- recovery fails -> block incomplete
        k3 = FakeKube(["q1"], tmp)
        kubes.append(k3)
        run3 = Path(tmp) / "run3"

        def break_once(fn, m):
            def wrapped(live, task, trial, arm, journal, seed):
                if trial >= 0 and not k3.broken:
                    k3.broken.add(live.release)
                    k3.pods[live.release].kill()
                return fn(live, task, trial, arm, journal, seed)
            return wrapped
        s3 = run_measure(k3, {**base, "releases": ["q1"], "levels": [1], "wait_s": 4}, run3, expected, break_once)
        b = [e for e in lines(run3 / "events.jsonl") if e["event"] == "block"]
        check("a failed recovery: that block incomplete (slot lost), later blocks not_run, every arm withheld, "
              "COMPLETE still written (the run finished)",
              b[0]["status"] == "incomplete" and b[0]["lost"] and all(x["status"] == "not_run" for x in b[1:])
              and all(v["withheld"] for v in s3["levels"]["1"].values()) and (run3 / "COMPLETE").exists(),
              [(x["arm"], x["status"], x.get("reason")) for x in b])
        k3.stop()

        # ---------------------------------------------------------------- pod ignores its harness -> excluded
        k4 = FakeKube(["w1"], tmp)
        kubes.append(k4)
        k4.ignore_harness.add("w1")
        run4 = Path(tmp) / "run4"
        s4 = run_measure(k4, {**base, "releases": ["w1"], "levels": [1], "k": 1}, run4, expected)
        ev = lines(run4 / "events.jsonl")
        b = [e for e in ev if e["event"] == "block"]
        pr = [e for e in ev if e["event"] == "probe" and e["arm"] == "pick_0"]
        check("a pod that does not attest the candidate fails its probe (invalid_evidence) and is excluded: "
              "the pick_0 block does not run; the default block runs",
              [(x["arm"], x["status"]) for x in b] == [("default", "complete"), ("pick_0", "not_run")]
              and pr and pr[0]["status"] == "invalid_evidence" and s4["levels"]["1"]["pick_0"]["withheld"],
              ([(x["arm"], x["status"], x.get("excluded")) for x in b], pr))
        k4.stop()

        # ---------------------------------------------------------------- a request worker that did not stop
        k5 = FakeKube(["v1"], tmp)
        kubes.append(k5)
        run5 = Path(tmp) / "run5"
        real_chat = R.Slot.chat

        def stuck_chat(self, message, deadline):
            raise WorkerNotStopped("request worker POST /api/v1/chat did not stop after it was cancelled")
        n5 = {"timed": 0}

        def stick(fn, m):
            def wrapped(live, task, trial, arm, journal, seed):
                if trial >= 0:
                    n5["timed"] += 1
                    R.Slot.chat = stuck_chat
                return fn(live, task, trial, arm, journal, seed)
            return wrapped
        raised = None
        try:
            run_measure(k5, {**base, "releases": ["v1"], "levels": [1], "arms": arms[:1], "k": 1}, run5, expected,
                        stick)
        except WorkerNotStopped as e:
            raised = e
        finally:
            R.Slot.chat = real_chat
        fin = [e for e in lines(run5 / "records.jsonl") if e["stage"] == "final"]
        rv = [e for e in lines(run5 / "events.jsonl") if e["event"] == "recover"]
        check("WorkerNotStopped in a timed attempt (the real CSA adapter): the run raises, NO COMPLETE, no summary, "
              "no recovery, one final record (fatal) and no further attempt",
              raised is not None and not (run5 / "COMPLETE").exists() and not (run5 / "summary.json").exists()
              and not rv and len(fin) == 1 and fin[0]["record"]["fatal"] is True and n5["timed"] == 1,
              (raised, len(fin), rv, n5))
        k5.stop()

        # ---------------------------------------------------------------- image drift across levels
        k6 = FakeKube(["x1", "x2"], tmp)
        kubes.append(k6)
        k6.image_of["x2"] = "fake://csa@sha256:OTHER"
        run6 = Path(tmp) / "run6"
        s6 = run_measure(k6, {**base, "releases": ["x1", "x2"], "levels": [1, 2], "arms": arms[:1], "k": 1}, run6,
                         expected)
        b = [e for e in lines(run6 / "events.jsonl") if e["event"] == "block"]
        check("one image baseline for the whole run: level 1 (x1) runs; at level 2 the slot on another build is excluded "
              "(image drift) and the block does not run; the summary records the baseline",
              [(x["level"], x["status"]) for x in b] == [(1, "complete"), (2, "not_run")]
              and "image drift" in json.dumps(b[1]["excluded"]) and s6["images"] == {CHART: "fake://csa@sha256:0"},
              [(x["level"], x["status"], x.get("excluded")) for x in b])
        k6.stop()

        # ---------------------------------------------------------------- a slot left reserved, same arm again
        k7 = FakeKube(["r1"], tmp)
        kubes.append(k7)
        g7 = cluster.SlotGroup(CHART, k7, ["r1"], lambda e: None, url_for=lambda svc, port: k7.url_for(svc, port),
                               deadline_s=120, wait_s=60, poll_s=0.3)
        h1, ex1, _ = g7.apply("default", None, expected[json.dumps(None)])
        from agent_optimizer.control import Control
        Control(k7.url_for(cluster.fullname("r1", CHART) + "-eval-control", 0), timeout=10).begin("left-over")
        h2, ex2, _ = g7.apply("default", None, expected[json.dumps(None)])
        check("a slot already on the arm whose pod holds a reservation (a stopped run): the apply restarts the pod "
              "(normal delete), the new pod is idle and healthy",
              len(h1) == 1 and not ex1 and len(h2) == 1 and not ex2 and h2[0].pod_uid != h1[0].pod_uid
              and ("delete_pod", h1[0].pod_name) in k7.calls, (ex1, ex2))
        k7.stop()
    finally:
        for k in kubes:
            k.stop()
        srv.shutdown()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
