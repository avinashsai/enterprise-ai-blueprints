# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""One slot GROUP of a blueprint on the cluster (Helm releases installed with evaluation on).

  discover / verify   a slot is healthy only if: its Deployment has 1 replica, strategy Recreate, memory off (the
                      release ConfigMap), the expected harness ConfigMap (or none for the default); exactly one
                      Running + Ready pod without deletionTimestamp; the agent Service AND the eval-control Service
                      have exactly that pod uid as their only (ready) endpoint; the control listener reports idle,
                      this release, this pod uid and the frozen fixture; then a DISCARDED probe rollout through the
                      normal begin / end / release passes as valid evidence with the arm's expected attestation of
                      the CURRENT pod (banking attests only when the agent first runs, so the probe is what proves it).
  apply(arm)          the candidate as an immutable ConfigMap named by its hash (created once, content checked),
                      the Deployment patched (strategic merge: the harness volume + mount + HARNESS_PATH; the
                      default REMOVES all three), Recreate replaces the pod (a slot already on the arm: a normal
                      pod delete instead, so every apply starts on a new pod), then verify. A slot that fails is
                      excluded and recorded; the caller decides whether enough slots are healthy.
  recover(slot)       quarantine -> a NORMAL pod delete -> wait until the old pod is gone (no force) -> the
                      Deployment recreates it with the SAME pinned ConfigMap -> verify (as above, probe included).
The pod log is read through pods/log with timestamps: the attestation lines of the current pod only, and the per
rollout log window strictly after the begin mark (single node cluster: driver and kubelet share one clock).
Note: the driver patches Helm managed Deployments; a later `helm upgrade` of a slot reverts the harness (apply it again).
A transport WorkerNotStopped (a BaseException) is never caught here: it is fatal to the run.
Memory off / the local executor are checked twice: the release ConfigMap (an early, readable error) and, as the
authoritative check, the agent PROCESS's own settings in its attestation (bank_rollout / csa_rollout validate).
Image identity: every verified pod must run the baseline imageID of the whole run per container (`images`, shared by all
groups of a run; the first verified pod fixes it); a drift is SlotUnhealthy."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import bank_rollout, csa_rollout
from .control import Control, ControlError
from .kube import KubeError, parse_rfc3339, rfc3339

HARNESS_MOUNT = "/etc/harness"
HARNESS_FILE = HARNESS_MOUNT + "/harness.json"
ANNOTATION = "agent-optimizer/harness"

BLUEPRINTS = {
    "banking-assistant": {"chart": "banking-assistant", "agent_container": "banking-assistant", "api_port": 8090,
                          "short": "bank", "memory": {"ENABLE_MEMORY": "false"}, "rollout": bank_rollout},
    "customer-support-agent": {"chart": "customer-support-agent", "agent_container": "customer-support-agent",
                               "api_port": 8502, "short": "csa",
                               "memory": {"MEMORY_ENABLED": "false", "TOOL_EXECUTOR": "local"},
                               "rollout": csa_rollout},
}
CONTROL_PORT = 8100


def fullname(release, chart):
    """The charts' fullname rule (_helpers.tpl)."""
    name = release if chart in release else f"{release}-{chart}"
    return name[:63].rstrip("-")


def canonical(artifact):
    return json.dumps(artifact, sort_keys=True, separators=(",", ":"))


def configmap_name(blueprint, artifact_sha):
    return f"aoh-{BLUEPRINTS[blueprint]['short']}-{artifact_sha[:32]}"


def _ready(pod):
    st = pod.get("status") or {}
    return (st.get("phase") == "Running" and not pod["metadata"].get("deletionTimestamp")
            and any(c.get("type") == "Ready" and c.get("status") == "True" for c in st.get("conditions") or []))


class SlotUnhealthy(Exception):
    pass


class LiveSlot:
    """A verified slot: its release, current pod and the rollout Slot bound to it."""

    def __init__(self, release, pod, rollout_slot, images):
        self.release, self.pod_name, self.pod_uid = release, pod["metadata"]["name"], pod["metadata"]["uid"]
        self.slot, self.images = rollout_slot, images


class SlotGroup:
    def __init__(self, blueprint, kube, releases, journal, url_for=None, devui_token="", fixture=None,
                 probe_task=None, wait_s=600, poll_s=2.0, deadline_s=900, images=None):
        self.bp, self.cfg, self.kube, self.releases = blueprint, BLUEPRINTS[blueprint], kube, list(releases)
        self.journal = journal                      # (event dict) -> None; durable (the run's apply journal)
        self.url_for = url_for or (lambda svc, port: f"http://{svc}.{kube.ns}.svc.cluster.local:{port}")
        self.token, self.wait_s, self.poll_s, self.deadline_s = devui_token, wait_s, poll_s, deadline_s
        self.fixture = fixture                      # None: the rollout module's frozen fixture identity
        self.probe_task = probe_task or (bank_rollout.TASKS["BANK-001"] if blueprint == "banking-assistant"
                                         else csa_rollout.TASKS["TASK-021"])
        self.arm = None                             # (name, artifact or None, expected, configmap or None, sha)
        self.images = images if images is not None else {"lock": threading.Lock(), "baseline": None}

    # ------------------------------------------------------------------ names / urls
    def _names(self, release):
        fn = fullname(release, self.cfg["chart"])
        return {"deployment": fn, "service": fn, "control": f"{fn}-eval-control", "config": f"{fn}-config"}

    # ------------------------------------------------------------------ apply
    def ensure_configmap(self, artifact, sha):
        name = configmap_name(self.bp, sha)
        body = {"harness.json": canonical(artifact)}
        try:
            cm = self.kube.get_configmap(name)
            if cm.get("data") != body or cm.get("immutable") is not True:
                raise RuntimeError(f"ConfigMap {name} exists with other content or is not immutable")
        except KubeError as e:
            if not e.not_found:
                raise
            self.kube.create_configmap(name, body, {"app.kubernetes.io/part-of": "agent-optimizer",
                                                     "agent-optimizer/blueprint": self.bp})
        return name

    def _patch(self, cm_name, sha):
        ac = self.cfg["agent_container"]
        if cm_name is None:                          # the default: no mount, no HARNESS_PATH
            spec = {"volumes": [{"name": "harness", "$patch": "delete"}],
                    "containers": [{"name": ac, "env": [{"name": "HARNESS_PATH", "$patch": "delete"}],
                                    "volumeMounts": [{"mountPath": HARNESS_MOUNT, "$patch": "delete"}]}]}
        else:
            spec = {"volumes": [{"name": "harness", "configMap": {"name": cm_name}}],
                    "containers": [{"name": ac, "env": [{"name": "HARNESS_PATH", "value": HARNESS_FILE}],
                                    "volumeMounts": [{"name": "harness", "mountPath": HARNESS_MOUNT,
                                                      "readOnly": True}]}]}
        return {"spec": {"template": {"metadata": {"annotations": {ANNOTATION: sha}}, "spec": spec}}}

    def apply(self, arm_name, artifact, expected):
        """Apply an arm to every slot of the group (in parallel). -> (healthy LiveSlots, excluded [{release, reason}],
        seconds). The arm stays pinned for recovery."""
        t0 = time.monotonic()
        sha = expected["artifact_sha256"]
        cm = None if artifact is None else self.ensure_configmap(artifact, sha)
        self.arm = (arm_name, artifact, expected, cm, sha)
        with ThreadPoolExecutor(len(self.releases)) as ex:
            outs = list(ex.map(self._apply_one, self.releases))
        healthy = [o for o in outs if isinstance(o, LiveSlot)]
        excluded = [o for o in outs if isinstance(o, dict)]
        secs = round(time.monotonic() - t0, 1)
        self.journal({"event": "apply", "blueprint": self.bp, "arm": arm_name, "artifact_sha256": sha,
                      "configmap": cm, "healthy": [{"release": s.release, "pod_uid": s.pod_uid, "images": s.images,
                                                    "restarts": s.restarts}
                                                   for s in healthy], "excluded": excluded, "seconds": secs})
        return healthy, excluded, secs

    def _apply_one(self, release):
        try:
            _, _, _, cm, sha = self.arm
            n = self._names(release)
            dep = self.kube.get_deployment(n["deployment"])
            old = [p["metadata"]["uid"] for p in self._pods(release)]
            if self._template_harness(dep) != (cm, sha):
                self.kube.patch_deployment(n["deployment"], self._patch(cm, sha))
            else:                       # already this arm: restart anyway, so every apply starts on a new pod (a
                for p in self._pods(release):   # pod left by an earlier or stopped run may hold a reservation)
                    try:
                        self.kube.delete_pod(p["metadata"]["name"])     # normal delete, never force
                    except KubeError as e:
                        if not e.not_found:
                            raise
            self._wait_gone(release, old)
            return self.verify(release)
        except (SlotUnhealthy, KubeError, ControlError) as e:
            return {"release": release, "reason": f"{type(e).__name__}: {str(e)[:300]}"}

    def _template_harness(self, dep):
        tpl = dep["spec"]["template"]
        cm = next((v.get("configMap", {}).get("name") for v in tpl["spec"].get("volumes") or []
                   if v.get("name") == "harness"), None)
        return cm, (tpl["metadata"].get("annotations") or {}).get(ANNOTATION)   # a fresh install: patched once

    # ------------------------------------------------------------------ verify / recover
    def _pods(self, release):
        return self.kube.list_pods(f"app.kubernetes.io/name={self.cfg['chart']},app.kubernetes.io/instance={release}")

    def _wait_gone(self, release, old_uids):
        end = time.monotonic() + self.wait_s
        while time.monotonic() < end:
            if not any(p["metadata"]["uid"] in old_uids for p in self._pods(release)):
                return
            time.sleep(self.poll_s)
        raise SlotUnhealthy(f"old pod(s) {old_uids} still present after {self.wait_s} s")

    def verify(self, release):
        """-> LiveSlot (after a passing probe) or raises SlotUnhealthy."""
        n = self._names(release)
        dep = self.kube.get_deployment(n["deployment"])
        spec = dep["spec"]
        if spec.get("replicas") != 1 or (spec.get("strategy") or {}).get("type") != "Recreate":
            raise SlotUnhealthy(f"deployment needs replicas 1 + strategy Recreate: {spec.get('replicas')} / "
                                f"{(spec.get('strategy') or {}).get('type')}")
        _, _, expected, cm, sha = self.arm
        if self._template_harness(dep) != (cm, sha):
            raise SlotUnhealthy(f"deployment harness {self._template_harness(dep)} != {(cm, sha)}")
        conf = self.kube.get_configmap(n["config"]).get("data") or {}
        for k, v in self.cfg["memory"].items():
            if str(conf.get(k)) != v:
                raise SlotUnhealthy(f"release config {k}={conf.get(k)!r}, evaluation needs {v!r}")
        pod = self._wait_pod(release)
        uid = pod["metadata"]["uid"]
        self._wait_endpoints([n["service"], n["control"]], uid)
        ctl = Control(self.url_for(n["control"], CONTROL_PORT), timeout=30)
        st = self._first_state(ctl)
        ident = self.cfg["rollout"].identity({"rollout_id": None, "release": release, "pod_uid": uid})
        ident.pop("rollout_id")
        want = {"state": "idle", **ident, **(self.fixture or {})}
        bad = {k: st.get(k) for k, v in want.items() if st.get(k) != v}
        if bad:
            raise SlotUnhealthy(f"control state {bad} != {want}")
        cs = (pod.get("status") or {}).get("containerStatuses") or []
        images = {c["name"]: c.get("imageID") for c in cs}
        self._check_images(images)
        live = LiveSlot(release, pod, self._rollout_slot(release, pod), images)
        live.restarts = {c["name"]: c.get("restartCount", 0) for c in cs}
        rec = self._probe(live, expected)
        if rec["status"] != "ok":
            raise SlotUnhealthy(f"probe {rec['status']}: {rec['termination']}")
        return live

    def _check_images(self, images):
        if not images or not all(images.values()):
            raise SlotUnhealthy(f"pod without an image identity for every container: {images}")
        with self.images["lock"]:
            if self.images["baseline"] is None:
                self.images["baseline"] = dict(images)
            elif images != self.images["baseline"]:
                raise SlotUnhealthy(f"image drift: {images} != the run's baseline {self.images['baseline']}")

    def _wait_pod(self, release):
        end = time.monotonic() + self.wait_s
        pods = []
        while time.monotonic() < end:
            pods = self._pods(release)
            live = [p for p in pods if not p["metadata"].get("deletionTimestamp")]
            if len(pods) == 1 and len(live) == 1 and _ready(live[0]):
                return live[0]
            time.sleep(self.poll_s)
        raise SlotUnhealthy(f"no single ready pod after {self.wait_s} s: {[p['metadata']['name'] for p in pods]}")

    def _first_state(self, ctl):
        """The first read of a new pod's control listener. Ready endpoints do not guarantee that the first connection
        through the mesh succeeds (a connection can be closed without a response right after they turn ready), so a
        CONNECTION failure (refused / reset / closed without a response: a ConnectionError under the transport error)
        is retried until wait_s; GET /state is read only and comes before any begin. An HTTP error, a timeout or a bad
        answer is not retried."""
        end = time.monotonic() + self.wait_s
        while True:
            try:
                return ctl.state()
            except ControlError as e:
                root = getattr(e.__cause__, "__cause__", None)
                if not isinstance(root, ConnectionError) or time.monotonic() + self.poll_s >= end:
                    raise
            time.sleep(self.poll_s)

    def _wait_endpoints(self, services, uid):
        end = time.monotonic() + self.wait_s
        last = None
        while time.monotonic() < end:
            last = {}
            for svc in services:
                ep = self.kube.get_endpoints(svc)
                subsets = ep.get("subsets") or []        # one subset per port group: the same pod in each
                ready = sorted({(a.get("targetRef") or {}).get("uid") for s in subsets for a in s.get("addresses") or []})
                notready = sum(len(s.get("notReadyAddresses") or []) for s in subsets)
                last[svc] = (ready, notready)
            if all(r == [uid] and nr == 0 for r, nr in last.values()):
                return
            time.sleep(self.poll_s)
        raise SlotUnhealthy(f"endpoints {last} are not exactly pod {uid}")

    def _probe(self, live, expected):
        R = self.cfg["rollout"]
        events = []
        rec = R.rollout(live.slot, self.probe_task, -1, f"probe:{self.arm[0]}", expected, events.append,
                        deadline_s=self.deadline_s)
        self.journal({"event": "probe", "blueprint": self.bp, "release": live.release, "pod_uid": live.pod_uid,
                      "arm": self.arm[0], "status": rec["status"], "termination": rec["termination"],
                      "restarts": live.restarts,
                      "seconds": rec["timings"].get("total")})
        return rec

    def recover(self, live):
        """The one recovery procedure. -> a new LiveSlot, or raises SlotUnhealthy (the slot is lost)."""
        t0 = time.monotonic()
        ok, why = False, "fatal"
        try:
            try:
                self.kube.delete_pod(live.pod_name)          # normal delete, never force
            except KubeError as e:
                if not e.not_found:
                    raise
            self._wait_gone(live.release, [live.pod_uid])
            new = self.verify(live.release)
            ok, why = True, None
            return new
        except (SlotUnhealthy, KubeError, ControlError) as e:
            ok, why = False, f"{type(e).__name__}: {str(e)[:300]}"
            raise SlotUnhealthy(why) from e
        finally:
            self.journal({"event": "recover", "blueprint": self.bp, "release": live.release,
                          "old_pod_uid": live.pod_uid, "ok": ok, "reason": why,
                          "seconds": round(time.monotonic() - t0, 1)})

    # ------------------------------------------------------------------ pod log
    def _log_lines(self, pod_name, since=None):
        text = self.kube.pod_log(pod_name, self.cfg["agent_container"], since_time=since)
        for ln in text.splitlines():
            ts, _, msg = ln.partition(" ")
            try:
                yield parse_rfc3339(ts), msg
            except ValueError:
                continue

    def _rollout_slot(self, release, pod):
        n = self._names(release)
        name, uid = pod["metadata"]["name"], pod["metadata"]["uid"]
        ctl_url = self.url_for(n["control"], CONTROL_PORT)
        api_url = self.url_for(n["service"], self.cfg["api_port"])

        def attestation():
            out = []
            for _, msg in self._log_lines(name):
                i = msg.find("harness_attestation {")
                if i >= 0:
                    try:
                        a = json.loads(msg[i + len("harness_attestation "):])
                    except ValueError:
                        continue
                    if a.get("pod") == uid:
                        out.append(a)
            return out

        if self.bp == "customer-support-agent":
            return csa_rollout.Slot(release, api_url, ctl_url, release, uid, attestation)

        def log_mark():
            return time.time()

        def log_since(mark):
            since = rfc3339(int(mark))                     # sinceTime has second resolution: filter precisely below
            return "\n".join(msg for ts, msg in self._log_lines(name, since) if ts > mark)
        return bank_rollout.Slot(release, api_url, ctl_url, self.token, release, uid, attestation, log_mark, log_since)
