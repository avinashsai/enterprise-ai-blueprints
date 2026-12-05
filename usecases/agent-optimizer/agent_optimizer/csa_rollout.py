# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""ONE customer support rollout on an evaluation slot.

  begin(rollout_id, seed) on the slot's control listener (idle -> reserved: the DB file = the fixture copy, the
     tools' id generator seeded); the acknowledgement's identity is checked BEFORE the agent request
  -> ONE request to the shipped API, POST /api/v1/chat {message = the task prompt, customer_id = CUST-0001} (single
     turn, memory off, the agent's own run_agent); any HTTP error / timeout -> "infra" (with the API's last run_agent
     exception from /state as agent_error) and the slot is recovered (restarted, identity checked again)
  -> end(): the task's frozen end state SELECTs (the queries only; expected values never leave the driver), run on a
     read only connection
  -> journal snapshot BEFORE release(), then validate -> invalid_evidence, or the frozen checker (checker_v2)
  -> journal final: one terminal record per attempt on every path (agent_optimizer/record.py).
The TOOL CLOCK IS FROZEN at the fixture's now (2026-11-15 12:00, fixture_now in every acknowledgement) and the tools'
ids are seeded per rollout, so a rollout does not depend on the date it runs. Status: ok | infra | invalid_evidence.
The attempt deadline includes verification: end / release get only the time left. Tasks, checker, fixture: csa/."""
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

CS = Path(__file__).resolve().parent / "csa"
if str(CS) not in sys.path:
    sys.path.insert(0, str(CS))
from checker_v2 import call_ok, check_v2  # noqa: E402

from .control import Control, ControlError, check_ack  # noqa: E402
from .transport import TransportError, request_json  # noqa: E402
from .record import Attempt  # noqa: E402

TASKSET = json.loads((CS / "tasks_v1.json").read_text())
TASKS = {t["id"]: t for t in TASKSET["tasks"] if t["status"] != "dropped"}
SPLITS = json.loads((CS / "splits.json").read_text())
FIXTURE_VERSION = "csa-fixture-v1"
FIXTURE_HASH = "89cfd9ed63ef8ad4833477e2eeb19d83"    # content hash of csa/fixture.db.gz (the control listener's rule)
FIXTURE_NOW = "2026-11-15T12:00:00"
CUSTOMER = "CUST-0001"

_PROBE = """import json
from tools.registry import import_all_tools
import_all_tools()
from agent import harness_loader
a = harness_loader.attest()
a.pop("pod")
print("ATT " + json.dumps(a, sort_keys=True))
"""


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def assertion_set_hash(task):
    return sha256_json({"task": task["id"], "end_state": task.get("end_state", [])})


def queries(task):
    return [q for q, _ in task.get("end_state", [])]


def expected_attestation(src, artifact_path=None, python=sys.executable):
    """The identity a slot running the blueprint source `src` with this artifact must attest: computed by the same
    blueprint code, offline (no pod). -> {artifact_sha256, instructions_sha256, tools_sha256, tools}."""
    env = {k: v for k, v in os.environ.items() if k != "HARNESS_PATH"}
    env.update(MEMORY_ENABLED="false", DB_PATH=os.devnull)
    if artifact_path:
        env["HARNESS_PATH"] = str(artifact_path)
    r = subprocess.run([python, "-B", "-c", _PROBE], cwd=src, env=env, capture_output=True, text=True, check=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("ATT ")][-1]
    return json.loads(line[4:])


class Slot:
    """One evaluation slot: the agent API and control URLs and the identity it must report."""

    def __init__(self, name, api_url, control_url, release, pod_uid, attestation):
        self.name, self.api, self.release, self.pod_uid = name, api_url.rstrip("/"), release, pod_uid
        self.ctl = Control(control_url)
        self.attestation = attestation        # () -> every harness_attestation dict the CURRENT pod logged, in order

    def chat(self, message, deadline):
        return request_json("POST", self.api + "/api/v1/chat", deadline, {"message": message, "customer_id": CUSTOMER})


def identity(rec):
    return {"rollout_id": rec["rollout_id"], "release": rec["release"], "pod_uid": rec["pod_uid"],
            "fixture_version": FIXTURE_VERSION, "fixture_hash": FIXTURE_HASH, "fixture_now": FIXTURE_NOW}


def validate(rec, task, expected):
    """None if the record is valid evidence, else the reason (-> invalid_evidence; the checker is not called)."""
    snap = rec.get("snapshot") or {}
    want = identity(rec)
    for kind, ack in (("begin", rec.get("begin_ack")), ("end", snap), ("release", rec.get("release_ack"))):
        extra = {"seed": rec["seed"]} if kind == "begin" else \
            {"task_id": task["id"], "assertion_set_hash": assertion_set_hash(task)} if kind == "end" else \
            {"snapshot_id": snap.get("snapshot_id")}
        bad = check_ack(kind, ack, {**want, **extra})
        if bad:
            return bad
    rel = rec["release_ack"]
    if snap["refused_calls"] or rel["refused_calls"]:
        return f"{max(snap['refused_calls'], rel['refused_calls'])} tool call(s) refused outside the reserved window"
    atts = rec.get("harness_attestations") or []
    if not atts:
        return "no harness attestation from the current pod"
    if any(a != atts[0] for a in atts):
        return "the pod attested more than one harness identity"
    att = atts[0]
    if att.get("pod") != rec["pod_uid"]:
        return f"attestation from pod {att.get('pod')!r}, not the slot's pod {rec['pod_uid']!r}"
    for k in ("artifact_sha256", "instructions_sha256", "tools_sha256", "tools"):
        if att.get(k) != expected[k]:
            return f"attestation {k} {str(att.get(k))[:80]} != expected {str(expected[k])[:80]}"
    if att.get("memory") is not False or att.get("executor") != "local":   # the API process's own settings
        return f"the agent attests memory {att.get('memory')!r} / executor {att.get('executor')!r}; evaluation " \
               "needs memory off and the local executor"
    qs, res = queries(task), snap["results"]
    if len(res) != len(qs) or len(rec.get("end_state", [])) != len(qs):
        return f"{len(res)} snapshot results / {len(rec.get('end_state', []))} values for {len(qs)} assertions"
    for r, q in zip(res, qs):
        if r.get("query") != q.strip().rstrip(";").strip():
            return "a snapshot query does not match the task's assertion"
        if "error" in r or r.get("found") is not True:
            return f"snapshot query returned {'an error' if 'error' in r else 'no row'}: {q[:80]}"
        if "value" not in r:                    # a present SQL NULL is a value (None); a missing field is no evidence
            return f"snapshot result without a value field: {q[:80]}"
    if snap["tool_calls"] != len(rec["calls"]) or rel["tool_calls"] != len(rec["calls"]):
        return f"the slot executed {snap['tool_calls']} / {rel['tool_calls']} tool calls, the API trace shows {len(rec['calls'])}"
    return None


def _trace(resp, known):
    if not isinstance(resp, dict) or not isinstance(resp.get("tool_calls", []), list):
        raise ValueError(f"API response is not a chat response: {str(resp)[:200]}")
    out = []
    for c in resp.get("tool_calls", []):
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            raise ValueError(f"API tool call entry malformed: {str(c)[:200]}")
        out.append({"name": c["name"], "args": c.get("arguments") or {}, "ok": call_ok(c.get("result")),
                    "known": c["name"] in known, "result": c.get("result")})
    return out


def rollout(slot, task, trial, arm, expected, journal, seed=0, deadline_s=900):
    """-> the terminal record (also journal({"stage": "final", ...})). expected = expected_attestation() of the
    arm's artifact."""
    rec = {"id": task["id"], "difficulty": task["difficulty"], "domain": task["domain"], "trial": trial, "arm": arm,
           "seed": seed, "candidate_sha": expected["artifact_sha256"], "slot": slot.name, "release": slot.release,
           "pod_uid": slot.pod_uid, "rollout_id": uuid.uuid4().hex, "answer": "", "calls": [], "end_state": [],
           "verification_reads": [], "snapshot": None, "metadata": {}}
    with Attempt(rec, journal, deadline_s) as at:
        try:
            rec["begin_ack"] = slot.ctl.begin(rec["rollout_id"], seed, timeout=at.left())
        except ControlError as e:
            return at.infra(f"begin refused: {e}")
        bad = check_ack("begin", rec["begin_ack"], {**identity(rec), "seed": seed})
        if bad:
            return at.infra(bad)                    # before ANY agent request
        at.mark("begin")
        try:
            resp = slot.chat(task["prompt"], at.deadline)
            rec["calls"] = _trace(resp, set(expected["tools"]))
        except TransportError as e:             # timeout, HTTP error (body read inside the deadline), reset, truncation
            if e.kind == "http":
                try:
                    st = slot.ctl.state(timeout=min(10, at.left()))
                    err = st.get("last_agent_error") or {}
                    rec["agent_error"] = err if err.get("rollout_id") == rec["rollout_id"] else None
                except ControlError:
                    pass
            return at.infra(f"api {e}")
        except ValueError as e:                 # a response that is not a chat response
            return at.infra(f"api {type(e).__name__}: {str(e)[:300]}")
        at.mark("conversation")
        rec["answer"], rec["metadata"] = resp.get("response", "") or "", resp.get("metadata", {})
        try:
            snap = slot.ctl.end(rec["rollout_id"], task["id"], assertion_set_hash(task), queries=queries(task),
                                timeout=at.left())
        except ControlError as e:
            return at.infra(f"end refused: {e}")
        bad = check_ack("end", snap, {**identity(rec), "task_id": task["id"],
                                      "assertion_set_hash": assertion_set_hash(task)})
        if bad:
            rec["snapshot"] = snap
            return at.infra(bad)
        rec["snapshot"], rec["verification_reads"] = snap, snap["results"]
        rec["end_state"] = [r.get("value") for r in snap["results"]]
        try:
            rec["harness_attestations"] = slot.attestation()
        except Exception as e:  # noqa: BLE001  # the pod log could not be read: no evidence, the slot is recovered
            return at.infra(f"evidence read failed: {type(e).__name__}: {str(e)[:200]}")
        at.mark("end")
        at.snapshot()                               # the snapshot is on disk before the slot is released
        try:
            rec["release_ack"] = at.release(slot.ctl, snap["snapshot_id"])
        except ControlError as e:
            rec["release_error"] = str(e)
            return at.infra(f"release failed: {e}")
        bad = check_ack("release", rec["release_ack"], {**identity(rec), "snapshot_id": snap["snapshot_id"]})
        if bad:
            return at.infra(bad)                    # the slot's state is uncertain: recover it
        reason = validate(rec, task, expected)
        if reason:
            return at.done("invalid_evidence", reason)
        rec.update(check_v2(task, {**rec, "n_calls": len(rec["calls"])}))
        return at.done("ok", "completed")
