# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""ONE banking rollout on an evaluation slot.

  begin(rollout_id) on the slot's control listener (idle -> reserved, fixture reset; identity checked)
  -> a new DevUI conversation; turn 0 = the task prompt; the customer rule (banking/customer_rule.py) may add
     ONE confirmation turn in the same conversation
  -> every turn must end with a successful terminal DevUI event (devui.py); otherwise the rollout is "infra" and
     the slot stays reserved and is recovered (restarted, identity checked again)
  -> end(): the task's frozen end state READ specs (tool + args only; expected values never leave the driver)
  -> journal({"stage": "snapshot"}) BEFORE release(): the snapshot is on the driver's disk before the slot is idle
  -> validate (identity, attestation, snapshot completeness, trace) -> invalid_evidence, or the frozen checker
  -> journal({"stage": "final"}): exactly ONE terminal record per attempt, on EVERY path (summaries read only these).
Status: ok | infra | invalid_evidence (candidate_failure is decided when a candidate is applied). Every infra
record has needs_recovery = True: the slot is quarantined and recovered, never reused as is. Acknowledgements
are checked for shape and exact identity at each transition; a wrong begin stops BEFORE any agent request.
A journal write failure is NOT caught (agent_optimizer/record.py: a snapshot write failure leaves the slot verifying,
a final write failure happens after release; either aborts the caller's block).
The attempt deadline includes verification: end / release get only the time left.
Expected values, the checker and the task set: banking/ (tasks_v1.json, checker_bank.py, fixture.json)."""
import hashlib
import json
import sys
import uuid
from pathlib import Path

BK = Path(__file__).resolve().parent / "banking"
if str(BK) not in sys.path:
    sys.path.insert(0, str(BK))
from checker_bank import check_bank  # noqa: E402
from customer_rule import CONFIRM, MAX_TURNS, needs_confirm  # noqa: E402

from .control import Control, ControlError, check_ack  # noqa: E402
from .devui import DevUI, TurnError  # noqa: E402
from .record import Attempt  # noqa: E402

TASKSET = json.loads((BK / "tasks_v1.json").read_text())
TASKS = {t["id"]: t for t in TASKSET["tasks"] if t["status"] != "dropped"}
FIXTURE_HASH = TASKSET["fixture_hash"]
FIXTURE_VERSION = "bank-fixture-v1"
TOOL_NAMES = sorted(["get_user", "find_user", "get_accounts", "get_account_balance", "get_balances", "get_transactions",
                     "get_loans", "get_loan_summary", "transfer_funds", "pay_loan"])
EXHAUSTED_MSG = "Maximum iterations reached"          # agent_framework/_tools.py, the post loop no-tools fallback
ERROR_LIMIT_MSG = "Maximum consecutive function call errors reached"
_MISSING = object()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def assertion_set_hash(task):
    return sha256_json({"task": task["id"], "end_state": task.get("end_state", [])})


def read_specs(task):
    return [{"tool": s["tool"], "args": s["args"]} for s in task.get("end_state", [])]


def _dig(obj, path):
    for p in path:
        try:
            obj = obj[p]
        except (KeyError, IndexError, TypeError):
            return _MISSING
    return obj


def _parse(output):
    if output is None:
        return None
    try:
        return json.loads(output) if isinstance(output, str) else output
    except ValueError:
        return {"_raw": str(output)[:2000]}


def _call_ok(res):
    return isinstance(res, dict) and "error" not in res and "_raw" not in res


def checker_calls(turns):
    """The agent's calls in the checker's format."""
    out = []
    for t in turns:
        for c in t["calls"]:
            try:
                args = json.loads(c.get("arguments") or "{}")
            except ValueError:
                args = {"_raw": str(c.get("arguments"))[:500]}
            r = _parse(c.get("output"))
            out.append({"name": c.get("name"), "args": args, "ok": r is not None and _call_ok(r),
                        "known": c.get("name") in TOOL_NAMES, "result": r if r is not None else {"error": "no tool result"},
                        "result_missing": r is None})
    return out


class Slot:
    """One evaluation slot: its DevUI and control URLs, the DevUI token and the identity it must report."""

    def __init__(self, name, devui_url, control_url, token, release, pod_uid, attestation, log_mark, log_since):
        self.name, self.release, self.pod_uid = name, release, pod_uid
        self.ui, self.ctl = DevUI(devui_url, token), Control(control_url)
        self.attestation = attestation        # () -> every harness_attestation dict the CURRENT pod logged, in order
        self.log_mark = log_mark              # () -> an opaque position in the agent container's log (at begin)
        self.log_since = log_since            # (mark) -> the agent container's log text strictly after mark


def identity(rec):
    return {"rollout_id": rec["rollout_id"], "release": rec["release"], "pod_uid": rec["pod_uid"],
            "fixture_version": FIXTURE_VERSION, "fixture_hash": FIXTURE_HASH}


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate(rec, task, expected):
    """None if the record is valid evidence, else the reason (-> invalid_evidence; the checker is not called)."""
    snap = rec.get("snapshot") or {}
    want = identity(rec)
    for kind, ack in (("begin", rec.get("begin_ack")), ("end", snap), ("release", rec.get("release_ack"))):
        extra = {"task_id": task["id"], "assertion_set_hash": assertion_set_hash(task)} if kind == "end" else \
            {"snapshot_id": snap.get("snapshot_id")} if kind == "release" else {}
        bad = check_ack(kind, ack, {**want, **extra})
        if bad:
            return bad
    rel = rec["release_ack"]
    if snap["refused_calls"] or rel["refused_calls"]:
        return f"{max(snap['refused_calls'], rel['refused_calls'])} tool call(s) refused outside the reserved window"
    # MAF connects the MCP tools (and the hook attests) when the agent first runs, so the attestation is evidence of
    # each rollout: every line the current pod logged must be identical and equal the expected identity.
    atts = rec.get("harness_attestations") or []
    if not atts:
        return "no harness attestation from the current pod"
    if any(a != atts[0] for a in atts):
        return "the pod attested more than one harness identity"
    att = atts[0]
    if att.get("pod") != rec["pod_uid"]:
        return f"attestation from pod {att.get('pod')!r}, not the slot's pod {rec['pod_uid']!r}"
    for k in ("artifact_sha256", "instructions_sha256", "tools_sha256"):
        if att.get(k) != expected[k]:
            return f"attestation {k} {att.get(k)} != expected {expected[k]}"
    if att.get("memory") is not False:                # the agent process's own setting, not a chart value
        return f"the agent attests memory {att.get('memory')!r}; evaluation needs memory off"
    if sorted(att.get("tools") or []) != TOOL_NAMES:
        return f"attested tools {att.get('tools')} != the blueprint's"
    specs, reads = task.get("end_state", []), snap["results"]
    if len(reads) != len(specs) or len(rec.get("end_state", [])) != len(specs):
        return f"{len(reads)} snapshot reads / {len(rec.get('end_state', []))} values for {len(specs)} assertions"
    for r, spec in zip(reads, specs):
        if r.get("tool") != spec["tool"] or r.get("args") != spec["args"]:
            return f"snapshot read {r.get('tool')} does not match the assertion {spec['tool']}"
        if "error" in r or not isinstance(r.get("data"), dict) or "error" in r["data"]:
            return f"snapshot read {spec['tool']}{spec['args']} returned an error"
        if _dig(r["data"], spec["path"]) is _MISSING:
            return f"snapshot read {spec['tool']}: path {spec['path']} missing"
    # execution counts: the sidecar of THIS slot must have run every successful known call, and no
    # more than the known calls the trace proposes (MAF may reject arguments before the tool is entered)
    executed = snap["tool_calls"]
    if rel["tool_calls"] != executed:
        return f"executed tool calls changed between end ({executed}) and release ({rel['tool_calls']})"
    proposed = sum(1 for c in rec["calls"] if c["known"])
    succeeded = sum(1 for c in rec["calls"] if c["known"] and c["ok"])
    if not succeeded <= executed <= proposed:
        return f"the slot executed {executed} tool calls; the trace shows {succeeded} successful / {proposed} known"
    if any(c.get("result_missing") for c in rec["calls"]) and not rec.get("recursion_limit"):
        return "a function call without a captured result"
    return None


def answer_of(turns):
    """The answer: the last assistant message (no function call) of the whole conversation; a turn without a
    message item keeps the previous one. (DevUI drops empty message items, so an empty final message is not seen.)"""
    msgs = [t["message"] for t in turns if t.get("message") is not None]
    return msgs[-1] if msgs else ""


def rollout(slot, task, trial, arm, expected, journal, deadline_s=900):
    """-> the terminal record (also journal({"stage": "final", ...})). expected = expected attestation
    {artifact_sha256, instructions_sha256, tools_sha256}."""
    rec = {"task": task["id"], "family": task["family"], "difficulty": task["difficulty"], "trial": trial, "arm": arm,
           "candidate_sha": expected["artifact_sha256"], "slot": slot.name, "release": slot.release,
           "pod_uid": slot.pod_uid, "rollout_id": uuid.uuid4().hex, "turns": [], "calls": [], "answer": "",
           "confirm_turn": False, "recursion_limit": False, "error_limit": False, "end_state": [],
           "verification_reads": [], "snapshot": None}
    with Attempt(rec, journal, deadline_s) as at:
        try:
            rec["begin_ack"] = slot.ctl.begin(rec["rollout_id"], timeout=at.left())
        except ControlError as e:
            return at.infra(f"begin refused: {e}")
        bad = check_ack("begin", rec["begin_ack"], identity(rec))
        if bad:
            return at.infra(bad)                    # before ANY agent request
        at.mark("begin")
        try:
            mark = slot.log_mark()
            eid = slot.ui.entity_id(deadline=at.deadline)
            conv = slot.ui.new_conversation(eid, deadline=at.deadline)
            text = task["prompt"]
            for turn in range(MAX_TURNS):
                r = slot.ui.turn(eid, conv, text, deadline=at.deadline)
                rec["turns"].append({"user": text, **r})
                if needs_confirm(task, turn, checker_calls(rec["turns"]), r["ended_with_text"]):
                    rec["confirm_turn"], text = True, CONFIRM
                    continue
                break
        except TurnError as e:
            rec["calls"] = checker_calls(rec["turns"])
            return at.infra(f"turn {e.kind}: {e.detail[:300]}")
        except Exception as e:  # noqa: BLE001  # DevUI protocol / log reader failures: infra, never swallowed
            return at.infra(f"{type(e).__name__}: {str(e)[:300]}")
        at.mark("conversation")
        rec["calls"] = checker_calls(rec["turns"])
        rec["answer"] = answer_of(rec["turns"])
        try:
            snap = slot.ctl.end(rec["rollout_id"], task["id"], assertion_set_hash(task), read_specs(task),
                                timeout=at.left())
        except ControlError as e:
            return at.infra(f"end refused: {e}")
        bad = check_ack("end", snap, {**identity(rec), "task_id": task["id"],
                                      "assertion_set_hash": assertion_set_hash(task)})
        if bad:
            rec["snapshot"] = snap
            return at.infra(bad)
        rec["snapshot"], rec["verification_reads"] = snap, snap["results"]
        vals = [_dig(r.get("data"), s["path"]) for r, s in zip(snap["results"], task.get("end_state", []))]
        rec["end_state"] = [None if v is _MISSING else v for v in vals]
        try:
            log = slot.log_since(mark) or ""
            rec["harness_attestations"] = slot.attestation()
        except Exception as e:  # noqa: BLE001  # the pod log could not be read: no evidence, the slot is recovered
            return at.infra(f"evidence read failed: {type(e).__name__}: {str(e)[:200]}")
        rec["recursion_limit"], rec["error_limit"] = EXHAUSTED_MSG in log, ERROR_LIMIT_MSG in log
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
        rec["check"] = check_bank(task, rec)
        rec["passed"] = rec["check"]["passed"]
        return at.done("ok", "completed")
