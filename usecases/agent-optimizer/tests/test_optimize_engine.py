# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The optimize step through the real search engine (search.run), the real Optimize.evaluate / CandidateSlots /
Journal, with a fake slot group, a fake rollout adapter (scores by the candidate's text; journals snapshot + final
like the real adapters) and a fake reflector (localhost). No cluster, no model.
  - an improving proposal is accepted, gets complete val rows and wins selection: a nondefault pick.json that a
    measure config loads as its artifact; a default pick's marker loads as artifact null
  - WorkerNotStopped on the first rollout (1 slot, the default's val batch queued): no other rollout starts, the
    fatal lease is not returned, the type propagates, STATUS first cause, no COMPLETE
  - a failed apply: exactly ONE apply of that candidate although its minibatch was queued; STATUS, no COMPLETE
  - journal failures (snapshot write, final write, a train eval row after a complete default val): terminal,
    STATUS INVALID with the OSError as first cause, no COMPLETE
  - a bug in the feedback builder: terminal (never a score), STATUS, no COMPLETE
  - check_splits: frozen roles, membership, duplicates, empty; a valid subset passes
Run from usecases/agent-optimizer with a Python that has the tool's requirements (requirements.txt):
  python -B tests/test_optimize_engine.py"""
import json
import sys
import tempfile
import threading
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import fake_model  # noqa: E402
from agent_optimizer import cli, csa_rollout, optimize  # noqa: E402
from agent_optimizer.harness import sha256_json  # noqa: E402
from agent_optimizer.measure import Journal  # noqa: E402
from agent_optimizer.optimize import Optimize, SearchStop, check_splits  # noqa: E402
from agent_optimizer.transport import WorkerNotStopped  # noqa: E402

RESULTS = []
REFL_PORT = 19392
GOOD = "You are a careful support agent. Use the tools, then state the facts they return.\n\n## Rules\n- Never guess."
DEFAULTS = {"text": "You are a support agent.\n\n## Rules\n- Be brief.\n", "tools": ["get_order_details", "track_shipment"]}
TRAIN, VAL = ["TASK-021", "TASK-002", "TASK-011"], ["TASK-004", "TASK-008", "TASK-009", "TASK-005"]


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:900]}"), flush=True)


class Live:
    def __init__(self, i):
        self.release, self.slot, self.pod_uid = f"s{i}", None, f"pod-{i}"


class FakeGroup:
    def __init__(self, n, fail_apply=lambda sha: False):
        self.lives = [Live(i) for i in range(n)]
        self.releases = [f"s{i}" for i in range(n)]
        self.journal = None
        self.applies, self.fail_apply, self.lock = [], fail_apply, threading.Lock()
        self.images = {"baseline": {"agent": "fake"}}

    def apply(self, name, artifact, expected):
        with self.lock:
            self.applies.append(expected["artifact_sha256"])
        if self.fail_apply(expected["artifact_sha256"]):
            return [], [{"release": "s0", "reason": "probe invalid_evidence"}], 0.01
        return list(self.lives), [], 0.01

    def recover(self, live):
        return live


def expected_fn(art):
    return {"artifact_sha256": "default" if art is None else sha256_json(art), "art": art}


class Adapter:
    """Stands in for csa_rollout.rollout."""

    def __init__(self, hook=None):
        self.started, self.hook, self.lock = [], hook, threading.Lock()

    def __call__(self, slot, task, trial, arm, expected, journal, seed=0, deadline_s=900):
        with self.lock:
            self.started.append(task["id"])
            n = len(self.started)
        if self.hook:
            self.hook(n, task["id"])
        art = expected["art"] or {}
        ok = "careful" in (art.get("fields") or {}).get("policy", "")
        rec = {"rollout_id": uuid.uuid4().hex, "id": task["id"], "status": "ok", "needs_recovery": False,
               "passed": ok, "n_calls": 1, "calls": [], "timings": {"total": 0.01}, "answer": "ok",
               "category": None if ok else "end_state", "facts_missing": [], "false_claims": [],
               "end_state_failed": not ok, "candidate_sha": expected["artifact_sha256"]}
        journal({"stage": "snapshot", "record": rec})
        journal({"stage": "final", "record": rec})
        return rec


def run_case(tmp, name, n_slots=2, adapter=None, group=None, max_evals=40, journal_cls=None, feedback=None):
    cfg = {"blueprint": "customer-support-agent", "seed": 0,
           "max_evals": max_evals, "train_tasks": TRAIN, "val_tasks": VAL,
           "reflector": {"model": "hosted_vllm/reflection-lm", "base_url": f"http://127.0.0.1:{REFL_PORT}/v1",
                         "api_key": None, "max_tokens": 2000, "minibatch": 3}}
    adapter = adapter or Adapter()
    group = group or FakeGroup(n_slots)
    saved = (csa_rollout.rollout, optimize.Journal, optimize.feedback)
    csa_rollout.rollout = adapter
    if journal_cls:
        optimize.Journal = journal_cls
    if feedback:
        optimize.feedback = feedback
    o = Optimize(cfg, Path(tmp) / name, expected_fn, DEFAULTS)
    err, res = None, None
    try:
        res = o.run(group)
    except BaseException as e:  # noqa: BLE001  # the outcome under test
        err = e
    finally:
        csa_rollout.rollout, optimize.Journal, optimize.feedback = saved
    d = Path(tmp) / name
    st = json.loads((d / "STATUS.json").read_text()) if (d / "STATUS.json").exists() else {}
    return o, res, err, st, d, adapter, group


def failing_journal(pred):
    class J(Journal):
        def __call__(self, ev):
            if pred(Path(self.f.name).name, ev):
                raise OSError(28, "No space left on device (injected)")
            return super().__call__(ev)
    return J


def main():
    tmp = tempfile.mkdtemp(prefix="ao-eng-")
    refl = fake_model.start(REFL_PORT, refl_text=f"```\n{GOOD}\n```")
    try:
        # the accepted path and the handoff
        o, res, err, st, d, ad, g = run_case(tmp, "e1")
        pick = json.loads((d / "pick.json").read_text()) if (d / "pick.json").exists() else {}
        rows = [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()] if d.exists() else []
        psha = res and res["pick"]["candidate_sha"]
        vrows = [r for r in rows if r.get("candidate_sha") == psha and r["split"] == "val"]
        check("an improving proposal is accepted by the engine, gets complete val rows (all pass) and wins: "
              "COMPLETE, a nondefault pick whose artifact carries the reflected policy",
              err is None and (d / "COMPLETE").exists() and not res["pick"]["is_default"]
              and "careful" in pick.get("fields", {}).get("policy", "") and sorted(r["task"] for r in vrows) == sorted(VAL)
              and all(r["passed"] for r in vrows), (err, res and res["pick"], len(vrows)))
        (Path(tmp) / "default_pick.json").write_text(json.dumps({"default": True}))
        mc = Path(tmp) / "measure.json"
        mc.write_text(json.dumps({"blueprint": "customer-support-agent", "arms": [
            {"name": "default", "artifact": None}, {"name": "picked", "artifact": str(d / "pick.json")},
            {"name": "default_pick", "artifact": "default_pick.json"}]}))
        arms = {a["name"]: a["artifact"] for a in cli.load_config(mc)["arms"]}
        check("handoff: a measure config loads the nondefault pick.json as that artifact (same hash) and a default "
              "pick's marker {default: true} as artifact null",
              arms["picked"] == pick and sha256_json(arms["picked"]) == psha and arms["default_pick"] is None, arms)

        # WorkerNotStopped on the first rollout, one slot, the default's val batch queued
        def wns(n, tid):
            if n == 1:
                raise WorkerNotStopped("request worker POST /api/v1/chat did not stop after it was cancelled")
        o, res, err, st, d, ad, g = run_case(tmp, "e2", n_slots=1, adapter=Adapter(wns))
        check("WorkerNotStopped: no other rollout starts (started = 1), the fatal lease is not returned (free 0), "
              "the type propagates, STATUS first cause names it, no COMPLETE",
              isinstance(err, WorkerNotStopped) and len(ad.started) == 1 and o.slots.free == []
              and "WorkerNotStopped" in st.get("first_cause", "") and not (d / "COMPLETE").exists(),
              (type(err).__name__, ad.started, o.slots.free, st))

        # a failed apply of the first proposal: exactly one apply although its minibatch was queued
        grp = FakeGroup(2, fail_apply=lambda sha: sha != "default")
        o, res, err, st, d, ad, g = run_case(tmp, "e3", group=grp)
        props = [s for s in grp.applies if s != "default"]
        check("failed apply: the proposal is applied exactly ONCE (its queued minibatch fails fast), STATUS first "
              "cause = the apply, no COMPLETE",
              isinstance(err, SearchStop) and len(props) == 1 and "apply" in st.get("first_cause", "")
              and not (d / "COMPLETE").exists(), (type(err).__name__, grp.applies, st))

        # journal failures
        cases = {
            "snapshot": lambda f, ev: f == "records.jsonl" and ev.get("stage") == "snapshot",
            "final": lambda f, ev: f == "records.jsonl" and ev.get("stage") == "final",
            "train eval row": lambda f, ev: f == "evals.jsonl" and ev.get("split") == "train" and "candidate_sha" in ev,
        }
        for name, pred in cases.items():
            o, res, err, st, d, ad, g = run_case(tmp, f"e4-{name.replace(' ', '-')}", journal_cls=failing_journal(pred))
            check(f"a failed {name} write: terminal (SearchStop), STATUS INVALID with the OSError as first cause, "
                  "no COMPLETE", isinstance(err, SearchStop) and st.get("status") == "INVALID"
                  and "OSError" in st.get("first_cause", "") and not (d / "COMPLETE").exists(),
                  (type(err).__name__, st))

        # a bug in the feedback builder
        def bad_feedback(bp, task, rec):
            raise KeyError("category")
        o, res, err, st, d, ad, g = run_case(tmp, "e5", feedback=bad_feedback)
        check("a feedback builder bug: terminal, never a score; STATUS first cause = evaluator error KeyError, "
              "no COMPLETE", isinstance(err, SearchStop) and "evaluator error" in st.get("first_cause", "")
              and "KeyError" in st.get("first_cause", "") and not (d / "COMPLETE").exists(), st)
    finally:
        refl.shutdown()

    # split overrides
    base = {"blueprint": "customer-support-agent"}
    bad = {"reversed roles": {"train_tasks": ["TASK-004"], "val_tasks": ["TASK-002"]},
           "mixed": {"train_tasks": ["TASK-002", "TASK-004"]}, "duplicate": {"val_tasks": ["TASK-004", "TASK-004"]},
           "empty": {"train_tasks": []}, "a test task": {"val_tasks": ["TASK-015"]}}
    refused = {}
    for n, c in bad.items():
        try:
            check_splits({**base, **c})
            refused[n] = False
        except ValueError:
            refused[n] = True
    ok = check_splits({**base, "train_tasks": TRAIN, "val_tasks": VAL})
    full = check_splits(base)
    check("split overrides: reversed roles, mixed membership, duplicates, empty and a test task are refused; a "
          "valid subset and the frozen split pass", all(refused.values()) and ok == (TRAIN, VAL)
          and len(full[0]) == 20 and len(full[1]) == 14, (refused, ok))

    bad_ = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad_)}/{len(RESULTS)} passed")
    return 1 if bad_ else 0


if __name__ == "__main__":
    sys.exit(main())
