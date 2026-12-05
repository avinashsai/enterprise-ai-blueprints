# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline tests of harness.py, optimize.py, search.py and report.py; no cluster, no real model.
  candidates   flat form / artifact / malformed; the optimizer's hash = the hash the blueprint's own loader attests
               (both blueprints); default = HARNESS_PATH unset
  selection    the per seed rule on synthetic val rows, and the rule across seeds (select)
  optimize     a bounded search on local slots (the real customer support API, a fake actor and a fake reflector):
               COMPLETE, each proposal applied and attested, rows / pick / result; a slot that does not run the
               proposed harness stops the search (INVALID, no COMPLETE)
  report       the summary from a measure, the provenance hash check, too few seeds, withheld arms, the provenance
               structure
Run from usecases/agent-optimizer with a Python that has the customer-support-agent requirements and the tool's
requirements:  python -B tests/test_optimize.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
import fake_model  # noqa: E402
from agent_optimizer import cli, report  # noqa: E402
from agent_optimizer.expected import default_fields, expected_attestation  # noqa: E402
from agent_optimizer.harness import CandidateError, Harness, NO_OVERRIDES  # noqa: E402
from agent_optimizer.local import LocalSlotGroup, free_port  # noqa: E402
from agent_optimizer.optimize import Optimize, SearchStop, select, select_across_seeds  # noqa: E402

RESULTS = []
SRC = {bp: prepared.src(bp) for bp in ("banking-assistant", "customer-support-agent")}
MODEL_PORT, REFL_PORT = free_port(), free_port()
NEW_POLICY = "You are a careful support agent for TechGadgets.com. Use the tools, then state the facts they return.\n\n## Rules\n- Never guess ids."


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:900]}"), flush=True)


def harness_tests():
    for bp, field in (("banking-assistant", "instructions"), ("customer-support-agent", "policy")):
        d = default_fields(bp, SRC[bp])
        H = Harness(bp, d["text"], d["tools"])
        seed = H.normalize(H.seed_candidate())
        tool = sorted(d["tools"])[0]
        flat = {field: d["text"] + "\nAlways double check ids.", "tool_docs": f"```\n{tool}: Look it up first.\nnot_a_tool: x\n```"}
        n = H.normalize(flat)
        art = H.artifact(n)
        att = expected_attestation(bp, SRC[bp], art)
        check(f"{bp}: the seed candidate is the default (hash 'default', no artifact); a flat candidate -> an "
              f"artifact whose hash = the loader's attested hash; unknown tool counted",
              H.is_default(seed) and H.sha(seed) == "default" and H.artifact(seed) is None
              and H.sha(n) == att["artifact_sha256"] and n["ignored_tool_docs"] == 1
              and art["fields"]["tool_docs"] == {tool: "Look it up first."}, (H.sha(n), att))
        only_docs = H.artifact(H.normalize({field: d["text"], "tool_docs": f"{tool}: Short."}))
        check(f"{bp}: an unchanged text is left out of the artifact (only the differing field)",
              set(only_docs["fields"]) == {"tool_docs"}, only_docs)
        bad = []
        for c in ({"tool_docs": "x"}, {field: "  "}, {field: "ok", "system": "x"}, {field: "ok", "tool_docs": None},
                  {"schema": "agent-optimizer-harness/1", "blueprint": "other", "fields": {field: "x"}}, [1]):
            try:
                H.normalize(c)
                bad.append(c)
            except CandidateError:
                pass
        check(f"{bp}: malformed candidates raise CandidateError (missing text, blank, extra key, null docs, other "
              f"blueprint, not an object)", not bad, bad)


def selection_tests():
    H = Harness("customer-support-agent", "DEFAULT POLICY", ["a", "b"])
    val = ["V1", "V2"]
    cands = [{"index": 0, "candidate": {"policy": "DEFAULT POLICY", "tool_docs": NO_OVERRIDES}},
             {"index": 1, "candidate": {"policy": "P1"}}, {"index": 2, "candidate": {"policy": "P2"}},
             {"index": 3, "candidate": {"policy": "P3 longer text"}}, {"index": 4, "candidate": {"policy": "P4"}}]
    sha = {i: H.sha(H.normalize(c["candidate"])) for i, c in enumerate(cands)}

    def rows(i, passed, calls=2, tasks=val):
        return [{"candidate_sha": sha[i], "task": t, "passed": p, "n_calls": calls} for t, p in zip(tasks, passed)]
    r = rows(0, [True, False]) + rows(1, [True, True], 3) + rows(2, [True, True], 2) + rows(3, [True, True], 2) \
        + rows(4, [True], 1, ["V1"])
    pick, arts = select(H, cands, r, val)
    ex = [a for a in arts if "excluded" in a]
    check("best val wins; tie -> fewer agent calls (P2 over P1), then shorter harness (P2 over P3); an artifact with "
          "incomplete val rows is excluded (P4)", pick["index"] == 2 and [a["index"] for a in ex] == [4],
          (pick["index"], ex))
    pick, _ = select(H, cands[:2], rows(0, [True, True]) + rows(1, [True, True]), val)
    check("equal to the default is not better -> the default", pick["is_default"], pick)
    try:
        select(H, cands[:2], rows(1, [True, True]), val)
        s3 = None
    except SearchStop as e:
        s3 = str(e)
    check("the default without complete val rows -> SearchStop (no baseline)", s3 and "default" in s3, s3)
    dup = cands[:2] + [{"index": 5, "candidate": {"policy": "P1", "tool_docs": ""}}]
    pick, arts = select(H, dup, rows(0, [False, False]) + rows(1, [True, False]) + rows(1, [True, True]), val)
    check("the same artifact proposed twice is ONE artifact (first index), its val rows pooled (3 / 4)",
          len([a for a in arts if not a.get("is_default")]) == 1 and pick["index"] == 1
          and pick["val_score"] == 0.75 and pick["val_evaluations"] == 2, (pick, arts))
    bad = cands[:1] + [{"index": 1, "candidate": {"policy": ""}}]
    pick, arts = select(H, bad, rows(0, [True, False]), val)
    check("a malformed engine candidate is recorded as a candidate error, never picked",
          pick["is_default"] and "candidate_error" in arts[1], arts)


class IgnoresHarness(LocalSlotGroup):
    """Local slots that never pass the harness file to the agent: every probe attests the default."""

    def _harness_file(self):
        return None


def optimize_tests(tmp):
    actor = fake_model.start(MODEL_PORT, text_tools=True)
    refl = fake_model.start(REFL_PORT, refl_text=f"```\n{NEW_POLICY}\n```")
    bp = "customer-support-agent"
    d = default_fields(bp, SRC[bp])
    exp = lambda art: expected_attestation(bp, SRC[bp], art)  # noqa: E731
    model = {"base_url": f"http://127.0.0.1:{MODEL_PORT}/v1", "model": "fake-4b", "api_key": None}
    base = {"blueprint": bp, "seed": 0, "max_evals": 16, "deadline_s": 120,
            "train_tasks": ["TASK-021", "TASK-002", "TASK-011"], "val_tasks": ["TASK-004", "TASK-008"],
            "model": model,
            "reflector": {"model": "hosted_vllm/reflection-lm", "base_url": f"http://127.0.0.1:{REFL_PORT}/v1",
                          "api_key": None, "max_tokens": 2000, "temperature": 0.7, "top_p": 0.8, "minibatch": 3}}
    groups = []
    try:
        run = Path(tmp) / "opt1"
        g = LocalSlotGroup(bp, SRC[bp], 2, lambda e: None, model, Path(tmp) / "slots1", deadline_s=120, wait_s=60)
        groups.append(g)
        res = Optimize(base, run, exp, d).run(g)
        rows = [json.loads(x) for x in (run / "evals.jsonl").read_text().splitlines()]
        shas = {r["candidate_sha"] for r in rows if "candidate_sha" in r}
        ev = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
        applied = {e["artifact_sha256"] for e in ev if e["event"] == "apply" and not e["excluded"]}
        files = {f.stem: json.loads(f.read_text()) for f in (Path(tmp) / "slots1" / "harness").glob("*.json")}
        check("a bounded search on local slots: COMPLETE, the default and >= 1 reflected proposal evaluated, each "
              "applied to every slot with its own harness file; val rows for the default; the config on disk has "
              "no key", (run / "COMPLETE").exists() and "default" in shas and len(shas) >= 2
              and shas <= applied and set(files) == shas - {"default"}
              and {r["task"] for r in rows if r.get("candidate_sha") == "default" and r["split"] == "val"}
              == set(base["val_tasks"]) and "api_key" not in json.loads((run / "config.json").read_text())["model"],
              (res, shas, applied))
        fin = [json.loads(x)["record"] for x in (run / "records.jsonl").read_text().splitlines()
               if json.loads(x)["stage"] == "final"]
        check("every scored rollout is a valid record whose slot attested the evaluated candidate's hash",
              fin and all(r["status"] == "ok" and r["harness_attestations"][-1]["artifact_sha256"] == r["candidate_sha"]
                          for r in fin) and len(fin) == len([r for r in rows if "candidate_sha" in r]),
              [(r["status"], r["termination"]) for r in fin][:5])
        arts = json.loads((run / "candidates.json").read_text())["artifacts"]
        check("the evaluated proposal's harness file carries the reflected policy; no proposal beat the default on its "
              "minibatch (the fake actor fails every task), so the pick is the default (pick.json {default: true}); "
              "result.json records the slots' source identity",
              any(a["fields"].get("policy", "").startswith("You are a careful") for a in files.values())
              and [a.get("candidate_sha") for a in arts] == ["default"] and res["pick"]["is_default"]
              and json.loads((run / "pick.json").read_text()) == {"default": True}
              and res["slots"]["source"].startswith("local:"), (res["pick"], files))
        g.close()

        cfg_file = Path(tmp) / "cli-optimize.json"
        cfg_file.write_text(json.dumps({**{k: v for k, v in base.items() if k not in ("model", "reflector")},
                                        "slots": 2, "results": "cli-runs",
                                        "model": {**{k: v for k, v in model.items() if k != "api_key"},
                                                  "api_key_env": None},
                                        "reflector": {**{k: v for k, v in base["reflector"].items() if k != "api_key"},
                                                      "api_key_env": None}}))
        rc = cli.main(["optimize", str(cfg_file), "--run-id", "c1", "--seed", "1"])
        crun = Path(tmp) / "cli-runs" / "c1"
        cres = json.loads((crun / "result.json").read_text()) if (crun / "result.json").exists() else {}
        left = [p for p in Path(tmp, "cli-runs", "c1", "slots").rglob("*.log")]
        check("the documented entry point (cli optimize): exit 0, COMPLETE, seed 1, the slot work directory inside the "
              "run directory, an experiment identity in result.json",
              rc == 0 and (crun / "COMPLETE").exists() and cres.get("seed") == 1 and left
              and cres.get("experiment", {}).get("actor") == "fake-4b"
              and cres["experiment"]["source"].startswith("local:"), (rc, cres))
        chosen, _ = select_across_seeds([run, crun])
        check("select across a seed run and a cli run of the same experiment works (the default, as no seed beat it)",
              chosen["is_default"], chosen)

        g2 = IgnoresHarness(bp, SRC[bp], 1, lambda e: None, model, Path(tmp) / "slots2", deadline_s=120, wait_s=60)
        groups.append(g2)
        run2 = Path(tmp) / "opt2"
        raised = None
        try:
            Optimize(base, run2, exp, d).run(g2)
        except SearchStop as e:
            raised = e
        st = json.loads((run2 / "STATUS.json").read_text()) if (run2 / "STATUS.json").exists() else {}
        ev2 = [json.loads(x) for x in (run2 / "events.jsonl").read_text().splitlines()]
        prop_applies = [e for e in ev2 if e["event"] == "apply" and e["artifact_sha256"] != "default"]
        check("a slot that does not run the proposed harness: the apply fails -> the search stops, STATUS.json "
              "INVALID with the first cause, no COMPLETE; exactly ONE apply of the failing candidate",
              raised is not None and st.get("status") == "INVALID" and len(prop_applies) == 1
              and "apply" in st.get("first_cause", "") and not (run2 / "COMPLETE").exists(), (raised, st))
    finally:
        for gg in groups:
            gg.close()
        actor.shutdown()
        refl.shutdown()


def seed_run(tmp, name, seed, pick, val=("V1", "V2"), complete=True, bp="banking-assistant", actor="m"):
    d = Path(tmp) / name
    d.mkdir()
    art = None if pick is None else {"schema": "agent-optimizer-harness/1", "blueprint": bp,
                                     "fields": {"instructions": f"seed {seed}"}}
    sha = "default" if pick is None else f"{seed}" * 64
    entry = {"index": 0 if pick is None else 3, "candidate_sha": sha, "is_default": pick is None,
             "val_score": 0.5 if pick is None else pick[0], "calls_mean": 2.0 if pick is None else pick[1],
             "length": 100 if pick is None else pick[2]}
    exp = {"blueprint": bp, "source": "local:x", "data": "y", "actor": actor, "max_evals": 10,
           "val_tasks": sorted(val)}
    (d / "result.json").write_text(json.dumps({"blueprint": bp, "seed": seed, "default_val": 0.5, "pick": entry,
                                               "val_tasks": list(val), "experiment": exp}))
    arts = [{"candidate_sha": "default", "artifact": None}] + ([] if pick is None else
                                                              [{"candidate_sha": sha, "artifact": art}])
    (d / "candidates.json").write_text(json.dumps({"engine": [], "artifacts": arts}))
    if complete:
        (d / "COMPLETE").write_text("{}")
    return d


def select_tests(tmp):
    t = Path(tmp) / "select"
    t.mkdir()
    a = seed_run(t, "a", 0, (0.7, 2.0, 300))
    b = seed_run(t, "b", 1, (0.8, 2.5, 500))
    c = seed_run(t, "c", 2, (0.8, 2.5, 400))
    dflt = seed_run(t, "d", 3, None)
    chosen, entries = select_across_seeds([a, b, c, dflt])
    check("across seeds: the highest val among the nondefault picks; tie -> fewer calls, then the shorter harness",
          chosen["seed"] == 2 and len(entries) == 4 and chosen["artifact"]["fields"]["instructions"] == "seed 2",
          chosen)
    e = seed_run(t, "e", 4, (0.8, 2.0, 900))
    chosen, _ = select_across_seeds([b, e])
    check("across seeds: equal val -> fewer agent calls wins over a shorter harness", chosen["seed"] == 4, chosen)
    chosen, _ = select_across_seeds([dflt])
    check("across seeds: no seed beat its default -> the default (no artifact)",
          chosen["is_default"] and chosen["artifact"] is None, chosen)
    refused = {}
    for name, dirs in (("unfinished run", [a, seed_run(t, "f", 5, (0.9, 1, 1), complete=False)]),
                       ("other val tasks", [a, seed_run(t, "g", 6, (0.9, 1, 1), val=("V1", "V3"))]),
                       ("other blueprint", [a, seed_run(t, "h", 7, (0.9, 1, 1), bp="customer-support-agent")]),
                       ("other actor model", [a, seed_run(t, "i", 8, (0.9, 1, 1), actor="other")]),
                       ("the same seed twice", [a, seed_run(t, "j", 0, (0.9, 1, 1))]),
                       ("the same run twice", [a, Path(str(a) + "/.")])):
        try:
            select_across_seeds(dirs)
            refused[name] = False
        except ValueError:
            refused[name] = True
    check("across seeds: an unfinished run, another val task set, blueprint or actor model, a seed given twice and "
          "a run given twice are refused",
          all(refused.values()), refused)
    out = t / "harness.json"
    rc = cli.main(["select", str(a), str(b), str(c), "--out", str(out)])
    rc2 = cli.main(["select", str(dflt), "--out", str(t / "default.json")])
    check("select writes the chosen harness file, or the default marker that a measure config reads as no artifact",
          rc == 0 and rc2 == 0 and json.loads(out.read_text())["fields"]["instructions"] == "seed 2"
          and json.loads((t / "default.json").read_text()) == {"default": True}, out.read_text())


def report_tests(tmp):
    def arm(pr, sh, withheld=False):
        if withheld:
            return {"withheld": True, "blocks_not_complete": [[0, "incomplete"]]}
        return {"withheld": False, "pass_rate": pr, "passed": int(pr * 280), "declared": 280, "solved_per_hour": sh,
                "statuses": {"ok": 280}, "latency_p50_ok": 30.0, "latency_p95_ok": 60.0}
    run = Path(tmp) / "measure"
    run.mkdir()
    (run / "COMPLETE").write_text("{}")
    lv = {"default": arm(0.5, 100.0), "pick_0": arm(0.6, 110.0), "pick_1": arm(0.55, 90.0), "pick_2": arm(0.65, 120.0)}
    (run / "summary.json").write_text(json.dumps({"blueprint": "banking-assistant", "run_kind": "confirmatory",
                                                  "images": {"x": "y"}, "levels": {"4": lv, "16": dict(lv, pick_1=arm(0, 0, True))}}))
    shas = {"default": "default", "pick_0": "a" * 64, "pick_1": "b" * 64, "pick_2": "c" * 64}
    (run / "config.json").write_text(json.dumps({"blueprint": "banking-assistant",
                                                 "expected": {n: {"artifact_sha256": s} for n, s in shas.items()}}))
    prov = {"blueprint": "banking-assistant", "default_arm": "default",
            "seeds": [{"seed": i, "arm": f"pick_{i}"} for i in range(3)],
            "deployed": {"arm": "pick_2", "rule": "highest val"},
            "arms": {n: {"artifact_sha256": s, "source": "test"} for n, s in shas.items()}}
    rep = report.write(run, prov)
    r4 = rep["levels"]["4"]
    check("level 4: (i) = mean of the 3 seeds (0.6, 0.55, 0.65 -> 0.6, +0.10; solved/h 106.67, x1.067); (ii) "
          "deployed pick_2 +0.15, x1.2; report.txt written",
          r4["optimizer_outcome"]["pass_rate"] == 0.6 and r4["optimizer_outcome"]["pass_rate_vs_default"] == 0.1
          and r4["optimizer_outcome"]["solved_per_hour_ratio"] == 1.067 and r4["deployed"]["pass_rate_vs_default"] == 0.15
          and r4["deployed"]["solved_per_hour_ratio"] == 1.2 and (run / "report.txt").exists(), r4)
    r16 = rep["levels"]["16"]
    check("level 16: a withheld seed arm -> (i) not computable; (ii) still reported (its arms are complete)",
          not r16["optimizer_outcome"]["computable"] and not r16["deployed"].get("withheld"), r16)
    bad = json.loads(json.dumps(prov))
    bad["arms"]["pick_2"]["artifact_sha256"] = "d" * 64
    try:
        report.build(run, bad)
        r3 = None
    except report.ReportError as e:
        r3 = str(e)
    check("a provenance hash that differs from the applied artifact's -> refused", r3 and "pick_2" in r3, r3)
    refused = {}
    for name, edit in (("duplicate seed ids", lambda p: p.update(seeds=[{"seed": 0, "arm": "pick_0"}] * 3)),
                       ("seeds_required 1", lambda p: p.update(seeds=p["seeds"][:1], seeds_required=1)),
                       ("4 seeds", lambda p: p.update(seeds=p["seeds"] + [{"seed": 3, "arm": "pick_0"}])),
                       ("deployed not a pick", lambda p: p.update(deployed={"arm": "other"}, arms={**p["arms"], "other": {"artifact_sha256": "default"}})),
                       ("seed id not an integer", lambda p: p["seeds"][0].update(seed="0"))):
        q = json.loads(json.dumps(prov))
        edit(q)
        try:
            report.build(run, q)
            refused[name] = False
        except report.ReportError:
            refused[name] = True
    same = json.loads(json.dumps(prov))
    same["seeds"] = [{"seed": 0, "arm": "pick_0"}, {"seed": 1, "arm": "pick_0"}, {"seed": 2, "arm": "default"}]
    same["deployed"] = {"arm": "pick_0"}
    rs = report.build(run, same)["levels"]["4"]["optimizer_outcome"]
    check("provenance: duplicate seed ids, a smaller seeds_required, 4 seeds, a deployed arm that is no pick and a "
          "noninteger seed id are refused; 3 DISTINCT seeds that pick the same artifact / the default are valid "
          "((0.6 + 0.6 + 0.5) / 3)", all(refused.values()) and rs["computable"] and rs["pass_rate"] == 0.5667,
          (refused, rs))
    two = json.loads(json.dumps(prov))
    two["seeds"] = two["seeds"][:2]
    two["deployed"] = {"arm": "pick_1", "rule": "test"}
    rep2 = report.build(run, two)
    check("two of the 3 required seeds -> (i) not computable (never filled in), (ii) reported",
          not rep2["levels"]["4"]["optimizer_outcome"]["computable"]
          and "2 of the 3" in rep2["levels"]["4"]["optimizer_outcome"]["reason"]
          and rep2["levels"]["4"]["deployed"]["pass_rate"] == 0.55, rep2["levels"]["4"])


def main():
    tmp = tempfile.mkdtemp(prefix="ao-opt-")
    harness_tests()
    selection_tests()
    select_tests(tmp)
    report_tests(tmp)
    optimize_tests(tmp)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
