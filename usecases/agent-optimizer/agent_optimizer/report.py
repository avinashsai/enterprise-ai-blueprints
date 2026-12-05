# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The result report of one blueprint from a FINISHED measure run (COMPLETE marker) and the
declared provenance of its arms.

Results rule, per concurrency level, both against the default measured in the same run:
  (i)  optimizer outcome  = the mean of the 3 seeds' val selected artifacts (a seed whose pick did not beat the
                            default on val IS the default arm), with every seed shown; it needs 3 DISTINCT seeds,
                            else it is reported as not computable (never filled in);
  (ii) deployed artifact  = the one declared deployed arm.
Pass rate and solved / h come from the measure summary (declared denominator; recovery inside the block time); an
per arm result the measure withheld is withheld here too, and so is every quantity that needs it.
Provenance (the config's "provenance"): per arm the artifact hash, its source and selection; each declared hash is
checked against the hash the measure applied (config.json "expected"), so a report cannot pair a number with the
wrong artifact. A calibration run is labelled as such.
Writes <measure run>/report.json and report.txt."""
import json
from pathlib import Path


class ReportError(Exception):
    pass


def _arm(levels, lv, arm):
    a = (levels.get(str(lv)) or {}).get(arm)
    if a is None:
        raise ReportError(f"arm {arm!r} is not in the measure summary at level {lv}")
    return a


SEEDS = 3          # quantity (i) is the mean of exactly 3 seeds' picks (the selection rule, README); not configurable


def check_provenance(prov):
    """Structure of a provenance file; raises ReportError. Seed IDENTITIES must be distinct integers (two seeds may
    legitimately pick the same artifact or the default: arms may repeat); at most SEEDS seeds; the deployed arm is
    the default or one of the seeds' arms; every named arm has provenance."""
    for k in ("blueprint", "default_arm", "seeds", "deployed", "arms"):
        if k not in prov:
            raise ReportError(f"provenance without {k!r}")
    if "seeds_required" in prov and prov["seeds_required"] != SEEDS:
        raise ReportError(f"seeds_required is fixed at {SEEDS} by the selection rule (README), not {prov['seeds_required']!r}")
    seeds = prov["seeds"]
    if not isinstance(seeds, list) or not all(isinstance(x, dict) and "seed" in x and "arm" in x for x in seeds):
        raise ReportError("seeds must be a list of {seed, arm}")
    ids = [x["seed"] for x in seeds]
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids) or len(set(ids)) != len(ids):
        raise ReportError(f"seed identities must be distinct integers: {ids}")
    if len(seeds) > SEEDS:
        raise ReportError(f"{len(seeds)} seeds; the selection rule (README) has {SEEDS}")
    dep = (prov["deployed"] or {}).get("arm")
    if dep not in {prov["default_arm"], *(x["arm"] for x in seeds)}:
        raise ReportError(f"the deployed arm {dep!r} is neither the default nor a seed's pick")
    named = {prov["default_arm"], dep, *(x["arm"] for x in seeds)}
    if named - set(prov["arms"]):
        raise ReportError(f"arms without provenance: {sorted(named - set(prov['arms']))}")


def build(run_dir, prov):
    """prov: {"blueprint", "default_arm", "seeds": [{"seed", "arm", "source"}], "deployed": {"arm", "rule"},
    "arms": {name: {"artifact_sha256", "source", "selection"}}} (check_provenance)."""
    check_provenance(prov)
    run_dir = Path(run_dir)
    if not (run_dir / "COMPLETE").exists():
        raise ReportError(f"{run_dir}: no COMPLETE marker (the measure did not finish)")
    summary = json.loads((run_dir / "summary.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    if summary["blueprint"] != prov["blueprint"] or cfg["blueprint"] != prov["blueprint"]:
        raise ReportError(f"blueprint mismatch: measure {summary['blueprint']}, provenance {prov['blueprint']}")
    applied = {n: e["artifact_sha256"] for n, e in cfg["expected"].items()}
    for name, p in prov["arms"].items():
        if name not in applied:
            raise ReportError(f"provenance arm {name!r} was not measured")
        if applied[name] != p["artifact_sha256"]:
            raise ReportError(f"arm {name!r}: the measure applied {applied[name]}, provenance says "
                              f"{p['artifact_sha256']}")
    if applied[prov["default_arm"]] != "default":
        raise ReportError(f"the default arm {prov['default_arm']!r} did not run the default harness")
    need = SEEDS
    out = {"blueprint": prov["blueprint"], "run_kind": summary.get("run_kind"), "measure_run": str(run_dir),
           "images": summary.get("images"), "source": summary.get("source"), "provenance": prov, "levels": {}}
    for lv in summary["levels"]:
        levels = summary["levels"]
        d = _arm(levels, lv, prov["default_arm"])
        row = {"default": _metrics(d)}
        seeds = [{"seed": s["seed"], "arm": s["arm"], **_metrics(_arm(levels, lv, s["arm"]))} for s in prov["seeds"]]
        row["seeds"] = seeds
        if len(seeds) != need:
            row["optimizer_outcome"] = {"computable": False,
                                        "reason": f"{len(seeds)} of the {need} seeds' artifacts were measured"}
        elif d["withheld"] or any(s["withheld"] for s in seeds):
            row["optimizer_outcome"] = {"computable": False, "reason": "a needed per arm result is withheld"}
        else:
            pr = sum(s["pass_rate"] for s in seeds) / need
            sh = sum(s["solved_per_hour"] for s in seeds) / need
            row["optimizer_outcome"] = {"computable": True, "pass_rate": round(pr, 4),
                                        "pass_rate_vs_default": round(pr - d["pass_rate"], 4),
                                        "solved_per_hour": round(sh, 2),
                                        "solved_per_hour_ratio": round(sh / d["solved_per_hour"], 3)
                                        if d["solved_per_hour"] else None}
        dep = _metrics(_arm(levels, lv, prov["deployed"]["arm"]))
        if dep["withheld"] or d["withheld"]:
            row["deployed"] = {"arm": prov["deployed"]["arm"], "withheld": True}
        else:
            row["deployed"] = {"arm": prov["deployed"]["arm"], **dep,
                               "pass_rate_vs_default": round(dep["pass_rate"] - d["pass_rate"], 4),
                               "solved_per_hour_ratio": round(dep["solved_per_hour"] / d["solved_per_hour"], 3)
                               if d["solved_per_hour"] else None}
        out["levels"][lv] = row
    return out


def _metrics(a):
    if a.get("withheld"):
        return {"withheld": True}
    return {"withheld": False, "pass_rate": a["pass_rate"], "passed": a["passed"], "declared": a["declared"],
            "solved_per_hour": a["solved_per_hour"], "latency_p50_ok": a.get("latency_p50_ok"),
            "latency_p95_ok": a.get("latency_p95_ok"), "statuses": a["statuses"]}


def _ratio(x):
    return "ratio n/a" if x is None else f"x{x}"


def _pct(x):
    return "withheld" if x is None else f"{100 * x:.1f}%"


def text(rep):
    lines = [f"agent optimizer: {rep['blueprint']} (measure run {rep['measure_run']}, run kind {rep['run_kind']})"]
    if rep["run_kind"] != "confirmatory":
        why = sorted({r["optimizer_outcome"].get("reason") for r in rep["levels"].values()
                      if not r["optimizer_outcome"]["computable"]})
        lines.append("CALIBRATION RUN (not the declared confirmatory arm set): (i) "
                     + (f"not computable ({'; '.join(why)})" if why else "computed, but descriptive only")
                     + "; (ii) the deployed arm vs the default of the same run is reported.")
    lines.append(f"slot image: {rep['images']}")
    src = rep.get("source")
    lines.append(f"driver source: tree {src['tree_sha256']} ({src['n_files']} files)" if src
                 else "driver source: NOT RECORDED (the measure ran without a source manifest)")
    for lv, row in rep["levels"].items():
        d = row["default"]
        lines.append(f"\nconcurrency {lv}")
        fmt = lambda m: ("withheld" if m["withheld"] else  # noqa: E731
                         f"pass {_pct(m['pass_rate'])} ({m['passed']}/{m['declared']}), {m['solved_per_hour']:.1f} solved/h")
        lines.append(f"  default                 {fmt(d)}")
        for s in row["seeds"]:
            lines.append(f"  seed {s['seed']} pick ({s['arm']:>8})  {fmt(s)}")
        oo = row["optimizer_outcome"]
        lines.append("  (i) optimizer outcome   " + (
            f"mean pass {_pct(oo['pass_rate'])} ({oo['pass_rate_vs_default'] * 100:+.1f} points), "
            f"{oo['solved_per_hour']:.1f} solved/h ({_ratio(oo['solved_per_hour_ratio'])})" if oo["computable"]
            else f"not computable: {oo['reason']}"))
        dp = row["deployed"]
        lines.append(f"  (ii) deployed ({dp['arm']})  " + ("withheld" if dp.get("withheld") else
                     f"pass {_pct(dp['pass_rate'])} ({dp['pass_rate_vs_default'] * 100:+.1f} points), "
                     f"{dp['solved_per_hour']:.1f} solved/h ({_ratio(dp['solved_per_hour_ratio'])})"))
    lines.append("\nprovenance")
    for name, p in rep["provenance"]["arms"].items():
        lines.append(f"  {name}: {p['artifact_sha256'][:16]}  {p.get('source', '')}  {p.get('selection', '')}")
    lines.append(f"  deployed rule: {rep['provenance']['deployed'].get('rule', '')}")
    return "\n".join(lines) + "\n"


def write(run_dir, prov):
    rep = build(run_dir, prov)
    Path(run_dir, "report.json").write_text(json.dumps(rep, indent=1))
    Path(run_dir, "report.txt").write_text(text(rep))
    return rep
