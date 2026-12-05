# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The agent optimizer command line.

Search (local, no Kubernetes):
  python -m agent_optimizer.cli optimize OPT_CONFIG --run-id ID [--seed N]
        one bounded search on local slots (optimize.py, local.py) into <results>/<ID>; exit 0 only with COMPLETE.
  python -m agent_optimizer.cli select RUN_DIR [RUN_DIR ...] --out HARNESS_FILE
        choose one harness across the seeds' runs (optimize.select_across_seeds) and write it: the harness file the
        blueprint loads through HARNESS_PATH, or {"default": true} when no seed beat the default.
Measurement on a cluster (the driver Job, deploy/driver-job.yaml):
  python -m agent_optimizer.cli deploy  CONFIG --arm NAME [--releases r1,r2]
        apply one arm of the config (an artifact, or the default) to releases and verify it (attestation by probe).
  python -m agent_optimizer.cli measure CONFIG --run-id ID
        the measure step (measure.py) into <results>/<ID>; exit 0 only with a COMPLETE marker.
  python -m agent_optimizer.cli report MEASURE_RUN_DIR PROVENANCE
        the result report (report.py) of a finished measure run; no cluster access.

OPT_CONFIG (JSON; see configs/):
  {"blueprint": "banking-assistant" | "customer-support-agent",
   "src": the blueprint's src directory (default: usecases/<blueprint> of this repository with the agent
          optimizer overlay, prepared in a temporary directory; overlay.py),
   "python": the interpreter with that blueprint's requirements (default: this interpreter),
   "slots": 4 (local slots = the search's concurrency), "seed": 0, "max_evals": 800, "deadline_s": 900,
   "infra_retries": 1, "results": "runs", optional "train_tasks" / "val_tasks" (subsets of the frozen splits),
   "model":     {"base_url": the agent model's OpenAI compatible /v1 URL, "model": its served name,
                 "api_key_env": the env variable holding its key, or omitted},
   "reflector": {"model": a litellm model id (e.g. "hosted_vllm/<name>"), "base_url", "api_key_env",
                 "max_tokens", "temperature", "top_p", "thinking", "minibatch"}}
  Keys are read from the environment only and never written to disk. Relative paths are relative to the config.
CONFIG (JSON; see deploy/configs/):
  {"blueprint", "src", "python" (the driver image's copies), "releases": ["bank-s01", ...] (level L uses the first
   L), "arms": [{"name": "default", "artifact": null}, {"name": "pick_0", "artifact": "path.json"}, ...],
   "run_kind": "confirmatory" (the default + 3 artifacts) | "calibration" (any other arm set),
   "levels": [4, 16], "k": 20, "k_per_block": 5, "warmup_per_slot": 0, "deadline_s": 900, "split": "test",
   "results": "/results", "namespace": null}
PROVENANCE (JSON): report.py's build() docstring.
An arm's artifact may be a pick.json or a select output: the marker {"default": true} becomes artifact null.
Artifact paths are relative to the config file. The banking DevUI token is read from DEVUI_AUTH_TOKEN."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import overlay
from .expected import default_fields, expected_attestation
from .harness import SCHEMA
from .measure import Journal
from .optimize import Optimize, check_splits, select_across_seeds
from .report import ReportError, write as write_report


def load_config(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    for a in cfg.get("arms", []):
        if a.get("artifact") is not None:
            p = Path(a["artifact"])
            p = p if p.is_absolute() else path.parent / p
            a["artifact_path"] = str(p)
            a["artifact"] = json.loads(p.read_text())
            if a["artifact"] == {"default": True}:      # a pick.json / select output for a default pick
                a["artifact"] = None
    names = [a["name"] for a in cfg.get("arms", [])]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate arm names: {names}")
    return cfg


def _expected_fn(cfg):
    py = cfg.get("python") or sys.executable
    return lambda art: expected_attestation(cfg["blueprint"], cfg["src"], art, python=py)


def _rel(base, p):
    p = Path(p)
    return p if p.is_absolute() else (base / p)


def _key(spec, what):
    """The key of a model endpoint from the env variable the config names (None if it names none)."""
    env = spec.pop("api_key_env", None)
    spec["api_key"] = os.environ.get(env) if env else None
    if env and not spec["api_key"]:
        raise SystemExit(f"{env} is not set (the {what} key)")
    return spec


def optimize(config, run_id, seed=None):
    from .local import LocalSlotGroup
    path = Path(config).resolve()
    cfg = json.loads(path.read_text())
    if seed is not None:
        cfg["seed"] = seed
    bp = cfg["blueprint"]
    check_splits(cfg)                               # before any helper or slot work
    model, refl = _key(dict(cfg["model"]), "agent model"), _key(dict(cfg["reflector"]), "reflector")
    cfg = {**cfg, "model": model, "reflector": refl}
    py = cfg.get("python") or sys.executable
    run_dir = _rel(path.parent, cfg.get("results", "runs")) / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"run directory {run_dir} is not empty (one directory per run id)")
    prepared = None
    if cfg.get("src"):
        cfg["src"] = str(_rel(path.parent, cfg["src"]))
    else:                                           # the blueprint with the overlay, in a temporary directory
        prepared = Path(tempfile.mkdtemp(prefix=f"agent-optimizer-{bp}-"))
        try:
            cfg["src"] = str(overlay.prepare(bp, prepared / "tree") / "src")
        except overlay.OverlayError as e:
            shutil.rmtree(prepared, ignore_errors=True)
            raise SystemExit(str(e)) from None
    group = None
    try:
        group = LocalSlotGroup(bp, cfg["src"], cfg.get("slots", 4), lambda ev: None, model, run_dir / "slots",
                               python=py, deadline_s=cfg.get("deadline_s", 900), wait_s=cfg.get("wait_s", 180))
        res = Optimize(cfg, run_dir, lambda art: expected_attestation(bp, cfg["src"], art, python=py),
                       default_fields(bp, cfg["src"], python=py)).run(group)
    finally:
        if group is not None:
            group.close()
        if prepared is not None:
            shutil.rmtree(prepared, ignore_errors=True)
    print(json.dumps(res, indent=1))
    return 0


def select(run_dirs, out):
    chosen, entries = select_across_seeds(run_dirs)
    art = chosen["artifact"]
    if art is not None and (art.get("schema") != SCHEMA or art.get("blueprint") != chosen["blueprint"]):
        raise SystemExit("the chosen pick is not a harness artifact of this blueprint")
    Path(out).write_text(json.dumps(art if art is not None else {"default": True}, indent=1) + "\n")
    print(json.dumps({"chosen": {k: chosen.get(k) for k in ("seed", "candidate_sha", "val_score", "calls_mean",
                                                             "length", "is_default")},
                      "seeds": [{k: e[k] for k in ("seed", "default_val", "is_default", "candidate_sha", "val_score",
                                                   "calls_mean", "length")} for e in entries],
                      "out": str(out)}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agent_optimizer.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("optimize")
    o.add_argument("config")
    o.add_argument("--run-id", required=True)
    o.add_argument("--seed", type=int)
    s = sub.add_parser("select")
    s.add_argument("run_dirs", nargs="+")
    s.add_argument("--out", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("config")
    d.add_argument("--arm", required=True)
    d.add_argument("--releases")
    m = sub.add_parser("measure")
    m.add_argument("config")
    m.add_argument("--run-id", required=True)
    r = sub.add_parser("report")
    r.add_argument("run_dir")
    r.add_argument("provenance")
    a = ap.parse_args(argv)
    if a.cmd == "optimize":
        return optimize(a.config, a.run_id, a.seed)
    if a.cmd == "select":
        return select(a.run_dirs, a.out)
    if a.cmd == "report":
        try:
            write_report(a.run_dir, json.loads(Path(a.provenance).read_text()))
        except ReportError as e:
            print(f"REPORT REFUSED: {e}", file=sys.stderr)
            return 1
        print(Path(a.run_dir, "report.txt").read_text())
        return 0
    return cluster_command(a)


def cluster_command(a):
    from .cluster import SlotGroup
    from .kube import Kube
    from .measure import Measure
    cfg = load_config(a.config)
    kube = Kube(cfg.get("namespace"))
    token = os.environ.get("DEVUI_AUTH_TOKEN", "")
    if cfg["blueprint"] == "banking-assistant" and not token:
        raise SystemExit("DEVUI_AUTH_TOKEN is not set (the token the banking slots were installed with)")
    results = Path(cfg.get("results", "/results"))
    if a.cmd == "deploy":
        arm = next((x for x in cfg["arms"] if x["name"] == a.arm), None)
        if arm is None:
            raise SystemExit(f"no arm {a.arm!r} in the config")
        releases = a.releases.split(",") if a.releases else cfg["releases"]
        results.mkdir(parents=True, exist_ok=True)
        journal = Journal(results / f"deploy-{time.strftime('%Y%m%dT%H%M%S')}-{a.arm}.jsonl")
        expected = _expected_fn(cfg)(arm["artifact"])
        group = SlotGroup(cfg["blueprint"], kube, releases, journal, devui_token=token,
                          deadline_s=cfg.get("deadline_s", 900))
        healthy, excluded, secs = group.apply(a.arm, arm["artifact"], expected)
        journal.close()
        print(json.dumps({"arm": a.arm, "artifact_sha256": expected["artifact_sha256"], "seconds": secs,
                          "healthy": [s.release for s in healthy], "excluded": excluded}, indent=1))
        return 1 if excluded else 0
    summary = Measure(cfg, kube, results / a.run_id, _expected_fn(cfg)).run(devui_token=token)
    # exit 0 = the schedule finished (COMPLETE), not "every comparison is valid": see the withheld count
    print(json.dumps(summary, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
