# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Helm render checks of the banking-assistant and customer-support-agent charts with the agent optimizer overlay:
the default render differs from the blueprint's own chart only by the strategy and the POD_UID env; evaluation
refuses memory on and a missing fixture; a valid evaluation render has the control Service, the NetworkPolicy,
Recreate, the EVAL_* env and no HTTPRoute; with evaluation off nothing of it is rendered.
  python3 tests/test_charts.py   (needs helm)"""
import difflib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepared  # noqa: E402

USECASES = HERE.parent.parent
RESULTS = []
BASE = {"banking-assistant": ["--set", "agent.openaiApiKey=x", "--set", "agent.devuiAuthToken=x", "--set",
                              "agent.modelName=x"],
        "customer-support-agent": ["--set", "agent.llmApiKey=x"]}
ROUTE = ["--set", "httpRoute.enabled=true", "--set", "httpRoute.host=t.solutions.ai"]
MEM_OFF = {"banking-assistant": ["--set-string", "agent.enableMemory=false"],
           "customer-support-agent": ["--set", "agent.memory.enabled=false"]}


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:600]}"), flush=True)


def render(chart_dir, args):
    r = subprocess.run(["helm", "template", "t", str(chart_dir), *args], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def main():
    for uc in ("banking-assistant", "customer-support-agent"):
        old = USECASES / uc / "helm-chart"
        new = prepared.blueprint_dir(uc) / "helm-chart"
        _, a, _ = render(old, BASE[uc] + ROUTE)
        _, b, _ = render(new, BASE[uc] + ROUTE)
        diff = [d for d in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
                if not d.startswith(("---", "+++", "@@"))]
        added = [d[1:] for d in diff if d.startswith("+")]
        removed = [d[1:] for d in diff if d.startswith("-")]
        want = sorted(["strategy:", "type: RollingUpdate", "env:", "- name: POD_UID", "valueFrom:", "fieldRef:",
                       "fieldPath: metadata.uid"])
        check(f"{uc}: default render = the blueprint's chart + strategy RollingUpdate + POD_UID env only",
              a and not removed and sorted(x.strip() for x in added) == want, (added, removed))
        ev = ["--set", "evaluation.enabled=true", "--set", "httpRoute.enabled=false"]
        rc, _, err = render(new, BASE[uc] + ev + ["--set", "evaluation.fixtureConfigMap=fx"])
        check(f"{uc}: evaluation with memory ON is refused", rc != 0 and "memory" in err.lower(), err[-300:])
        rc, _, err = render(new, BASE[uc] + ev + MEM_OFF[uc])
        check(f"{uc}: evaluation without fixtureConfigMap is refused", rc != 0 and "fixtureConfigMap" in err, err[-300:])
        rc, out, err = render(new, BASE[uc] + ev + MEM_OFF[uc] + ["--set", "evaluation.fixtureConfigMap=fx",
                                                                   "--set", "harness.configMap=h1",
                                                                   "--set", "strategy=Recreate"])
        check(f"{uc}: a valid evaluation render: control Service, NetworkPolicy, Recreate, EVAL_* env, HARNESS_PATH, "
              "fixture mount, no HTTPRoute",
              rc == 0 and "-eval-control" in out and "kind: NetworkPolicy" in out and "type: Recreate" in out
              and "EVAL_CONTROL_ENABLED" in out and "EVAL_FIXTURE_PATH" in out and "HARNESS_PATH" in out
              and "name: fx" in out and "kind: HTTPRoute" not in out, err[-300:])
        rc, out, _ = render(new, BASE[uc] + ROUTE + ["--set", "evaluation.fixtureConfigMap=fx"])
        check(f"{uc}: fixtureConfigMap set but evaluation OFF -> no fixture volume, no EVAL_* env",
              rc == 0 and "eval-fixture" not in out and "EVAL_" not in out)
    print(f"{sum(ok for _, ok in RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
