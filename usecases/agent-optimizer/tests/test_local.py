# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline test of the local slots (local.LocalSlotGroup) for both blueprints, with a scripted fake model:
  - apply(default): every slot is healthy, attests the default and records the source identity
  - apply(an artifact): every slot restarts as a new generation and attests the artifact's hash
  - recover: the slot comes back as a new generation on the same harness
  - a slot whose model endpoint is down is excluded by the apply (its probe is not valid evidence)
  - close(): no slot process is left
Run from usecases/agent-optimizer with a Python that has the banking-assistant and customer-support-agent requirements:
  python -B tests/test_local.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import prepared  # noqa: E402
import fake_model  # noqa: E402
from agent_optimizer.expected import expected_attestation  # noqa: E402
from agent_optimizer.local import LocalSlotGroup, free_port  # noqa: E402

RESULTS = []
ARTIFACT = {"banking-assistant": ROOT / "agent_optimizer" / "banking" / "artifacts" / "pick_2.json",
            "customer-support-agent": ROOT / "agent_optimizer" / "csa" / "artifacts" / "pick_1.json"}


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:900]}"), flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def blueprint_tests(bp, tmp):
    src = prepared.src(bp)
    port = free_port()
    srv = fake_model.start(port, text_tools=bp == "customer-support-agent")
    model = {"base_url": f"http://127.0.0.1:{port}/v1", "model": "fake-4b", "api_key": None}
    events = []
    g = LocalSlotGroup(bp, src, 2, events.append, model, Path(tmp) / bp, deadline_s=120, wait_s=90)
    pids = []
    try:
        exp0 = expected_attestation(bp, src, None)
        live, excluded, _ = g.apply("default", None, exp0)
        pids += [p.pid for gen in g.current.values() for p in gen.procs]
        att = [g.current[s.release].attestation()[-1] for s in live]
        check(f"{bp}: apply(default) -> 2 healthy slots that attest the default; the apply is journaled; the slot "
              "identity is the local source tree hash",
              len(live) == 2 and not excluded and all(a["artifact_sha256"] == "default" for a in att)
              and events[-1]["event"] == "apply" and events[-1]["mode"] == "local"
              and g.images["baseline"]["source"].startswith("local:"), (excluded, att))
        uids0 = {s.release: s.pod_uid for s in live}

        art = json.loads(ARTIFACT[bp].read_text())
        exp1 = expected_attestation(bp, src, art)
        live, excluded, _ = g.apply("pick", art, exp1)
        pids += [p.pid for gen in g.current.values() for p in gen.procs]
        att = [g.current[s.release].attestation()[-1] for s in live]
        check(f"{bp}: apply(an artifact) -> every slot is a new generation that attests the artifact's hash",
              len(live) == 2 and not excluded and all(s.pod_uid != uids0[s.release] for s in live)
              and all(a["artifact_sha256"] == exp1["artifact_sha256"] for a in att), (excluded, att))

        old = live[0]
        new = g.recover(old)
        a = g.current[new.release].attestation()[-1]
        pids += [p.pid for p in g.current[new.release].procs]
        check(f"{bp}: recover -> the same slot as a new generation on the same harness; journaled",
              new.release == old.release and new.pod_uid != old.pod_uid
              and a["artifact_sha256"] == exp1["artifact_sha256"]
              and events[-1]["event"] == "recover" and events[-1]["ok"], (new.pod_uid, a, events[-1]))

        srv.shutdown()
        srv.server_close()
        live, excluded, _ = g.apply("default", None, exp0)
        check(f"{bp}: with the model endpoint down the probe is not valid evidence -> every slot is excluded",
              not live and len(excluded) == 2 and all("probe" in e["reason"] for e in excluded), excluded)
    finally:
        g.close()
        srv.server_close()
    check(f"{bp}: close() leaves no slot process", pids and not any(alive(p) for p in pids),
          [p for p in pids if alive(p)])


def main():
    tmp = tempfile.mkdtemp(prefix="ao-local-")
    for bp in ("customer-support-agent", "banking-assistant"):
        blueprint_tests(bp, tmp)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
