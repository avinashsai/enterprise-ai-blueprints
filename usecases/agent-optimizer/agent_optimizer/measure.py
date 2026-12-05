# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The measure step for one blueprint.

For each concurrency level L (the first L releases of the config form the level's slot group):
  rounds = K / k_per_block; round r runs every arm once, in the declared order (even r) or reversed (odd r):
  A B C D, D C B A, ...  One BLOCK = one arm at one level: every test task x k_per_block trials.
  Per block:
    apply      the arm to the L slots (cluster.SlotGroup.apply: ConfigMap, Recreate, endpoints, state, probe). Fewer
               than L healthy slots -> the block does NOT run (recorded "not_run"; concurrency never changes).
    warmup     the apply's probe IS the warmup: every slot has served one discarded rollout on its current pod
               before the timer starts, for every arm alike (warmup_per_slot = 0, the default). warmup_per_slot = n
               adds n discarded rollouts PINNED to each slot (its own journal), outside the timer.
               The probe / warmup cost is reported apart: apply_seconds (probes included), warmup_seconds.
    timed      L workers, one per slot (each holds its slot until the attempt's final record is durable); a monotonic
               timer from before the first begin to after every scheduled attempt is terminal and every in window
               recovery is done. An infra record (needs_recovery) -> recovery inside the timer -> the worker goes on.
               A recovery that fails -> the slot is lost: no new attempt starts in the block, it is "incomplete".
    status     complete | invalid (an invalid_evidence record) | incomplete | not_run. Only complete blocks are
               throughput / comparative results; a per arm summary is withheld unless all its blocks are complete.
               Each block also reports slot utilization = busy slot seconds / (L x wall), busy = each attempt plus
               any recovery after it: descriptive only (a block of 70 attempts at L = 16 has a partial last wave).
Fatal (no COMPLETE marker, the exception propagates, nonzero exit): transport.WorkerNotStopped (a request worker that
did not stop; its attempt keeps its final record with fatal = true, no new attempt starts), a journal write failure,
a Kubernetes failure while creating / reading the candidate ConfigMap (not retried), a programming error.
COMPLETE (written last, after the summaries) means the SCHEDULE finished; it states how many (level, arm) results
are withheld. run_kind: "confirmatory" needs the default + 3 frozen artifacts (4 arms, the default first);
"calibration" is any other arm set and is labelled so in the summary.
Source identity: the driver image's SOURCE.json (deploy/source_manifest.py, written at the image build) is copied to
the run directory as source.json; its tree hash goes into config.json and summary.json next to the images (null when
the driver runs outside its image: no manifest; a confirmatory measure then refuses to start).
Run directory: config.json, source.json, events.jsonl (apply / probe / recover / block), records.jsonl (snapshot +
final records of the timed attempts), warmup.jsonl, summary.json, COMPLETE."""
import json
import os
import threading
import time
from pathlib import Path

from . import bank_rollout, csa_rollout
from .cluster import SlotGroup, SlotUnhealthy

SOURCE_JSON = Path(__file__).resolve().parent.parent / "SOURCE.json"    # /opt/agent-optimizer/SOURCE.json in the image


def source_identity(path=SOURCE_JSON):
    """(identity, full manifest) of the driver image's source, or (None, None) without a manifest."""
    path = Path(path)
    if not path.exists():
        return None, None
    m = json.loads(path.read_text())
    return {"schema": m["schema"], "tree_sha256": m["tree_sha256"], "n_files": m["n_files"]}, m

ROLLOUT = {"banking-assistant": bank_rollout, "customer-support-agent": csa_rollout}
TASK_KEY = {"banking-assistant": ("task", "family"), "customer-support-agent": ("id", "domain")}


class Journal:
    """Append only JSON lines, flushed and fsynced per line (a failure raises: fatal to the run)."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def __call__(self, ev):
        line = json.dumps({"t": round(time.time(), 3), **ev}, default=str) + "\n"
        with self.lock:
            self.f.write(line)
            self.f.flush()
            os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))], 2)


def schedule(arms, levels, k, k_per_block):
    """-> [(level, round, arm name)] in run order."""
    if k % k_per_block:
        raise ValueError(f"K={k} is not a multiple of k_per_block={k_per_block}")
    names = [a["name"] for a in arms]
    return [(lv, r, a) for lv in levels for r in range(k // k_per_block)
            for a in (names if r % 2 == 0 else names[::-1])]


class Measure:
    def __init__(self, cfg, kube, run_dir, expected_fn):
        """cfg: the measure config (cli.py); expected_fn(artifact or None) -> the expected attestation."""
        self.cfg, self.kube, self.dir = cfg, kube, Path(run_dir)
        self.bp = cfg["blueprint"]
        self.R = ROLLOUT[self.bp]
        data = bank_rollout.BK if self.bp == "banking-assistant" else csa_rollout.CS
        ids = cfg.get("tasks") or json.loads((data / "splits.json").read_text())[cfg.get("split", "test")]
        self.tasks = [self.R.TASKS[t] for t in ids]
        self.k, self.kpb = cfg.get("k", 20), cfg.get("k_per_block", 5)
        self.levels = cfg.get("levels", [4, 16])
        if (not isinstance(self.levels, list) or not self.levels or len(set(self.levels)) != len(self.levels)
                or not all(isinstance(lv, int) and not isinstance(lv, bool) and lv > 0 for lv in self.levels)):
            raise ValueError(f"levels must be a nonempty list of distinct positive integers, not {self.levels!r}")
        if len(set(cfg["releases"])) != len(cfg["releases"]):
            raise ValueError("releases must be distinct (a slot is counted once)")
        if max(self.levels) > len(cfg["releases"]):
            raise ValueError(f"level {max(self.levels)} needs {max(self.levels)} releases, "
                             f"the config has {len(cfg['releases'])}")
        self.arms = cfg["arms"]                     # [{name, artifact (dict) or None}]
        self.expected = {a["name"]: expected_fn(a["artifact"]) for a in self.arms}   # before anything is applied
        self.deadline_s = cfg.get("deadline_s", 900)
        self.warmup = cfg.get("warmup_per_slot", 0)
        self.run_kind = cfg.get("run_kind")
        if self.run_kind not in ("confirmatory", "calibration"):
            raise ValueError('run_kind must be "confirmatory" or "calibration"')
        if self.run_kind == "confirmatory" and (len(self.arms) != 4 or self.arms[0]["artifact"] is not None):
            raise ValueError("a confirmatory measure needs 4 arms: the default first, then the 3 frozen artifacts")
        self.images = {"lock": threading.Lock(), "baseline": None}   # one image identity for the whole run
        self.source, self._manifest = source_identity(cfg.get("source_manifest", SOURCE_JSON))
        if self.run_kind == "confirmatory" and self.source is None:
            raise ValueError("a confirmatory measure needs the driver's source manifest (SOURCE.json of the image)")

    # ------------------------------------------------------------------ one rollout
    def _rollout(self, live, task, trial, arm, journal, seed):
        exp = self.expected[arm]
        if self.bp == "customer-support-agent":
            return self.R.rollout(live.slot, task, trial, arm, exp, journal, seed=seed, deadline_s=self.deadline_s)
        return self.R.rollout(live.slot, task, trial, arm, exp, journal, deadline_s=self.deadline_s)

    # ------------------------------------------------------------------ a pool of workers over attempts
    _pre_reserve = None                             # tests only: called by a worker right before it reserves

    def _run_pool(self, group, slots, attempts, journal, arm, on_record, pinned=False):
        """Each worker owns one slot. attempts: one shared queue, or (pinned) the same list for EVERY slot.
        Scheduling boundary = the reservation: a worker checks the stop flag and dequeues under ONE lock, and stop
        is published under that lock, so no attempt is reserved after a fatal error or a lost slot; an attempt
        already reserved finishes under the normal lifecycle. Every input slot has a defined state from the start
        (a worker that never reserved keeps its slot, healthy and not lost).
        -> (the live slots after any recovery, lost releases, fatal exception or None, attempts never started,
        busy slot seconds)."""
        queues = {s.release: list(attempts) for s in slots} if pinned else None
        shared = list(attempts)
        qlock = threading.Lock()
        flag = {"stop": False}
        lost, fatal, busy = [], [], []
        current = {s.release: s for s in slots}

        def halt():
            with qlock:
                flag["stop"] = True

        def worker(live):
            q = queues[live.release] if pinned else shared
            while True:
                if self._pre_reserve:
                    self._pre_reserve(live.release)
                with qlock:
                    if flag["stop"] or not q:
                        return
                    task, trial, seed = q.pop(0)
                t = time.monotonic()
                try:
                    rec = self._rollout(live, task, trial, arm, journal, seed)
                    on_record(rec)
                    if rec.get("needs_recovery"):
                        live = group.recover(live)
                        with qlock:
                            current[live.release] = live
                except SlotUnhealthy as e:
                    with qlock:
                        lost.append({"release": live.release, "reason": str(e)[:300]})
                    halt()
                    return
                except BaseException as e:  # noqa: BLE001  # fatal: stop everything, raised again by the caller
                    with qlock:
                        fatal.append(e)
                    halt()
                    return
                finally:
                    with qlock:
                        busy.append(time.monotonic() - t)

        threads = [threading.Thread(target=worker, args=(s,), name=f"slot {s.release}") for s in slots]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        gone = {x["release"] for x in lost}
        alive = [current[s.release] for s in slots if s.release not in gone]
        left = sum(len(q) for q in queues.values()) if pinned else len(shared)
        return alive, lost, (fatal[0] if fatal else None), left, sum(busy)

    # ------------------------------------------------------------------ one block
    def block(self, groups, level, rnd, arm, events, records, warm):
        group = groups[level]
        art = next(a["artifact"] for a in self.arms if a["name"] == arm)
        healthy, excluded, apply_s = group.apply(arm, art, self.expected[arm])
        head = {"level": level, "round": rnd, "arm": arm, "apply_seconds": apply_s,
                "slots": [s.release for s in healthy], "excluded": excluded}
        if len(healthy) < level:
            ev = {"event": "block", **head, "status": "not_run",
                  "reason": f"{len(healthy)} healthy slots < level {level}"}
            events(ev)
            return ev
        # warmup: discarded, outside the timer
        t_w = time.monotonic()
        wtasks = [(self.tasks[i % len(self.tasks)], -1 - i, 0) for i in range(self.warmup)]
        healthy, lost, fatal, _, _ = self._run_pool(group, healthy, wtasks, warm, arm, lambda r: None, pinned=True)
        if fatal:
            raise fatal
        warm_s = round(time.monotonic() - t_w, 1)
        if lost:
            ev = {"event": "block", **head, "status": "not_run", "warmup_seconds": warm_s,
                  "reason": f"slot lost in warmup: {lost}"}
            events(ev)
            return ev
        trials = [(t, rnd * self.kpb + j, rnd * self.kpb + j) for j in range(self.kpb) for t in self.tasks]
        recs = []
        lock = threading.Lock()

        def keep(r):
            with lock:
                recs.append(r)
        def journal(ev):                            # every timed record names its block
            records({**ev, "level": level, "round": rnd})
        t0 = time.monotonic()
        _, lost, fatal, unstarted, busy = self._run_pool(group, healthy, trials, journal, arm, keep)
        wall = time.monotonic() - t0
        if fatal:
            raise fatal
        st = {}
        for r in recs:
            st[r["status"]] = st.get(r["status"], 0) + 1
        status = ("incomplete" if lost or unstarted or len(recs) != len(trials)
                  else "invalid" if st.get("invalid_evidence") else "complete")
        ev = {"event": "block", **head, "status": status, "warmup_seconds": warm_s, "wall_seconds": round(wall, 2),
              "scheduled": len(trials), "terminal": len(recs), "unstarted": unstarted, "lost": lost,
              "statuses": st, "passed": sum(1 for r in recs if r.get("passed") is True),
              "utilization": round(busy / (level * wall), 3) if wall else None}
        events(ev)
        return ev

    # ------------------------------------------------------------------ the run
    def run(self, devui_token="", url_for=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        if (self.dir / "COMPLETE").exists() or (self.dir / "records.jsonl").exists():
            raise RuntimeError(f"run directory {self.dir} is not empty (one directory per run id)")
        if self._manifest is not None:
            (self.dir / "source.json").write_text(json.dumps(self._manifest, indent=1) + "\n")
        (self.dir / "config.json").write_text(json.dumps({**self.cfg, "expected": self.expected, "source": self.source},
                                                         indent=1, default=str))
        events, records, warm = (Journal(self.dir / n) for n in ("events.jsonl", "records.jsonl", "warmup.jsonl"))
        groups = {lv: SlotGroup(self.bp, self.kube, self.cfg["releases"][:lv], events, url_for=url_for,
                                devui_token=devui_token, deadline_s=self.deadline_s,
                                wait_s=self.cfg.get("wait_s", 600), poll_s=self.cfg.get("poll_s", 2.0),
                                images=self.images)
                  for lv in self.levels}
        blocks = []
        for lv, rnd, arm in schedule(self.arms, self.levels, self.k, self.kpb):
            blocks.append(self.block(groups, lv, rnd, arm, events, records, warm))
        for j in (events, records, warm):
            j.close()
        summary = summarize(self.bp, self.dir / "records.jsonl", blocks, [a["name"] for a in self.arms],
                            self.levels, len(self.tasks) * self.k)
        summary.update(run_kind=self.run_kind, images=self.images["baseline"], source=self.source)
        withheld = sum(1 for lv in summary["levels"].values() for a in lv.values() if a["withheld"])
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1))
        with open(self.dir / "COMPLETE", "w") as f:
            f.write(json.dumps({"meaning": "the schedule finished; see summary.json for withheld results",
                                "blocks": len(blocks), "withheld_level_arms": withheld, "run_kind": self.run_kind,
                                "t": time.time()}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return summary


def summarize(blueprint, records_path, blocks, arms, levels, declared):
    """Per (level, arm): withheld unless every block is complete. Pass rate on the DECLARED attempts (tasks x K);
    solved / h = passed / the summed block wall time; latency over every final record of the arm (seconds)."""
    tk, fk = TASK_KEY[blueprint]
    finals = []
    with open(records_path, encoding="utf-8") as f:
        for ln in f:
            ev = json.loads(ln)
            if ev.get("stage") == "final":
                finals.append((ev["level"], ev["round"], ev["record"]))
    out = {"blueprint": blueprint, "declared_attempts_per_arm": declared, "levels": {}}
    for lv in levels:
        out["levels"][str(lv)] = {}
        for arm in arms:
            bl = [b for b in blocks if b["level"] == lv and b["arm"] == arm]
            bad = [(b["round"], b["status"]) for b in bl if b["status"] != "complete"]
            apply_s = round(sum(b["apply_seconds"] for b in bl), 1)
            if bad:
                out["levels"][str(lv)][arm] = {"withheld": True, "blocks_not_complete": bad, "apply_seconds": apply_s}
                continue
            rounds = {b["round"] for b in bl}
            rs = [r for lvl, rnd, r in finals if lvl == lv and rnd in rounds and r["arm"] == arm]
            if len(rs) != declared:                 # the count invariant: never publish a rate over other counts
                out["levels"][str(lv)][arm] = {"withheld": True, "apply_seconds": apply_s,
                                               "blocks_not_complete": [[None, f"{len(rs)} final records, "
                                                                              f"{declared} declared"]]}
                continue
            passed = sum(1 for r in rs if r.get("passed") is True)
            wall = sum(b["wall_seconds"] for b in bl)
            st = {}
            for r in rs:
                st[r["status"]] = st.get(r["status"], 0) + 1
            lat = [r["timings"]["total"] for r in rs if "total" in r.get("timings", {})]
            ok_lat = [r["timings"]["total"] for r in rs if r["status"] == "ok" and "total" in r.get("timings", {})]
            by = lambda key: {k: {"attempted": n, "passed": p, "pass_rate": round(p / n, 4)}  # noqa: E731
                              for k, n, p in _group(rs, key)}
            out["levels"][str(lv)][arm] = {
                "withheld": False, "attempted": len(rs), "declared": declared, "passed": passed,
                "pass_rate": round(passed / declared, 4), "statuses": st, "wall_seconds": round(wall, 1),
                "solved_per_hour": round(passed / wall * 3600, 2) if wall else None,
                "latency_p50": _pct(lat, 0.5), "latency_p95": _pct(lat, 0.95),
                "latency_p50_ok": _pct(ok_lat, 0.5), "latency_p95_ok": _pct(ok_lat, 0.95),
                "latency_note": "seconds per attempt (timings.total), recovery excluded; *_ok = completed (ok) "
                                "records, the others = every final record; solved_per_hour includes recovery; utilization: busy = attempt + any recovery",
                "utilization_by_block": [b["utilization"] for b in sorted(bl, key=lambda b: b["round"])],
                "apply_seconds": apply_s, "warmup_seconds": round(sum(b.get("warmup_seconds", 0) for b in bl), 1),
                "per_task": by(tk), "per_family": by(fk)}
    return out


def _group(rs, key):
    keys = sorted({r[key] for r in rs})
    return [(k, sum(1 for r in rs if r[key] == k), sum(1 for r in rs if r[key] == k and r.get("passed") is True))
            for k in keys]
