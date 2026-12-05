# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The attempt journal contract shared by both rollouts.

journal(event) receives JSON copies (never the live record):
  {"stage": "snapshot", "record": ...}   before release: the snapshot is durable before the slot is idle again
  {"stage": "final", "record": ...}      exactly ONCE per attempt, on every return path (ok / infra /
                                         invalid_evidence), with status, termination, needs_recovery, timings.total
                                         and n_calls. Summaries count only final records; an attempt with a snapshot
                                         but no final record makes its block incomplete.
A journal exception propagates and aborts the caller's block:
  * a SNAPSHOT write failure happens before release: the slot stays verifying (quarantined);
  * a FINAL write failure happens after release: the slot is idle again. The driver therefore holds its own lease on
    the slot until the final record is persisted, and schedules no more work on it after a final write failure.
The attempt deadline is ONE budget that includes verification: end / release get only the time left, and an attempt
that runs out of time during verification is infra (no extra allowance). timings.total is the real elapsed time,
cancellation and cleanup included (it can exceed the deadline by the transport's cleanup allowance).
A transport WorkerNotStopped still leaves its one final record (infra, fatal = true), then propagates: the driver
aborts the job (no COMPLETE)."""
import json
import time

from .control import ControlError
from .transport import WorkerNotStopped


def _copy(rec):
    return json.loads(json.dumps(rec, default=str))


class Attempt:
    def __init__(self, rec, journal, deadline_s):
        self.rec, self.journal = rec, journal
        self.t0 = time.monotonic()
        self.deadline = self.t0 + deadline_s
        rec.update(status=None, termination=None, needs_recovery=False, timings={})

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is not None and self.rec["status"] is None and not getattr(self, "_journal_failed", False):
            # a programming error: still ONE terminal record (infra, recover the slot), then raise again
            fatal = issubclass(et, WorkerNotStopped)
            self.rec.update(status="infra", needs_recovery=True, fatal=fatal,
                            termination=f"{'fatal' if fatal else 'internal error'} {et.__name__}: {str(ev)[:200]}")
            self._final()
        return False

    def left(self):
        return self.deadline - time.monotonic()

    def mark(self, name):
        self.rec["timings"][name] = round(time.monotonic() - self.t0, 3)

    def snapshot(self):
        self._write({"stage": "snapshot", "record": _copy(self.rec)})

    def release(self, ctl, snapshot_id):
        """One retry, only for a transport failure (release is idempotent for the same rollout / snapshot)."""
        try:
            return ctl.release(self.rec["rollout_id"], snapshot_id, timeout=self.left())
        except ControlError as e:
            if e.code is not None:
                raise
            return ctl.release(self.rec["rollout_id"], snapshot_id, timeout=self.left())

    def infra(self, why):
        self.rec["needs_recovery"] = True
        return self.done("infra", why)

    def done(self, status, why):
        self.rec.update(status=status, termination=why)
        return self._final()

    def _final(self):
        self.mark("total")
        self.rec["n_calls"] = len(self.rec.get("calls") or [])
        self._write({"stage": "final", "record": _copy(self.rec)})
        return self.rec

    def _write(self, ev):
        try:
            self.journal(ev)
        except BaseException:
            self._journal_failed = True
            raise
