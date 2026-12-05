# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Client for a slot's evaluation control listener (begin / end / release / state).

Transport: agent_optimizer.transport (absolute deadline, cancelled request on timeout). Every transport / decode
failure becomes ControlError (code = the HTTP status, or None), so the rollout always reaches a terminal status.
Programming errors are NOT caught. Identity / shape checks of the acknowledgements: check_ack()."""
import json
import time

from .transport import TransportError, request_json


class ControlError(Exception):
    def __init__(self, code, body):
        super().__init__(f"control {code}: {str(body)[:300]}")
        self.code, self.body = code, body


class Control:
    def __init__(self, base_url, timeout=60):
        self.base, self.timeout = base_url.rstrip("/"), timeout

    def _call(self, method, path, body=None, timeout=None):
        t = self.timeout if timeout is None else min(self.timeout, timeout)
        if t <= 0:
            raise ControlError(None, "deadline exhausted before the control call")
        try:
            out = request_json(method, self.base + path, time.monotonic() + t, body)
        except TransportError as e:
            detail = e.detail
            if e.kind == "http":
                try:
                    detail = json.loads(e.body)
                except ValueError:
                    detail = e.body[:300]
            raise ControlError(e.status, detail if e.kind == "http" else f"{e.kind}: {detail}") from e
        if not isinstance(out, dict):
            raise ControlError(None, f"acknowledgement is not a JSON object: {str(out)[:100]}")
        return out

    def state(self, timeout=None):
        return self._call("GET", "/state", timeout=timeout)

    def begin(self, rollout_id, seed=None, timeout=None):
        body = {"rollout_id": rollout_id}
        if seed is not None:
            body["seed"] = seed                 # customer support: the tools' id generator seed
        return self._call("POST", "/begin", body, timeout)

    def end(self, rollout_id, task_id, assertion_set_hash, reads=None, queries=None, timeout=None):
        """banking: reads = [{tool, args}]; customer support: queries = [SELECT, ...]."""
        body = {"rollout_id": rollout_id, "task_id": task_id, "assertion_set_hash": assertion_set_hash}
        body.update({k: v for k, v in (("reads", reads), ("queries", queries)) if v is not None})
        return self._call("POST", "/end", body, timeout)

    def release(self, rollout_id, snapshot_id, timeout=None):
        return self._call("POST", "/release", {"rollout_id": rollout_id, "snapshot_id": snapshot_id}, timeout)


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def check_ack(kind, ack, want):
    """None if an acknowledgement has the required shape and EXACT identity, else the reason.
    kind: begin | end | release; want: {rollout_id, release, pod_uid, fixture_version, fixture_hash, ...extra}."""
    state = {"begin": "reserved", "end": "verifying", "release": "idle"}[kind]
    if not isinstance(ack, dict) or ack.get("ok") is not True or ack.get("state") != state:
        return f"{kind} acknowledgement not ok / not {state}: {str(ack)[:200]}"
    for k, v in want.items():
        if ack.get(k) != v:
            return f"{kind} acknowledgement {k} {ack.get(k)!r} != {v!r}"
    if kind == "end":
        if not isinstance(ack.get("snapshot_id"), str) or not ack["snapshot_id"]:
            return "end acknowledgement without a snapshot id"
        if not isinstance(ack.get("results"), list) or not all(isinstance(r, dict) for r in ack["results"]):
            return "end acknowledgement results are not a list of objects"
    if kind in ("end", "release") and not (_count(ack.get("tool_calls")) and _count(ack.get("refused_calls"))):
        return f"{kind} acknowledgement counters missing or not nonnegative integers"
    return None
