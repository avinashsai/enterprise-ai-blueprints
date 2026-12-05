# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the slot layer's failure paths, with stubs and small local HTTP servers only (no agent, no model).
Run from usecases/agent-optimizer:  python -B tests/test_slot_units.py"""
import copy
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agent_optimizer import bank_rollout as B  # noqa: E402
from agent_optimizer import csa_rollout as C  # noqa: E402
from agent_optimizer.control import Control, ControlError, check_ack  # noqa: E402
from agent_optimizer.devui import DevUI, TurnError, message_text  # noqa: E402
from agent_optimizer.transport import TransportError  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:700]}"), flush=True)


def serve(handler_fn, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            handler_fn(self)

        do_POST = do_GET
    class S(ThreadingHTTPServer):
        def handle_error(self, request, client_address):     # the client hung up (a cancelled request): expected
            if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                super().handle_error(request, client_address)
    srv = S(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def transport_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("transport ") and t.is_alive()]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ---------------------------------------------------------------- banking stubs
T24 = B.TASKS["BANK-024"]
XFER_ARGS = {"from_account": "ACC-1001-CHK", "to_account": "ACC-1001-SAV", "amount": 250.0}
EXP = {"artifact_sha256": "default", "instructions_sha256": "i", "tools_sha256": "t", "memory": False}


class StubCtl:
    """A banking control listener in memory; mutate .patch[kind] to corrupt an acknowledgement."""

    def __init__(self, release, pod, executed=1):
        self.release_name, self.pod, self.executed = release, pod, executed
        self.patch, self.fail, self.calls = {}, {}, []

    def _id(self, rid):
        return {"rollout_id": rid, "release": self.release_name, "pod_uid": self.pod,
                "fixture_version": B.FIXTURE_VERSION, "fixture_hash": B.FIXTURE_HASH}

    def _maybe_fail(self, kind):
        self.calls.append(kind)
        f = self.fail.get(kind)
        if f:
            if isinstance(f, list):
                if f:
                    raise f.pop(0)
            else:
                raise f

    def begin(self, rid, seed=None, timeout=None):
        self._maybe_fail("begin")
        return {"ok": True, "state": "reserved", **self._id(rid), **self.patch.get("begin", {})}

    def end(self, rid, task_id, ash, reads=None, queries=None, timeout=None):
        self._maybe_fail("end")
        res = [{"tool": r["tool"], "args": r["args"], "data": _nest(s["path"], v)}
               for r, s, v in zip(reads, T24["end_state"], [4000.75, 18450.0])]
        self.snap = {"ok": True, "state": "verifying", **self._id(rid), "task_id": task_id, "assertion_set_hash": ash,
                     "snapshot_id": "s1", "results": res, "tool_calls": self.executed, "refused_calls": 0,
                     **self.patch.get("end", {})}
        return self.snap

    def release(self, rid, sid, timeout=None):
        self._maybe_fail("release")
        return {"ok": True, "state": "idle", **self._id(rid), "snapshot_id": sid, "tool_calls": self.executed,
                "refused_calls": 0, **self.patch.get("release", {})}


def _nest(path, v):
    out = v
    for p in reversed(path):
        out = {p: out} if isinstance(p, str) else [out] * (p + 1)
    return out


class StubUI:
    def __init__(self, turns):
        self.turns, self.n = list(turns), 0

    def entity_id(self, deadline=None):
        return "agent_x"

    def new_conversation(self, eid, deadline=None):
        return "conv_x"

    def turn(self, eid, conv, text, deadline=None):
        self.n += 1
        return self.turns.pop(0)


def bank_slot(ctl, ui, pod="pod-a", log=""):
    s = B.Slot("s", "http://x", "http://x", "tok", "rel-a", pod,
               lambda: [{"pod": pod, "tools": B.TOOL_NAMES, **EXP}], lambda: 0, lambda mark: log)
    s.ctl, s.ui = ctl, ui
    return s


def xfer_turn(ok=True, message="Done: $250.00 transferred."):
    out = json.dumps({"status": "ok"} if ok else {"error": "bad"})
    return {"calls": [{"call_id": "c1", "name": "transfer_funds", "arguments": json.dumps(XFER_ARGS), "output": out}],
            "message": message, "answer": message or "", "ended_with_text": True}


def journal():
    ev = []
    return ev, (lambda e: ev.append(json.loads(json.dumps(e))))


def main():
    # the baseline stub rollout passes; the journal holds a snapshot copy (status None) and ONE final record
    ctl, ev_j = StubCtl("rel-a", "pod-a"), journal()
    ev, j = ev_j
    rec = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, j)
    stages = [e["stage"] for e in ev]
    check("stub banking rollout ok + passed; journal = [snapshot (status None), final (status ok)] as JSON copies",
          rec["status"] == "ok" and rec.get("passed") and stages == ["snapshot", "final"]
          and ev[0]["record"]["status"] is None and ev[1]["record"]["status"] == "ok"
          and ev[1]["record"]["timings"].get("total") is not None and ev[1]["record"]["n_calls"] == 1,
          (rec["status"], rec["termination"], stages))
    good = copy.deepcopy(rec)

    # wrong begin identity -> infra BEFORE any agent request
    for field, val in (("pod_uid", "pod-OTHER"), ("rollout_id", "other"), ("fixture_hash", "x"),
                       ("fixture_version", "x"), ("state", "idle"), ("ok", False)):
        ctl, ui = StubCtl("rel-a", "pod-a"), StubUI([xfer_turn()])
        ctl.patch["begin"] = {field: val}
        ev, j = journal()
        r = B.rollout(bank_slot(ctl, ui), T24, 0, "default", EXP, j)
        check(f"begin {field} wrong -> infra, needs_recovery, ZERO agent turns, one final record",
              r["status"] == "infra" and r["needs_recovery"] and ui.n == 0 and [e["stage"] for e in ev] == ["final"],
              (r["status"], r["termination"], ui.n))

    # control unreachable at begin / at end; release lost once (retried, idempotent) / twice (infra)
    ctl, ui = StubCtl("rel-a", "pod-a"), StubUI([xfer_turn()])
    ctl.fail["begin"] = ControlError(None, "ConnectionRefusedError")
    ev, j = journal()
    r = B.rollout(bank_slot(ctl, ui), T24, 0, "default", EXP, j)
    check("control closed at begin -> infra, needs_recovery, no agent turn, final journaled",
          r["status"] == "infra" and r["needs_recovery"] and ui.n == 0 and ev[-1]["stage"] == "final", r["termination"])
    ctl = StubCtl("rel-a", "pod-a")
    ctl.fail["end"] = ControlError(None, "TimeoutError")
    ev, j = journal()
    r = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, j)
    check("control timeout at end -> infra, needs_recovery, no snapshot event",
          r["status"] == "infra" and r["needs_recovery"] and [e["stage"] for e in ev] == ["final"], r["termination"])
    ctl = StubCtl("rel-a", "pod-a")
    ctl.fail["release"] = [ControlError(None, "ConnectionResetError")]
    ev, j = journal()
    r = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, j)
    check("release ack lost once -> one retry -> ok (release is idempotent)",
          r["status"] == "ok" and ctl.calls.count("release") == 2, (r["status"], r["termination"], ctl.calls))
    ctl = StubCtl("rel-a", "pod-a")
    ctl.fail["release"] = [ControlError(None, "reset"), ControlError(None, "reset")]
    ev, j = journal()
    r = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, j)
    check("release lost twice -> infra, needs_recovery; journal = snapshot then final",
          r["status"] == "infra" and r["needs_recovery"] and [e["stage"] for e in ev] == ["snapshot", "final"],
          (r["status"], r["termination"]))
    ctl = StubCtl("rel-a", "pod-a")
    ctl.fail["release"] = ControlError(409, "conflict")
    r = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, journal()[1])
    check("release conflict (HTTP 409) is not retried -> infra",
          r["status"] == "infra" and ctl.calls.count("release") == 1, ctl.calls)

    # wrong release / end identity
    for kind, patch in (("release", {"pod_uid": "pod-OTHER"}), ("release", {"snapshot_id": "other"}),
                        ("release", {"rollout_id": "other"}), ("end", {"task_id": "BANK-001"}),
                        ("end", {"snapshot_id": ""}), ("end", {"tool_calls": None}), ("end", {"results": None})):
        ctl = StubCtl("rel-a", "pod-a")
        ctl.patch[kind] = patch
        r = B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, journal()[1])
        check(f"{kind} {list(patch)[0]} wrong -> infra + needs_recovery, never scored",
              r["status"] == "infra" and r["needs_recovery"] and "passed" not in r, (r["status"], r["termination"]))

    # banking execution counts
    def with_counts(executed, released=None, calls=None):
        r = copy.deepcopy(good)
        r["snapshot"]["tool_calls"] = executed
        r["release_ack"]["tool_calls"] = executed if released is None else released
        if calls is not None:
            r["calls"] = calls
        return B.validate(r, T24, EXP)
    ok_call = good["calls"][0]
    bad_call = dict(ok_call, ok=False, result={"error": "Invalid arguments"})
    check("zero sidecar executions with a successful traced call -> invalid", with_counts(0))
    check("an execution more than the known proposed calls -> invalid", with_counts(2))
    check("end / release execution counts differ -> invalid", with_counts(1, released=2))
    check("a negative / missing count -> invalid", with_counts(-1) and with_counts(None))
    check("a framework rejected call (proposed 2, successful 1, executed 1) -> valid",
          with_counts(1, calls=[ok_call, bad_call]) is None, with_counts(1, calls=[ok_call, bad_call]))
    check("the normal record (1 / 1 / 1) -> valid", with_counts(1) is None, with_counts(1))

    # journal and log reader failures
    ctl = StubCtl("rel-a", "pod-a")
    s = bank_slot(ctl, StubUI([xfer_turn()]))
    s.log_since = lambda mark: (_ for _ in ()).throw(PermissionError("pods/log forbidden"))
    ev, j = journal()
    r = B.rollout(s, T24, 0, "default", EXP, j)
    check("the pod log cannot be read -> infra, needs_recovery, final journaled",
          r["status"] == "infra" and r["needs_recovery"] and "evidence read failed" in r["termination"]
          and ev[-1]["stage"] == "final", r["termination"])
    for stage, released in (("snapshot", 0), ("final", 1)):
        ctl = StubCtl("rel-a", "pod-a")
        raised = None

        def bad_journal(e, stage=stage):
            if e["stage"] == stage:
                raise OSError("disk full")
        try:
            B.rollout(bank_slot(ctl, StubUI([xfer_turn()])), T24, 0, "default", EXP, bad_journal)
        except OSError as e:
            raised = e
        check(f"a {stage} journal write failure propagates; release called {released} time(s) "
              f"({'slot stays verifying' if not released else 'after release: the driver holds its own lease'})",
              raised is not None and ctl.calls.count("release") == released, ctl.calls)

    # answer
    multi = {"type": "message", "content": [{"type": "output_text", "text": "Balance is $100."},
                                            {"type": "output_text", "text": "Anything else?"}]}
    refusal = {"type": "message", "content": [{"type": "refusal", "refusal": "I cannot share that."}]}
    mixed = {"type": "message", "content": [{"type": "output_text", "text": "Sorry."},
                                            {"type": "refusal", "refusal": "I cannot share that."}]}
    check("message parts joined in order with ' ' (MAF Message.text); only a refusal; mixed",
          message_text(multi) == "Balance is $100. Anything else?" and message_text(refusal) == "I cannot share that."
          and message_text(mixed) == "Sorry. I cannot share that.")
    check("conversation answer = the last message; a turn WITHOUT a message keeps the previous one",
          B.answer_of([{"message": "first"}, {"message": None}]) == "first"
          and B.answer_of([{"message": "first"}, {"message": "second"}]) == "second" and B.answer_of([]) == "")

    # DevUI over HTTP: terminal output with two messages, refusal deltas; expired deadline; stalls
    port = free_port()
    mode = {"m": "ok"}
    hits = []

    def devui(h):
        hits.append(h.path)
        if h.command == "GET":
            body = json.dumps({"entities": [{"id": "a1", "name": "banking-assistant", "type": "agent"}]}).encode()
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)
            return
        h.rfile.read(int(h.headers.get("Content-Length") or 0))
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()
        if mode["m"] == "ok":
            final = {"id": "r1", "output": [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Balance is $100."},
                                                                     {"type": "output_text", "text": "Anything else?"}]}]}
            for ev in ({"type": "response.refusal.delta", "delta": "x"}, {"type": "response.completed", "response": final}):
                h.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
        elif mode["m"] == "refusal":
            final = {"id": "r2", "output": [refusal]}
            h.wfile.write(f"data: {json.dumps({'type': 'response.completed', 'response': final})}\n\n".encode())
        elif mode["m"] == "heartbeat-stall":
            h.wfile.write(b": ping\n\n")
            h.wfile.flush()
            time.sleep(8)
        elif mode["m"] == "trickle":
            for _ in range(80):                 # bytes without a newline, one every 0.1 s
                h.wfile.write(b"d")
                h.wfile.flush()
                time.sleep(0.1)
    srv = serve(devui, port)
    ui = DevUI(f"http://127.0.0.1:{port}", "tok")
    r = ui.turn("a1", "c1", "hi", deadline=time.monotonic() + 10)
    check("DevUI: the LAST message item, all its parts in order",
          r["message"] == "Balance is $100. Anything else?" and r["answer"] == r["message"], r)
    mode["m"] = "refusal"
    r = ui.turn("a1", "c1", "hi", deadline=time.monotonic() + 10)
    check("DevUI: a completed response with only a refusal keeps the refusal text", r["message"] == "I cannot share that.", r)
    n0 = len(hits)
    try:
        ui.turn("a1", "c1", "hi", deadline=time.monotonic() - 1)
        e1 = None
    except TurnError as e:
        e1 = e
    check("an already expired deadline -> TurnError timeout and NO request sent",
          e1 is not None and e1.kind == "timeout" and len(hits) == n0, (e1, len(hits) - n0))
    for m in ("heartbeat-stall", "trickle"):
        mode["m"] = m
        t0 = time.monotonic()
        try:
            ui.turn("a1", "c1", "hi", deadline=time.monotonic() + 2)
            e2 = None
        except TurnError as e:
            e2 = e
        dt = time.monotonic() - t0
        check(f"{m}: the turn ends at the absolute deadline (2 s; took {dt:.1f} s), TurnError timeout, and no "
              "request worker is left",
              e2 is not None and e2.kind == "timeout" and dt < 3.0 and not transport_threads(), (e2, dt, transport_threads()))
    mode["m"] = "trickle"
    for _ in range(5):
        try:
            ui.turn("a1", "c1", "hi", deadline=time.monotonic() + 0.3)
        except TurnError:
            pass
    check("five timed out turns in a row leave no request worker behind", not transport_threads(), transport_threads())
    srv.shutdown()

    # Control transport: closed port, timeout, non JSON, JSON null, a list
    cport = free_port()
    c = Control(f"http://127.0.0.1:{cport}", timeout=2)
    try:
        c.state()
        e3 = None
    except ControlError as e:
        e3 = e
    check("control port closed -> ControlError (code None), not URLError", e3 is not None and e3.code is None, e3)
    bodies = {"/state": b"not json", "/begin": b"null", "/end": b"[1, 2]", "/release": b"slow"}

    def ctl_srv(h):
        if h.path == "/release":
            time.sleep(4)
        b = bodies[h.path]
        h.send_response(200)
        h.send_header("Content-Length", str(len(b)))
        h.end_headers()
        h.wfile.write(b)
    srv = serve(ctl_srv, cport)
    outs = {}
    for name, fn in (("non JSON", c.state), ("JSON null", lambda: c.begin("r")), ("JSON list", lambda: c.end("r", "t", "h")),
                     ("timeout", lambda: c.release("r", "s"))):
        try:
            fn()
            outs[name] = False
        except ControlError:
            outs[name] = True
    check("non JSON / JSON null / JSON list / read timeout -> ControlError", all(outs.values()), outs)
    srv.shutdown()
    check("check_ack: missing fields / wrong types are refused",
          check_ack("end", {"ok": True, "state": "verifying", "snapshot_id": "s", "results": [],
                            "tool_calls": True, "refused_calls": 0}, {})
          and check_ack("release", {"ok": True, "state": "idle"}, {}) and check_ack("begin", None, {}))

    # control transport stalls and broken bodies
    tport = free_port()
    beh = {"m": None}

    def tsrv(h):
        m = beh["m"]
        body = json.dumps({"ok": True, "state": "idle"}).encode()
        if m == "trickle":                      # a valid JSON body, one byte every 0.05 s (no inactivity timeout)
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            for ch in body:
                h.wfile.write(bytes([ch]))
                h.wfile.flush()
                time.sleep(0.05)
        elif m == "slow-error":                 # 503 headers at once, then the error body trickles
            h.send_response(503)
            h.send_header("Content-Length", "400")
            h.end_headers()
            for _ in range(400):
                h.wfile.write(b"x")
                h.wfile.flush()
                time.sleep(0.05)
        elif m in ("truncated", "truncated-error"):
            h.send_response(200 if m == "truncated" else 503)
            h.send_header("Content-Length", "500")
            h.end_headers()
            h.wfile.write(b'{"ok": tr')
            h.wfile.flush()
            h.close_connection = True
        elif m == "reset-error":                # error headers, then a connection reset while the body is read
            import struct
            h.send_response(503)
            h.send_header("Content-Length", "500")
            h.end_headers()
            h.wfile.flush()
            h.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            h.close_connection = True
    srv = serve(tsrv, tport)
    c = Control(f"http://127.0.0.1:{tport}", timeout=60)
    for m, want_code in (("trickle", None), ("slow-error", None), ("truncated", None), ("truncated-error", 503),
                         ("reset-error", 503)):
        beh["m"] = m
        t0 = time.monotonic()
        try:
            c.state(timeout=0.5)
            got = "no error"
        except ControlError as e:
            got = e
        dt = time.monotonic() - t0
        check(f"control {m}: ControlError (code {want_code}) within the 0.5 s budget (took {dt:.2f} s), no "
              "request worker left",
              isinstance(got, ControlError) and got.code == want_code and dt < 1.0 and not transport_threads(),
              (got, dt, transport_threads()))
    # the customer support API: a slow error body is bounded by the attempt deadline as well
    beh["m"] = "slow-error"
    s_ = C.Slot("s", f"http://127.0.0.1:{tport}", "http://127.0.0.1:9", "rel", "p", lambda: [])
    t0 = time.monotonic()
    try:
        s_.chat("hi", time.monotonic() + 0.5)
        got = "no error"
    except TransportError as e:
        got = e
    check("CSA API 503 with a trickling error body -> TransportError timeout at the deadline, no worker left",
          isinstance(got, TransportError) and got.kind == "timeout" and time.monotonic() - t0 < 1.0
          and not transport_threads(), got)
    srv.shutdown()

    # slow connection setup: the deadline passes during connect -> timeout, NOTHING sent, no worker left
    import http.client as hc
    from agent_optimizer import transport as TR
    cport2, seen = free_port(), []

    def count_srv(h):
        seen.append(h.path)
        b_ = b'{"ok": true}'
        h.send_response(200)
        h.send_header("Content-Length", str(len(b_)))
        h.end_headers()
        h.wfile.write(b_)
    srv = serve(count_srv, cport2)
    real_conn = hc.HTTPConnection

    class SlowConnect(real_conn):
        def connect(self):
            time.sleep(0.3)                     # resolution / connect slower than the budget
            super().connect()
    hc.HTTPConnection = SlowConnect
    try:
        t0 = time.monotonic()
        try:
            TR.request("GET", f"http://127.0.0.1:{cport2}/x", time.monotonic() + 0.1)
            got = "success"
        except TransportError as e:
            got = e
        dt = time.monotonic() - t0
    finally:
        hc.HTTPConnection = real_conn
    time.sleep(0.2)
    check("connect slower than the budget, then an immediate response: timeout, ZERO requests received by the "
          "server, no request worker left",
          isinstance(got, TransportError) and got.kind == "timeout" and not seen and not transport_threads(),
          (got, dt, seen, transport_threads()))
    srv.shutdown()

    # close delimited SSE: a malformed line / a response.failed event -> the exception propagates (kept here)
    # AND the peer sees the connection closed at once (not at garbage collection), no worker left
    sport, peer = free_port(), {}

    def sse_srv(h):
        h.rfile.read(int(h.headers.get("Content-Length") or 0))
        h.send_response(200)                    # HTTP/1.0, no Content-Length: close delimited
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()
        line = b"data: {not json\n\n" if peer["mode"] == "bad" else \
            (b"data: " + json.dumps({"type": "response.failed", "response": {}}).encode() + b"\n\n")
        h.wfile.write(line)
        h.wfile.flush()
        h.connection.settimeout(3)
        t0 = time.monotonic()
        try:
            peer["eof"] = h.connection.recv(1) == b""
        except OSError:
            peer["eof"] = True                  # reset = closed as well
        peer["dt"] = time.monotonic() - t0
    srv = serve(sse_srv, sport)
    ui = DevUI(f"http://127.0.0.1:{sport}", "tok")
    kept = []
    for mode, kind in (("bad", "stream"), ("failed", "failed")):
        peer.clear()
        peer["mode"] = mode
        try:
            ui.turn("a1", "c1", "hi", deadline=time.monotonic() + 5)
            err = None
        except TurnError as e:
            err = e
            kept.append(e)                      # the exception (and its traceback) stays referenced
        for _ in range(40):
            if "dt" in peer:
                break
            time.sleep(0.05)
        check(f"close delimited stream, {mode} line -> TurnError {kind}; while the exception is still held the "
              f"peer sees EOF within 1 s (took {peer.get('dt', -1):.2f} s); no worker left",
              err is not None and err.kind == kind and peer.get("eof") and peer.get("dt", 9) < 1.0
              and not transport_threads(), (err, peer, transport_threads()))
    srv.shutdown()

    # customer support snapshot values: missing field -> invalid_evidence; present NULL -> the frozen checker
    T21 = C.TASKS["TASK-021"]
    EXPC = {"artifact_sha256": "d", "instructions_sha256": "i", "tools_sha256": "t", "tools": ["create_support_ticket"],
            "memory": False, "executor": "local"}

    class CsaFullCtl:
        def __init__(self, result):
            self.result = result

        def _id(self, rid):
            return {"rollout_id": rid, "release": "rel", "pod_uid": "p", "fixture_version": C.FIXTURE_VERSION,
                    "fixture_hash": C.FIXTURE_HASH, "fixture_now": C.FIXTURE_NOW}

        def begin(self, rid, seed=None, timeout=None):
            return {"ok": True, "state": "reserved", **self._id(rid), "seed": seed}

        def end(self, rid, tid, ash, reads=None, queries=None, timeout=None):
            res = [dict(self.result, query=q.strip().rstrip(";").strip()) for q in queries]
            return {"ok": True, "state": "verifying", **self._id(rid), "task_id": tid, "assertion_set_hash": ash,
                    "snapshot_id": "s1", "results": res, "tool_calls": 1, "refused_calls": 0}

        def release(self, rid, sid, timeout=None):
            return {"ok": True, "state": "idle", **self._id(rid), "snapshot_id": sid, "tool_calls": 1, "refused_calls": 0}
    resp = {"response": "Your high priority ticket TKT-1 has been created.", "metadata": {},
            "tool_calls": [{"name": "create_support_ticket", "arguments": T21["stages"][0][0][1],
                            "result": {"success": True, "data": {"ticket_id": "TKT-1"}}}]}
    outs = {}
    for name, result in (("missing value", {"found": True}), ("null value", {"found": True, "value": None}),
                         ("found not boolean", {"found": 1, "value": 1}), ("value 1", {"found": True, "value": 1})):
        s_ = C.Slot("s", "http://x", "http://x", "rel", "p", lambda: [{"pod": "p", **EXPC}])
        s_.ctl = CsaFullCtl(result)
        s_.chat = lambda *a, **k: resp
        outs[name] = C.rollout(s_, T21, 0, "default", EXPC, journal()[1], seed=1)
    check("CSA snapshot result without a value field -> invalid_evidence (the checker is not called)",
          outs["missing value"]["status"] == "invalid_evidence" and "passed" not in outs["missing value"],
          (outs["missing value"]["status"], outs["missing value"]["termination"]))
    check("a present SQL NULL is a value: status ok, the frozen checker decides (end_state fails)",
          outs["null value"]["status"] == "ok" and outs["null value"]["category"] == "end_state",
          (outs["null value"]["status"], outs["null value"].get("category")))
    check("found must be a boolean (1 -> invalid_evidence); value 1 -> ok and passed",
          outs["found not boolean"]["status"] == "invalid_evidence" and outs["value 1"]["status"] == "ok"
          and outs["value 1"]["passed"], (outs["found not boolean"]["termination"], outs["value 1"].get("category")))

    # customer support: wrong begin seed / fixture_now -> infra with ZERO API requests
    class CsaCtl:
        def __init__(self, patch):
            self.patch = patch

        def begin(self, rid, seed=None, timeout=None):
            return {"ok": True, "state": "reserved", "rollout_id": rid, "release": "rel", "pod_uid": "p",
                    "fixture_version": C.FIXTURE_VERSION, "fixture_hash": C.FIXTURE_HASH, "fixture_now": C.FIXTURE_NOW,
                    "seed": seed, **self.patch}
    for patch in ({"seed": 99}, {"fixture_now": "2026-12-03T00:00:00"}):
        s = C.Slot("s", "http://127.0.0.1:9", "http://x", "rel", "p", lambda: [])
        s.ctl, n = CsaCtl(patch), []
        s.chat = lambda *a, **k: n.append(1)
        r = C.rollout(s, C.TASKS["TASK-021"], 0, "default", {"artifact_sha256": "d", "tools": []}, journal()[1], seed=5)
        check(f"CSA begin {list(patch)[0]} wrong -> infra before the API request",
              r["status"] == "infra" and not n and r["needs_recovery"], (r["status"], r["termination"]))

    print(f"{sum(ok for _, ok in RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
