# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Scripted fake model server with an OpenAI compatible API for offline tests (no real model).

POST /v1/chat/completions: replies with the next scripted step ({"tool_calls": [[name, args], ...]} or
{"content": text}); after the script, a tool result gets "Done." and anything else a get_user call.
Supports stream=true (SSE chunks + [DONE]) and plain JSON. GET /v1/models lists the configured ids.
Usage (as a module): start(port, script) -> server; server.state.log holds every request."""
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    def __init__(self, script=None, models=("fake-4b", "reflection-lm"), refl_text="REFLECTED", text_tools=False):
        self.script, self.log, self.i, self.lock = list(script or []), [], 0, threading.Lock()
        self.models, self.refl_text = list(models), refl_text
        self.text_tools = text_tools       # True: the agent sends no "tools" (customer support: tool calls in the text)


def _step(st, req):
    with st.lock:
        st.log.append(req)
        if not req.get("tools") and not st.text_tools:
            return {"content": st.refl_text}
        if st.i < len(st.script):
            step = st.script[st.i]
            st.i += 1
            return step
        if st.text_tools or req["messages"][-1].get("role") == "tool":
            return {"content": "Done."}
        return {"tool_calls": [["get_user", {"user_id": "U1001"}]]}


def _message(step):
    msg = {"role": "assistant", "content": step.get("content")}
    if step.get("tool_calls"):
        msg["tool_calls"] = [{"id": f"call_{k}_{uuid.uuid4().hex[:6]}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}}
                             for k, (n, a) in enumerate(step["tool_calls"])]
    return msg


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._json(200, {"object": "list", "data": [{"id": m, "object": "model", "root": f"/models/{m}"}
                                                         for m in st.models]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msg = _message(_step(st, req))
            finish = "tool_calls" if msg.get("tool_calls") else "stop"
            if not req.get("stream"):
                return self._json(200, {"id": "c", "object": "chat.completion", "created": 0, "model": req.get("model"),
                                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = {"role": "assistant"}
            if msg.get("content"):
                delta["content"] = msg["content"]
            if msg.get("tool_calls"):
                delta["tool_calls"] = [dict(tc, index=k) for k, tc in enumerate(msg["tool_calls"])]
            for ch in ({"delta": delta, "finish_reason": None}, {"delta": {}, "finish_reason": finish}):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": req.get("model"),
                         "choices": [dict(ch, index=0)]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            usage = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": req.get("model"), "choices": [],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
    return H


def start(port, script=None, **kw):
    st = State(script, **kw)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    srv.state = st
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
