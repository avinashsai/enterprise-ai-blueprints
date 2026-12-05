# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Client for the banking blueprint's DevUI (the agent-framework-devui version pinned in its requirements).

One conversation per rollout; every turn is POST /v1/responses (stream=true) on that conversation.
A turn is COMPLETE only when its stream carries a terminal "response.completed" event. EOF without it, an HTTP error,
a "response.failed" / "response.incomplete" / "error" event or a timeout is NOT completion (the caller recovers the
slot). The tool trace comes from the stream: function calls (output_item.added + arguments, or the final
response output) joined with "response.function_result.complete" by call_id.

Deadline: every call takes an ABSOLUTE time.monotonic() deadline, enforced by agent_optimizer.transport over the
whole request (headers, every byte of the stream, an error body); at the deadline the request is cancelled (socket
shut down, worker joined). A timed out turn is "timeout" (infra): the slot is recovered (restarted, identity
checked again), never reused as is.

Message text: the DevUI mapper puts the function calls first, then one message item per assistant
message in first seen order, each with its output_text / refusal parts. The turn's "message" is the LAST message
item with its parts joined by " " in order (MAF Message.text joins text contents with " "; a refusal is a text
content in MAF), or None when the turn produced no message item."""
import json
import time

from .transport import TransportError, request, request_json

TERMINAL_OK = "response.completed"
TERMINAL_BAD = ("response.failed", "response.incomplete", "error")


class TurnError(Exception):
    """The turn did not reach a successful terminal event (kind: http | stream | timeout | failed)."""

    def __init__(self, kind, detail, partial=None):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail, self.partial = kind, detail, partial or {}


def turn_error(e, partial=None):
    """TransportError -> TurnError (timeout | http | stream)."""
    kind = {"timeout": "timeout", "http": "http"}.get(e.kind, "stream")
    detail = f"{e.status} {e.body[:300]!r}" if e.kind == "http" else str(e.detail)
    return TurnError(kind, detail, partial)


def message_text(item):
    parts = []
    for p in item.get("content") or []:
        if p.get("type") == "output_text":
            parts.append(p.get("text") or "")
        elif p.get("type") == "refusal":
            parts.append(p.get("refusal") or "")
    return " ".join(parts)


class DevUI:
    def __init__(self, base_url, token, timeout=900):
        self.base, self.token, self.timeout = base_url.rstrip("/"), token, timeout

    def _hdr(self):
        return {"Authorization": f"Bearer {self.token}"}

    def _json(self, method, path, body, deadline):
        try:
            return request_json(method, self.base + path, deadline or time.monotonic() + 60, body, self._hdr())
        except TransportError as e:
            raise turn_error(e) from e

    def entity_id(self, name="banking-assistant", deadline=None):
        ents = self._json("GET", "/v1/entities", None, deadline)["entities"]
        ids = [e["id"] for e in ents if e.get("name") == name and e.get("type") == "agent"]
        if len(ids) != 1:
            raise RuntimeError(f"DevUI entities {[(e.get('name'), e.get('type')) for e in ents]}: need one agent {name!r}")
        return ids[0]

    def new_conversation(self, entity_id, deadline=None):
        return self._json("POST", "/v1/conversations", {"metadata": {"entity_id": entity_id}}, deadline)["id"]

    def turn(self, entity_id, conversation_id, text, deadline=None):
        """-> {"calls": [{call_id, name, arguments, output}], "message": text | None, "answer", "ended_with_text",
        "response_id", "events", "seconds"}. deadline: absolute time.monotonic() value (default now + timeout)."""
        t0 = time.monotonic()
        deadline = deadline or t0 + self.timeout
        body = {"model": entity_id, "input": text, "stream": True, "conversation": conversation_id,
                "metadata": {"entity_id": entity_id}}
        st = {"calls": {}, "results": {}, "final": None, "events": 0, "done": False}
        try:
            request("POST", self.base + "/v1/responses", deadline, body, self._hdr(), on_line=lambda ln: self._event(ln, st))
        except TransportError as e:
            raise turn_error(e, {"calls": list(st["calls"].values())}) from e
        except TurnError as e:
            e.partial.setdefault("calls", list(st["calls"].values()))
            raise
        except ValueError as e:                 # a malformed SSE data line
            raise TurnError("stream", f"{type(e).__name__}: {e}", {"calls": list(st["calls"].values())}) from e
        final, calls = st["final"], st["calls"]
        if final is None:
            raise TurnError("stream", "the stream ended without response.completed", {"calls": list(calls.values())})
        out = final.get("output") or []
        # the terminal response's output is authoritative for the calls' arguments and the message text
        for item in out:
            if item.get("type") == "function_call":
                c = calls.setdefault(item["call_id"], {"call_id": item["call_id"], "name": item.get("name")})
                c["arguments"] = item.get("arguments") or c.get("arguments") or ""
        for c in calls.values():
            c["output"] = st["results"].get(c["call_id"])
        msgs = [it for it in out if it.get("type") == "message" and it.get("role", "assistant") == "assistant"]
        message = message_text(msgs[-1]) if msgs else None
        return {"calls": list(calls.values()), "message": message, "answer": message or "",
                "ended_with_text": bool(out) and out[-1].get("type") == "message",
                "response_id": final.get("id"), "events": st["events"], "seconds": round(time.monotonic() - t0, 3)}

    @staticmethod
    def _event(raw, st):
        if st["done"]:
            return
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            return
        data = line[5:].strip()
        if data == "[DONE]":
            st["done"] = True
            return
        ev = json.loads(data)
        st["events"] += 1
        kind = ev.get("type")
        calls = st["calls"]
        if kind == "response.output_item.added" and (ev.get("item") or {}).get("type") == "function_call":
            it = ev["item"]
            calls[it["call_id"]] = {"call_id": it["call_id"], "name": it.get("name"), "arguments": it.get("arguments") or ""}
        elif kind == "response.function_call_arguments.delta":
            cid = ev.get("call_id") or ev.get("item_id")
            if cid in calls:
                calls[cid]["arguments"] += ev.get("delta") or ""
        elif kind == "response.function_result.complete":
            st["results"][ev.get("call_id")] = ev.get("output")
        elif kind == TERMINAL_OK:
            st["final"] = ev.get("response") or {}
        elif kind in TERMINAL_BAD:
            raise TurnError("failed", json.dumps(ev)[:500], {"calls": list(calls.values())})
