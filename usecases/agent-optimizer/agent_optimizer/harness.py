# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Search candidates <-> harness artifacts (agent-optimizer-harness/1), one validation layer.

A search candidate is the flat text form the reflector edits:
  banking-assistant       {"instructions": str, "tool_docs": str}
  customer-support-agent  {"policy": str, "tool_docs": str}
tool_docs is text: "tool_name: description" lines (a JSON object is accepted too); unknown names are ignored and
counted. normalize() also accepts the versioned artifact. A malformed candidate raises CandidateError (a candidate
failure in the search: score 0 with the reason as feedback; never infra).
The default = the blueprint's own text and no tool override: it runs with HARNESS_PATH unset (artifact None, hash
"default"). Otherwise the artifact holds only the fields that differ from the default; its hash is the sha256 of
its canonical JSON, the same hash the blueprint's loader attests."""
import hashlib
import json
import re

SCHEMA = "agent-optimizer-harness/1"
TEXT_FIELD = {"banking-assistant": "instructions", "customer-support-agent": "policy"}
NO_OVERRIDES = "(no overrides yet)"
_LINE = re.compile(r"\s*[-*]?\s*`?([A-Za-z_]\w*)`?\s*:\s*(.+)")


class CandidateError(ValueError):
    pass


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _strip_fence(text):
    t = re.sub(r"^\s*```\w*\s*|\s*```\s*$", "", (text or "").strip())
    return re.sub(r"^\s*tool_docs\s*:\s*\n", "", t)


class Harness:
    def __init__(self, blueprint, default_text, tool_names):
        self.bp, self.field = blueprint, TEXT_FIELD[blueprint]
        self.default_text, self.tools = default_text, set(tool_names)

    def seed_candidate(self):
        return {self.field: self.default_text, "tool_docs": NO_OVERRIDES}

    def parse_tool_docs(self, text):
        """-> ({name: description}, number of entries for unknown tools)."""
        out, unknown = {}, 0
        t = _strip_fence(text)
        if t.startswith("{"):
            try:
                for k, v in json.loads(t).items():
                    if k in self.tools and isinstance(v, str) and v.strip():
                        out[k] = v.strip()
                    else:
                        unknown += 1
                return out, unknown
            except (ValueError, AttributeError):
                pass
        for line in t.splitlines():
            m = _LINE.match(line)
            if m:
                if m.group(1) in self.tools:
                    out[m.group(1)] = m.group(2).strip()
                else:
                    unknown += 1
        return out, unknown

    def unparsed(self, text):
        """Non empty tool_docs lines that are not "tool_name: text" for a known tool (a JSON object counts as parsed)."""
        if not isinstance(text, str):
            return 0
        t = _strip_fence(text)
        if t.startswith("{") or t in ("", NO_OVERRIDES):
            return 0
        return sum(1 for ln in t.splitlines()
                   if ln.strip() and not ((m := _LINE.match(ln)) and m.group(1) in self.tools))

    def _docs(self, docs, where):
        if not isinstance(docs, dict):
            raise CandidateError(f"{where}: tool_docs must be a map of tool names to descriptions")
        for k, v in docs.items():
            if k not in self.tools:
                raise CandidateError(f"{where}: tool_docs names an unknown tool {k!r}")
            if not isinstance(v, str) or not v.strip():
                raise CandidateError(f"{where}: tool_docs[{k!r}] must be a nonempty string")
        return {k: v.strip() for k, v in docs.items()}

    def normalize(self, obj):
        """-> {"text": str, "tool_docs": {name: description}, "ignored_tool_docs": int}. Raises CandidateError."""
        f = self.field
        if not isinstance(obj, dict):
            raise CandidateError("a candidate must be a JSON object")
        if "schema" in obj or "fields" in obj:
            if obj.get("schema") != SCHEMA or obj.get("blueprint") != self.bp:
                raise CandidateError(f"artifact: schema must be {SCHEMA!r} and blueprint {self.bp!r}")
            fl = obj.get("fields")
            if not isinstance(fl, dict) or not fl or set(fl) - {f, "tool_docs"}:
                raise CandidateError(f"artifact: fields must be a nonempty subset of ({f}, tool_docs)")
            if f in fl and (not isinstance(fl[f], str) or not fl[f].strip()):
                raise CandidateError(f"artifact: {f} must be a nonempty string")
            if "tool_docs" in fl and not fl["tool_docs"]:
                raise CandidateError("artifact: tool_docs must be a nonempty map")
            return {"text": fl.get(f, self.default_text), "tool_docs": self._docs(fl.get("tool_docs", {}), "artifact"),
                    "ignored_tool_docs": 0}
        if set(obj) - {f, "tool_docs"} or f not in obj:
            raise CandidateError(f"unsupported candidate (keys {sorted(obj)}); expected {f} [+ tool_docs]")
        text = obj[f]
        if not isinstance(text, str) or not text.strip():
            raise CandidateError(f"{f} must be a nonempty string")
        docs, ignored = obj.get("tool_docs", ""), 0
        if isinstance(docs, str):
            docs, ignored = self.parse_tool_docs(docs)
        elif docs is None:
            raise CandidateError("tool_docs must be a string or a map, not null")
        return {"text": text, "tool_docs": self._docs(docs, "candidate"), "ignored_tool_docs": ignored}

    def is_default(self, norm):
        return norm["text"].strip() == self.default_text.strip() and not norm["tool_docs"]

    def artifact(self, norm):
        """None for the default (HARNESS_PATH unset), else the artifact with the fields that differ."""
        fields = {}
        if norm["text"].strip() != self.default_text.strip():
            fields[self.field] = norm["text"]
        if norm["tool_docs"]:
            fields["tool_docs"] = dict(norm["tool_docs"])
        return {"schema": SCHEMA, "blueprint": self.bp, "fields": fields} if fields else None

    def sha(self, norm):
        art = self.artifact(norm)
        return "default" if art is None else sha256_json(art)

    def length(self, norm):
        """The selection tie break: characters of the canonical JSON of the normalized fields."""
        return len(json.dumps({"text": norm["text"], "tool_docs": norm["tool_docs"]}, sort_keys=True,
                              separators=(",", ":")))
