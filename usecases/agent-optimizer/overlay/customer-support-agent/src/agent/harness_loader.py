# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Optional harness overrides (usecases/agent-optimizer).

HARNESS_PATH unset (the default): the agent's own prompt and tool descriptions, byte for byte.
HARNESS_PATH set: a JSON artifact
  {"schema": "agent-optimizer-harness/1", "blueprint": "customer-support-agent",
   "fields": {"policy": "...", "tool_docs": {"tool_name": "description", ...}}}
policy     replaces the role text and the "## Rules" section; the tool list, the tool calling format and the
           customer context stay FIXED (taken from SYSTEM_PROMPT_TEMPLATE), so an override cannot break tool calling.
tool_docs  description overrides by tool name; names and parameter schemas are never changed; unknown names are
           ignored and logged.
A malformed artifact raises when it is loaded (at API startup): the agent does not start.
Only schema / blueprint / fields are read; other top level keys (e.g. "source") are accepted and are part of the
artifact hash (artifact_sha256 = the whole JSON object).
"""

import hashlib
import json
import logging
import os

logger = logging.getLogger(__name__)

HARNESS_SCHEMA = "agent-optimizer-harness/1"
HARNESS_BLUEPRINT = "customer-support-agent"
HARNESS_FIELDS = ("policy", "tool_docs")
_CACHE = {}


def _sha256(obj):
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate(path, artifact):
    if not isinstance(artifact, dict) or artifact.get("schema") != HARNESS_SCHEMA:
        raise ValueError(f"harness {path}: schema must be {HARNESS_SCHEMA!r}")
    if artifact.get("blueprint") != HARNESS_BLUEPRINT:
        raise ValueError(f"harness {path}: blueprint must be {HARNESS_BLUEPRINT!r}")
    fields = artifact.get("fields")
    if not isinstance(fields, dict) or not fields or set(fields) - set(HARNESS_FIELDS):
        raise ValueError(f"harness {path}: fields must be a nonempty subset of {HARNESS_FIELDS}")
    # A configured field is validated by PRESENCE (an explicit null is rejected, never read as "not set").
    if "policy" in fields and (not isinstance(fields["policy"], str) or not fields["policy"].strip()):
        raise ValueError(f"harness {path}: policy must be a nonempty string")
    docs = fields.get("tool_docs")
    if "tool_docs" in fields and (not isinstance(docs, dict) or not docs or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in docs.items())):
        raise ValueError(f"harness {path}: tool_docs must be a nonempty map of tool names to nonempty strings")
    return {"policy": fields.get("policy"), "tool_docs": docs or {}, "sha256": _sha256(artifact)}


def load():
    """The validated harness, or None when HARNESS_PATH is unset."""
    path = os.getenv("HARNESS_PATH", "")
    if not path:
        return None
    if path not in _CACHE:
        with open(path, encoding="utf-8") as f:
            _CACHE[path] = _validate(path, json.load(f))
    return _CACHE[path]


def tool_overrides(known):
    h = load()
    if not h:
        return {}
    ignored = sorted(set(h["tool_docs"]) - set(known))
    if ignored:
        logger.warning("harness: tool_docs for unknown tools ignored: %s", ignored)
    return {k: v for k, v in h["tool_docs"].items() if k in known}


def render(template, policy, tools_text, customer_id, memory_context):
    """policy -> full prompt: the part before "## Rules" first, then the fixed tool list + calling format, then the
    rules, then the fixed customer context. Braces in the policy stay literal."""
    i_tools, i_rules, i_ctx = (template.index(h) for h in ("## Available Tools", "## Rules", "## Customer Context"))
    pol = policy.replace("{", "\x01").replace("}", "\x02")
    k = pol.find("## Rules")
    head, rules = (pol[:k], pol[k:]) if k >= 0 else (pol.strip() + "\n\n", "")
    tmpl = head + template[i_tools:i_rules] + rules + template[i_ctx:]
    vals = {"tools": tools_text, "customer_id": customer_id, "memory_context": memory_context}
    for ph in vals:
        tmpl = tmpl.replace("{" + ph + "}", f"\x00{ph}\x00")
    tmpl = tmpl.replace("{{", "{").replace("}}", "}")
    for ph, v in vals.items():
        tmpl = tmpl.replace(f"\x00{ph}\x00", v)
    return tmpl.replace("\x01", "{").replace("\x02", "}")


def attest():
    """Log the effective harness identity: the artifact hash, the effective system prompt (customer id placeholder,
    no memory) and the effective tool list text. Called at API startup, after the tools are registered."""
    from agent.prompt_builder import build_system_prompt, effective_tools_text
    from tools.registry import list_tools
    from config import MEMORY_ENABLED, TOOL_EXECUTOR
    h = load()
    att = {"pod": os.getenv("POD_UID") or os.getenv("HOSTNAME", ""),
           "artifact_sha256": h["sha256"] if h else "default",
           "instructions_sha256": _sha256(build_system_prompt("<customer_id>", "")),
           "tools_sha256": _sha256(effective_tools_text()),
           "tools": sorted(t["name"] for t in list_tools()),
           "memory": MEMORY_ENABLED, "executor": TOOL_EXECUTOR}   # the process's effective settings
    # stdout, not logging: the API configures no log handler (INFO would be dropped); the driver reads the pod log
    print("harness_attestation " + json.dumps(att, sort_keys=True), flush=True)
    return att
