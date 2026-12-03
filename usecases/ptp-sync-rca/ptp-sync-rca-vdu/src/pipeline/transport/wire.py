# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The message shape the two halves agree on, and the one place it is decoded.

A message is a kind and a document. That is all the transport needs to know — it never
looks inside — and it is what lets the same three lines of dispatch serve an HTTP post,
a local hand-off in a test, and a file replayed out of a spool an hour later.

Decoding lives here rather than in the receiver because it is the trust boundary: the
bytes arriving from a base station are untrusted input, and turning them into a
contract object is exactly where a mismatch must be caught and named.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Tuple

from ..contracts import (SCHEMA_VERSION, EvidenceBundle, Observation, Report,
                         from_dict, to_dict)

OBSERVATION = "observation"
BUNDLE = "bundle"
REPORT = "report"
DETAIL = "detail"

_TYPES = {OBSERVATION: Observation, BUNDLE: EvidenceBundle, REPORT: Report}

#: Documents sharing this prefix are readable by this code. A change after the dot adds
#: fields and is tolerated (``from_dict`` ignores what it does not know); a change before
#: it means a field changed meaning, and interpreting those is worse than refusing.
COMPATIBLE_PREFIX = SCHEMA_VERSION.split(".")[0]


class WireError(ValueError):
    """A message that will not be accepted, with the reason a sender can act on."""


def compatible(version: str) -> bool:
    """Whether documents stamped ``version`` are readable here. Empty is not."""
    return bool(version) and version.split(".")[0] == COMPATIBLE_PREFIX


def message(kind: str, doc: Any) -> Dict[str, Any]:
    if kind == DETAIL:
        raise WireError("details are passed with detail_message(), not a document")
    if kind not in _TYPES:
        raise WireError(f"unknown kind {kind!r}")
    return {"kind": kind, "schema_version": SCHEMA_VERSION, "doc": to_dict(doc)}


def detail_message(incident_id: str, ref: str, text: str) -> Dict[str, Any]:
    """A tool's full output, sent only when somebody asked for it by ref."""
    return {"kind": DETAIL, "schema_version": SCHEMA_VERSION,
            "incident_id": incident_id, "ref": ref, "text": text}


def decode(raw: Mapping[str, Any]) -> Tuple[str, Any]:
    """A message into ``(kind, document)``, or ``WireError``.

    Details decode to the raw mapping: they are text with a name, not a document, and
    inventing a dataclass for them would put a second definition of the same thing in
    the contract.
    """
    kind = str(raw.get("kind", ""))
    version = str(raw.get("schema_version") or "")
    # No version is not "any version": every message this code builds carries one, so a
    # message without it was built by something that does not know the contract.
    if not compatible(version):
        raise WireError(f"schema {version or '(none)'} is not readable by "
                        f"{SCHEMA_VERSION}")
    if kind == DETAIL:
        if not raw.get("incident_id") or not raw.get("ref"):
            raise WireError("a detail message needs incident_id and ref")
        return kind, dict(raw)
    cls = _TYPES.get(kind)
    if cls is None:
        raise WireError(f"unknown kind {kind!r}")
    body = raw.get("doc")
    if not isinstance(body, Mapping):
        raise WireError(f"{kind} message has no document")
    try:
        return kind, from_dict(cls, body)
    # AttributeError: a nested value of the wrong type (``"scope": []`` where an object
    # belongs) fails inside from_dict on ``.items()``. It is the sender's mistake as much
    # as a missing key, so it is refused (422) too. Uncaught, it dropped the connection,
    # and the shipper retried the same invalid record for ever.
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise WireError(f"{kind} did not fit the contract: {exc}") from exc


def loads(text: str) -> Tuple[str, Any]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WireError(f"not JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise WireError("a message must be an object")
    return decode(raw)
