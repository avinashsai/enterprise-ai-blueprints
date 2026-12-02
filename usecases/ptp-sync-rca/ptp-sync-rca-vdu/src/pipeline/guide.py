# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The reader's guide: everything that is the same in every record, written once.

Two agents read these records, both served on CPU, and prefill dominates their cost.
Any sentence that appears in every payload is a sentence paid for on every incident by
every reader — so the sentences live here, are shipped once in a system prompt, and
the payloads carry measurements.

The guide is GENERATED from the same constants the pipeline runs on: severities from
the enum, rules from the registry, abstention codes from the code that emits them. It
cannot drift, and that is the point. A hand-written guide is a second definition of
the schema that stops being true the first time a rule is renamed, and nobody notices
because the model keeps answering confidently.

``guide_sha()`` is carried in every record's attestation. A reader whose system prompt
hashes differently is reading a document it was not briefed on and should say so
rather than interpret fields by position.
"""
from __future__ import annotations

import hashlib

from .contracts import (SCHEMA_VERSION, AbstentionCode, EvidenceStatus, Provenance,
                        Severity, schema_hash)
from .detect import vocab
from .detect.rules import RULES

_SEVERITY_MEANING = {
    Severity.INFO: "nothing is out of limits; used on a closing record",
    Severity.WARNING: "a measurement moved, but nothing the profile forbids",
    Severity.MAJOR: "a limit the profile states is being broken",
    Severity.CRITICAL: "the station is not delivering time, or cannot be shown to be",
}

_ABSTENTION_MEANING = {
    AbstentionCode.NO_SAMPLES:
        "the daemon logged, but nothing gradeable. Do not read this as good offsets.",
    AbstentionCode.NO_ANNOUNCE_DATA:
        "nothing about the master reached this log in the window. The log cannot tell "
        "a silent master from a deaf receiver; only a capture on the station can.",
    AbstentionCode.NEVER_LOCKED:
        "no post-lock statistics exist, so every budget figure is absent rather than "
        "met.",
    AbstentionCode.BASELINE_TOO_SHORT:
        "the window holds fewer settled samples than the rule needs. A pass here "
        "means 'not asked', not 'fine'.",
    AbstentionCode.SIGNAL_NOT_IN_PROFILE:
        "site data the profile does not state, so the rule that needs it did not run. "
        "This is a configuration gap, not a station fault.",
    AbstentionCode.UNRECOGNISED_FORMAT:
        "the ingest did not understand most of the input. Treat every other field as "
        "suspect and say so in the report.",
    AbstentionCode.DPLL_FEED_SILENT:
        "the feed of the station's DPLL changes stopped writing. The clock tree under the "
        "daemons is unwatched since then; that is not the same as healthy.",
}

_STATUS_MEANING = {
    EvidenceStatus.OK: "the tool ran and returned something",
    EvidenceStatus.EMPTY: "the tool ran and there was nothing to return — a "
                          "measurement, not a failure",
    EvidenceStatus.DENIED: "the request was refused: not on the allowlist, or outside "
                           "the incident's scope",
    EvidenceStatus.TIMEOUT: "the tool exceeded its own time bound and was stopped",
    EvidenceStatus.ERROR: "the tool failed; nothing was measured",
    EvidenceStatus.NOT_RUN: "never attempted, so the evidence is missing rather than "
                            "negative",
}

_PROVENANCE_MEANING = {
    Provenance.OBSERVED: "the detector measured it on this station, from the daemon's "
                         "own log",
    Provenance.MEASURED: "a tool measured it on this station, after the incident was "
                         "detected",
    Provenance.RETRIEVED: "a knowledge-base document says it, about some other "
                          "station",
    Provenance.INFERRED: "the analyst concluded it; nothing was measured",
}


def guide_text() -> str:
    """The legend, in the imperative and without history.

    Every sentence here is prefill on two CPU-served models for every record, and the
    same body carries the record itself: at a 32 KiB gateway the legend is the part of the
    request that decides how much of the evidence and of the knowledge base fits. So each
    rule is said once, as an instruction, and the incident that taught it lives in the
    tests and the commit history rather than in the prompt.
    """
    out = [
        "# Reading a station record",
        "",
        f"schema {SCHEMA_VERSION}  ·  contract hash {schema_hash()}",
        "",
        "A record measures one incident on one base station. A deterministic detector wrote",
        "it: it states what was measured and what could not be, and leaves the cause open on",
        "purpose. Documents only accumulate — the detector's `Observation`, zero or more",
        "`EvidenceBundle`s from read-only tools run on the station, then the `Report`. A",
        "missing field was not measured or was trimmed; never read it as measured and fine.",
        "",
        "## Time",
        "",
        "- Every timestamp is monotonic seconds since boot: the clock the daemons stamp their",
        "  logs with, and the one `dmesg` prints by default. The log has no date;",
        "  `timebase.wall_offset_s` gives one, and without it any date is fiction. Stamps from",
        "  different `boot_id`s are not comparable.",
        "- `onset_mono_s` is the earliest onset the incident has held. A finding's own onset",
        "  is its `since_mono_s`; cite that when writing about one symptom.",
        "- `after_onset_s` is that instant on the incident's clock: `0.0` is what began the",
        "  incident, `285.0` started 285 s later and is not why it began, and a negative value",
        "  dates from before the incident was dated (the last moment a rule saw it working).",
        "",
        "## Severity",
        "",
    ]
    for severity, meaning in _SEVERITY_MEANING.items():
        out.append(f"- `{severity.value}` — {meaning}")
    out += [
        "",
        "Severity says how far the station is from its profile, never why. A cause is not a",
        "severity: a kernel fault the servo absorbed is a finding about the kernel on a",
        "healthy station.",
        "",
        "## Findings",
        "",
        "Each finding names the rule that produced it, so its grade can be audited and",
        "disputed; `fields` holds measured values only. Every rule leaves a question open —",
        "the last column — which the record does not repeat: read it here for each rule the",
        "record reports, live or `cleared`.",
        "",
        "| rule | measures | up to | leaves open |",
        "| --- | --- | --- | --- |",
    ]
    for spec in sorted(RULES, key=lambda s: s.id):
        out.append(f"| `{spec.id}` | {spec.measures} | {spec.max_severity.value} "
                   f"| {spec.question} |")
    out += [
        "",
        "## Servos: every daemon's clock",
        "",
        "- `servos` has one line per daemon that logged, whether a rule fired on it or not.",
        "  A daemon with no finding is not thereby fine.",
        "- Each `role` holds a different PAIR of clocks together, and linuxptp names the",
        "  clock it FOLLOWS: `ptp4l: master offset` is the NIC's clock (PHC) away from the",
        "  master; `phc2sys: CLOCK_REALTIME phc offset` is the system clock away from the PHC.",
        "  A large `system_clock` offset says the OS clock left the PHC and nothing about the",
        "  PHC or the master — those are on the `network_servo` line beside it.",
        "- One daemon far out of budget beside one that is not is the strongest locator a",
        "  station log gives. Which clock moved is read from the lines together.",
        "- `samples` is how many of the daemon's newest post-lock samples the figures cover —",
        "  the slice a budget finding grades. `samples: 0` on a daemon that logged means",
        "  nothing gradeable, not small offsets.",
        "- `cadence`: `seen` periodic lines of the `due` the profile's interval owes. ONE",
        "  daemon behind is that daemon; ALL behind in the same seconds is the host they",
        "  share. `longest_silence_s` is a real gap, not clipped to the window;",
        "  `silence_ended_mono_s` is absent while it lasts; `silence_spans_restart` means a",
        "  restart marker falls inside it. `lines` counts everything written — compare it",
        "  with `wrote`, not with `due`.",
        "- `notices` tallies the named non-sample lines. `waiting_for_source` in the hundreds",
        "  is the daemon's own account of what it is missing.",
        "",
        "## Abstentions",
        "",
        "An abstention is a measurement: something could not be graded, and the code says",
        "why. Often the most actionable part of a record.",
        "",
    ]
    for code, meaning in _ABSTENTION_MEANING.items():
        out.append(f"- `{code.value}` — {meaning}")
    out += [
        "",
        "`standing: true` marks a gap in how this station logs (a daemon printing rms",
        "summaries only), present on every record: the grade is missing, not the fault.",
        "",
        "## Questions",
        "",
        "`questions` (often empty) states a disagreement the detector can see on THIS",
        "station, with its measurement inside the sentence: the name, the figure, and when",
        "it was first printed on the incident's clock — before the onset means it was there",
        "while the station was healthy, after means it is news of this incident. A question",
        "built on a log line carries that line's ref in brackets, so it is citable. If the",
        "disagreement would explain the measurements, it is a CAUSE: put it in `causes` as a",
        "hypothesis at the confidence it has earned, not in the checks for somebody else.",
        "",
        "## Evidence ledger",
        "",
        "`evidence` holds the daemons' own lines, each with a `ref`; findings point at them",
        "through `evidence_refs`. A ref with no line means the ledger was trimmed.",
        "",
        "## What the daemons wrote",
        "",
        "`wrote` counts line SHAPES (numbers and device names replaced) in this window against",
        "the same daemon's own past. Nothing in it is graded, and it is where an anomaly no",
        "rule reads shows up — read it for what the findings do not explain.",
        "`versus_baseline`:",
        "",
        "- `new` — this daemon never wrote it before, with enough history "
        f"({int(vocab.NEW_BASELINE_MIN_S)} s or more) for that to be news",
        "- `unseen_before` — never written before, but `baseline_span_s` is too short to call",
        "  it news",
        f"- `faster` / `slower` — at least {vocab.RATE_SHIFT_FACTOR:g}× off its own rate. Read "
        "`times_baseline`:",
        "  ×5 and ×800 are both `faster`. Do not divide the rates yourself.",
        "- `stopped` — the baseline says it was due in this window and none came",
        "- `steady` — as usual; the reference the rest is read against",
        "",
        "`with_lines` folds shapes written under one timestamp (linuxptp prints one delay",
        f"calculation as seven lines; up to {vocab.FOLD_MAX_NAMED} are named with their "
        "counts): one event, not",
        "corroboration. Volume or novelty alone is not evidence — a restart makes many shapes",
        "new at once. `example` is a verbatim, quotable line (the first copy when every copy",
        "is in the window, else the newest, at `last_mono_s`); `shape` is this pipeline's",
        "pattern and is not quotable. On a closed record the entries are the most departed",
        "sighting while the incident ran. `counts.shapes_tracked` is how many shapes exist.",
        "",
        "## Evidence bundles",
        "",
        "Each tool result carries its status:",
        "",
    ]
    for status, meaning in _STATUS_MEANING.items():
        out.append(f"- `{status.value}` — {meaning}")
    out += [
        "",
        "`incident_open_at_capture: false` means the tool measured a station that had",
        "already recovered: it describes a different moment and cannot clear the incident.",
        "A DPLL input said to be fed by this station's own PHC is DOWNSTREAM of the PTP",
        "servo: it moves when the PHC does. Its loss, a phase move on it, or the holdover",
        "that follows is a consequence of a timing fault, never its cause on its own — name",
        "it a cause only if it is measured BEFORE the PTP findings began, by more than the",
        "few seconds the daemons print after the fact, while the daemons were running. One",
        "lost while the daemons were silent or restarting is part of that restart, whichever",
        "line came first (`s_from_restart` on `dpll_lock_changed`).",
        "`reused_from_seq: N` means the call was not made again for this record: nothing",
        "asking for it is new since record N and that answer is still fresh, so it is",
        "record N's measurement, taken at its own `started_mono_s`.",
        "No command line is ever included; the tool name and validated arguments are the",
        "audit trail.",
        "",
        "## Citations",
        "",
    ]
    for kind, meaning in _PROVENANCE_MEANING.items():
        out.append(f"- `{kind.value}` — {meaning}")
    out += [
        "",
        "Never present a `retrieved` statement as a measurement of this station. A cause",
        "whose only support is a knowledge-base document is a hypothesis.",
        "",
        "## Trimmed records",
        "",
        "A record rendered for a prompt may be smaller than the stored one; its `_view` block",
        "names every dropped path and the budget that forced it. Counts, `still_true` and",
        "statuses are never dropped. Ask for a dropped path if you need it.",
    ]
    return "\n".join(out) + "\n"


def guide_sha() -> str:
    return hashlib.sha256(guide_text().encode("utf-8")).hexdigest()[:12]
