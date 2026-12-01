# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Fitting a record into a prompt, and saying exactly what that cost.

A stored record and a prompt are different objects with different budgets. The store
keeps everything; a prompt may be bounded — the evidence agent's brief by what a small
model on the station can read, the analyst's by a transport's body limit or its model's
context window. So rendering is a separate step from serializing, and it is allowed to
drop things — on two conditions.

*It names what it dropped.* Every rendered document carries a ``_view`` block listing
the field paths that were removed and the budget that forced it. An agent that reads a
trimmed record without knowing it is trimmed will report an absence as health.

*It drops by usefulness, not by position.* Each removable path carries a priority; the
renderer removes the lowest priority first and, among equals, the largest — so what
goes is the least useful biggest thing, recomputed against the real serialized size
rather than assumed by a fixed order. The consequence worth stating: the same record
rendered for two different readers loses different fields, because the reader that
picks tools needs the scope and the reader that writes the report needs the log lines.

Nothing in the trimmable set is a count, a flag or a status. Those are how absence is
distinguished from health, and they are not the renderer's to take.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from .contracts import dumps, to_dict

#: Bytes per token, measured on compact reduced JSON with the tokenizer of the model
#: this pipeline serves — not the ~4 a generic rule of thumb assumes. Compact JSON is
#: dense in punctuation, which tokenizes badly, so a byte budget derived from the
#: generic figure overshoots the context by about a third.
BYTES_PER_TOKEN = 2.8


def approx_tokens(text: str) -> int:
    """A stated approximation. Swap in a real tokenizer where one is available."""
    return int(len(text.encode("utf-8")) / BYTES_PER_TOKEN)


#: There is no cap here on the prompt of the agent that writes the report. There was —
#: ``PROMPT_CAP_TOKENS``, 2700 tokens and then 3500, for the record, its evidence, the
#: incident's history and the notes together — and it was a guess about prefill time that
#: the serving box never bore out: the capacity bench for that request shape served the
#: payload at a mean TTFT of 785 ms beside about 20 s of generation for the report
#: itself. What it cost was measurements, and on 2026-09-24 it cost most of them — see
#: ``_WHOLE`` in ``rca.analyst``, which is where a prompt is now made smaller, and only
#: when the transport or the model's window says it has to be.
#:
#: The views below still carry their own ``cap_bytes``. For the evidence agent's brief it
#: is the budget; for the analyst it is only the ladder — which field goes first when
#: something outside the pipeline says a prompt must be smaller.
#: The field paths in a record that are measurements OF THIS STATION, as opposed to the
#: accounting around them. Named here because one caller needs to rank them against
#: something outside the record: assembling a prompt, the analyst will take a knowledge-base
#: note out to put one of these back, and nothing else in a record earns that. A note is
#: precedent from another station; these are what this one did.
MEASURED_PATHS: Tuple[str, ...] = ("findings", "cleared", "servos", "questions",
                                   "evidence", "wrote", "abstentions")


@dataclass(frozen=True)
class Droppable:
    path: str        # dotted; "[]" marks a list to descend into
    priority: int    # lower goes first


@dataclass(frozen=True)
class Shrinkable:
    """A repeated text field the renderer shortens before it drops anything.

    A bundle over budget has an honest move available before it starts removing
    measurements: make each measurement shorter. Dropping ``items[].summary`` keeps the
    accounting and throws away the answers; shortening each one keeps every tool's first
    and most specific lines and states per item how much is missing. The floor is there
    so that shrinking cannot degenerate into a list of truncation notices.
    """

    path: str
    floor_bytes: int = 240


@dataclass(frozen=True)
class View:
    name: str
    cap_bytes: int
    droppables: Tuple[Droppable, ...]
    shrinkables: Tuple[Shrinkable, ...] = ()


def render(doc: Any, view: View) -> Dict[str, Any]:
    """Encode a document and trim it to the view's budget.

    Returns the dict that will be serialized, including its own ``_view`` receipt. If
    the budget cannot be met even after dropping everything droppable, the receipt
    says so with ``over_budget_bytes`` rather than silently shipping something too
    big: a prompt that overflows is the reader's problem, and it should arrive as a
    number somebody can act on.
    """
    data = to_dict(doc)
    shortened = [s.path for s in view.shrinkables if _shrink(data, s, view.cap_bytes)]
    dropped: List[str] = []
    order = sorted(view.droppables, key=lambda d: (d.priority, -_path_bytes(data, d.path)))
    for candidate in order:
        if len(dumps(data).encode("utf-8")) <= view.cap_bytes:
            break
        if _drop(data, candidate.path):
            dropped.append(candidate.path)

    size = len(dumps(data).encode("utf-8"))
    receipt: Dict[str, Any] = {"name": view.name, "bytes": size}
    if shortened:
        receipt["cap_bytes"] = view.cap_bytes
        receipt["shortened"] = shortened
    if dropped:
        receipt["cap_bytes"] = view.cap_bytes
        receipt["dropped"] = dropped
    if size > view.cap_bytes:
        receipt["over_budget_bytes"] = size - view.cap_bytes
    data["_view"] = receipt
    return data


def fit_text(text: str, cap_bytes: int, label: str = "text") -> str:
    """Truncate on a line boundary and say how much is missing.

    Tool output and knowledge-base excerpts are the two places where an unbounded
    string reaches a prompt. Cutting mid-line produces a fragment a model will happily
    misread; cutting silently produces a conclusion drawn from a third of the data.
    """
    raw = text.encode("utf-8")
    if len(raw) <= cap_bytes:
        return text
    kept: List[str] = []
    used = 0
    lines = text.splitlines()
    for line in lines:
        cost = len(line.encode("utf-8")) + 1
        if used + cost > cap_bytes - 80:
            break
        kept.append(line)
        used += cost
    if not kept and lines:
        # One line longer than the whole budget. On a line boundary that kept nothing, and
        # a measurement that arrives as the notice alone reads as a tool that said nothing
        # — so its head is kept, cut on a character, and marked as cut.
        head = lines[0].encode("utf-8")[:max(0, cap_bytes - 84)].decode("utf-8", "ignore")
        if head:
            kept.append(head + "…")
            used = len(head.encode("utf-8"))
    omitted = len(raw) - used
    kept.append(f"[{label} truncated: {omitted} of {len(raw)} bytes not shown]")
    return "\n".join(kept)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

#: For the stage that chooses tools. It needs the scope, the codes and the numbers;
#: the daemons' log lines and the recovered history are the analyst's material and are
#: the first things to go here.
#:
#: ``wrote`` is late, and its verbatim examples go one step ahead of it. The block is what
#: this stage picks tools FROM when the rules have named nothing it can act on — a shape
#: nobody has a rule for is precisely the case where the choice of tool cannot come from
#: the finding list — while the examples are its most expensive part per fact, and the
#: shape itself still says what was written.
#:
#: ``questions`` is nearly last, and was ninth of thirteen. It is the brief for exactly
#: this stage — the detector saying which unanswered thing a tool could settle — and it
#: costs 157 bytes on average, the cheapest naming of a target in the record. At its old
#: rank the 4096-byte budget dropped it from 23 of the 2026-09-11 sweep's 78 records, and
#: they were not spread evenly: 22 of the 23 were the two cases moved onto a port and a
#: domain the profile does not declare, whose only lead is the stray name this question
#: carries. Here it survives in six of them; the rest are records where `wrote` goes too.
EVIDENCE_VIEW = View("evidence", 4096, (
    Droppable("cleared", 10),
    Droppable("evidence[].process", 12),
    Droppable("evidence", 15),
    Droppable("limits", 20),
    Droppable("headline", 30),
    Droppable("scope.expected_rates", 35),
    Droppable("wrote[].with_lines", 42),
    Droppable("wrote[].example", 45),
    Droppable("findings[].evidence_refs", 55),
    Droppable("abstentions[].detail", 60),
    Droppable("questions", 62),
    Droppable("wrote", 65),
    Droppable("servos", 68),
    Droppable("findings[].fields", 70),
))

#: For the stage that writes the report. The log lines and the finding fields ARE the
#: report's material; what goes first is the machine scope it will never quote.
#:
#: ``cleared`` and ``scope.reported_config`` are late here, and were not. Both were
#: cheap to drop and both turned out to be the record: a CLOSED record's findings are
#: ALL in ``cleared`` — it is the account of the incident that just ended, and without it
#: the last record of a four-minute outage is a headline and a severity of "info" — and
#: ``reported_config`` is the daemon's own account of how it was configured, which is the
#: only thing a tool's measurement can be compared AGAINST. A domain mismatch is invisible
#: unless both halves of it are in the same prompt.
#:
#: ``wrote`` keeps its examples here, and both sit below the graded record. This reader
#: writes the cause, and for a fault no rule covers the daemon's own sentence is the cause
#: — it is quotable, it is dated, and it is the one thing in the record nobody else has
#: interpreted. It still yields to ``findings`` and ``cleared``: those are measurements
#: with a grade behind them, and a report that quotes prose while dropping the measurement
#: it was written beside has the two the wrong way round.
ANALYST_VIEW = View("analyst", 8192, (
    Droppable("scope.expected_rates", 10),
    Droppable("scope.pci_addresses", 12),
    Droppable("scope.processes", 15),
    Droppable("evidence[].process", 18),
    Droppable("abstentions[].detail", 40),
    Droppable("limits", 45),
    Droppable("evidence[].mono_s", 50),
    Droppable("scope.reported_config", 65),
    Droppable("wrote[].with_lines", 66),
    Droppable("wrote[].example", 68),
    Droppable("wrote", 75),
    #: Above the shape census, and it was below it. The ledger is what `evidence_refs`
    #: point AT: every finding cites it, and a record whose ledger went out has findings
    #: citing `e1` with no `e1` in the document — the guide tells the reader to treat that
    #: as a trimmed record, which is honest and still leaves the report quoting nothing.
    #: It was ranked to go first because the daemons' own sentences are the material of a
    #: report, and that argument holds for `wrote[].example`, above — but by the time this
    #: rung is reached the examples are already gone, so what it was yielding to was a
    #: census of line SHAPES, a pattern this pipeline formed and the guide forbids quoting.
    #: Measured on the 2026-09-11 store: every one of the 78 records cites every line it
    #: carries, the whole ledger is 544 bytes at the median against 1.5 KB for the census
    #: it now outranks, and it was going out of 43 of the 78 prompts.
    Droppable("evidence", 76),
    #: Above the ungraded material and below every graded number, and it was sixth of
    #: fourteen — under `limits`, under the timestamps on the evidence lines. A question is
    #: the one thing in a record that no other station's record would contain: it names a
    #: device the profile does not declare, or two daemons that broke in the same second,
    #: with its own measurement inside the sentence and for about 200 bytes. At its old rank
    #: the joint prompt pass dropped it from three of the six fixture prompts that a
    #: knowledge base and a bundle had to share, so the cheapest unique fact in the record
    #: was paying for the most expensive repeated one.
    Droppable("questions", 78),
    Droppable("cleared", 80),
    #: Above the closed tail and below the live findings' own numbers. Every daemon's clock
    #: in two lines is what makes ONE daemon's offsets mean anything — which of the two
    #: clocks moved is not answerable from the breaching daemon alone — so it outlives the
    #: account of the previous fault, and yields to the numbers this record fired on.
    Droppable("servos", 82),
    Droppable("findings[].fields", 85),
))

#: A bundle of tool results. The summaries are the whole point; the accounting around
#: them can go, and when the accounting is not enough the summaries are shortened before
#: any of them is removed — a bundle of eight measurements at their full length does not
#: fit in a prompt, and eight shortened measurements are worth more than four whole ones.
#:
#: ``items[].summary`` is deliberately NOT droppable, and that is the difference between
#: this list being the policy above and being a sentence about it. It used to sit last in
#: the ladder as a supposed last resort, and a last resort fires: on the 2026-09-11 store
#: it took every tool answer out of 61 of 117 bundle renderings, because six to eight
#: summaries held at a 320-byte floor cannot reach a cap near 2 KB no matter how much
#: accounting goes first, and the ladder's next rung was all of them at once. What
#: arrived was a bundle listing which tools ran, how long they took and that they
#: succeeded, with nothing they had found — the shape of an answer with no answer in it,
#: which reads as evidence and is not. A crowded bundle now goes over its own cap
#: instead, and says so in its receipt: the prompt's own allocator reads that number and
#: takes the room from somewhere, and a number somebody can act on is worth more than a
#: quietly emptied bundle.
BUNDLE_VIEW = View("bundle", 4096, (
    Droppable("items[].args", 20),
    Droppable("items[].raw_bytes", 25),
    Droppable("items[].redactions", 25),
    Droppable("items[].duration_s", 30),
    Droppable("items[].started_mono_s", 35),
    Droppable("counts", 40),
    Droppable("items[].reason", 60),
), (
    Shrinkable("items[].summary", 240),
))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _targets(node: Any, parts: Sequence[str]) -> Iterator[Tuple[dict, str]]:
    head, rest = parts[0], parts[1:]
    descend = head.endswith("[]")
    key = head[:-2] if descend else head
    if not isinstance(node, dict) or key not in node:
        return
    value = node[key]
    if not rest:
        yield node, key
        return
    children = value if descend and isinstance(value, list) else [value]
    for child in children:
        yield from _targets(child, rest)


def _sizeof(value: Any) -> int:
    """Serialized size of any node, not only of a whole document."""
    return len(json.dumps(value, separators=(",", ":")).encode("utf-8"))


def _path_bytes(data: dict, path: str) -> int:
    return sum(_sizeof(container[key]) + len(key) + 4
               for container, key in _targets(data, path.split(".")))


def _drop(data: dict, path: str) -> bool:
    hit = False
    for container, key in list(_targets(data, path.split("."))):
        container.pop(key, None)
        hit = True
    return hit


def _shrink(data: dict, spec: "Shrinkable", cap_bytes: int) -> bool:
    """Shorten every text at one path so the document fits, sharing the room equally.

    Equally, and not in proportion to what each one wrote. A tool whose answer is long
    because there was a lot to say has no more claim on the prompt than one whose answer
    is short, and proportional shares would let a single verbose measurement crowd out
    four others — which is the failure this whole path exists to avoid.

    Returns whether anything was actually shortened, so the receipt only claims it when
    it happened.
    """
    over = len(dumps(data).encode("utf-8")) - cap_bytes
    if over <= 0:
        return False
    spots = [(node, key) for node, key in _targets(data, spec.path.split("."))
             if isinstance(node.get(key), str)]
    if not spots:
        return False
    total = sum(len(node[key].encode("utf-8")) for node, key in spots)
    share = max((total - over) // len(spots), spec.floor_bytes)
    changed = False
    for node, key in spots:
        was = node[key]
        node[key] = fit_text(was, share, label=key)
        changed = changed or node[key] != was
    return changed
