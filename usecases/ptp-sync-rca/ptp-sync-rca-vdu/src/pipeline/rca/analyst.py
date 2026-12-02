# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reading a record and saying what probably happened — under validation.

The model is asked for one JSON object and everything it returns is checked against the
documents it was given. Not because a model is expected to lie, but because the failure
mode of a small model under a long prompt is confident recombination: it cites a
knowledge-base note as if it had measured this station, or it names an evidence ref that
does not exist. Both read as authoritative in a report and both are catchable here.

WHAT IS ENFORCED

- A citation must resolve to something in this incident: an evidence ref, a rule, a
  tool that ran, an abstention code, or a note that was actually retrieved. Anything
  else is dropped and counted.
- The KIND of a citation is derived from what it points at, not taken from the model. A
  note is ``retrieved`` no matter how the model labelled it. That single rule is what
  stops a precedent from being presented as a measurement.
- A cause with no surviving citation stays in the report with its confidence forced to
  ``unsupported``. Deleting it would hide that the analyst thought it; relabelling it is
  enough.
- A cause supported only by retrieved precedent or by the analyst's own inference is held
  at ``low``, and the report says in ``unresolved`` that it was held. A note that matches
  is a reason to look, not a reason to believe: it describes a different station on a
  different day, and cite-checking cannot catch it because the citation does resolve.
- The detector's severity is copied in unchanged. If the analyst's differs, that is a
  disagreement and the report says so in both numbers.

A reply that runs out before it names a cause is asked for once more, without constrained
decoding, and the report says it is a second answer. See ``ModelAnalyst._read``.

If the model cannot be reached the pipeline still produces a report — a transcription,
clearly labelled, with the measurements and the detector's own open questions. An
incident with no report is an incident nobody sees.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field, replace
from typing import (Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence,
                    Tuple)

from .. import clock
from ..contracts import (BLIND_STATUSES, CAUSE_ENDS, CAUSE_LAYERS, CONFIDENCE,
                         FRAME_UNKNOWN, Cause, Citation, Envelope, EvidenceBundle,
                         Finding, KbSearch, KbUse, Observation,
                         PriorCause, Provenance, Report, Severity, dumps,
                         on_the_same_clock, unusable)
from ..detect.rules import open_questions
from ..guide import guide_text
from ..llm import (BodyTooLarge, Chat, ChatError, ContextExceeded, Truncated,
                   extract_json, room_for_payload, wire_cost)
from ..render import (ANALYST_VIEW, BUNDLE_VIEW, BYTES_PER_TOKEN, MEASURED_PATHS, View,
                      render)
from .kb import KbDoc, KnowledgeBase, NoKb, describe, lookup, terms_for
from .mediator import MAX_LOOPBACK_CALLS, Request

ANALYST = "np-rca/1.0"

#: What ``analyst`` ends with when the model never answered and the report is a
#: transcription of the detector's measurements instead. It is a constant because the
#: scoreboards read it: a grade taken off transcriptions measures the fallback writer and
#: not the analysis, and comparing one such run with a run that reached the model reports
#: a change in the pipeline that is really a proxy in the way. Three runs were scored that
#: way on 2026-09-18 — every one of the 78 records had come back 403 — before the reports
#: were read and the ranking they produced turned out to be about nothing.
UNANSWERED = "(unavailable)"

#: How many tokens the report itself may take. Named rather than written at the call,
#: because it is part of the same request body as the prompt: what room the payload has
#: cannot be worked out without it.
#:
#: 2000 and not the 1200 it was: the reply now also reads every note it was given and
#: lists what no cause explains, and the summary is written LAST, after the reasoning it
#: summarises. The 63 answered reports on disk measured 500–700 tokens before either was
#: added, so 1200 was a limit the new shape would meet on a busy incident — and a reply cut
#: off there loses its summary first. A ceiling costs nothing a model does not use.
REPORT_TOKENS = 2000

#: How many times one prompt may be rebuilt smaller, for the transport's body limit or the
#: model's context window. Each pass measures what the assembly it just built cost and
#: asks for a cap that would have fitted, so the first retry is normally the last; the
#: count is a stop, not a schedule.
_WIRE_TRIES = 4

#: There is no cap on the analyst's prompt. There was one until 2026-09-24 —
#: ``PROMPT_CAP_TOKENS`` in ``render``, 3500 tokens for the record, its evidence, the
#: incident's history and the notes together — and rebuilding the 71 prompts of that day's
#: sweep showed what it bought: 68 of the records gave up a measured field of their own,
#: the detector's question to the analyst survived in 14 of 36, and every tool summary
#: arrived as its first line, so the line that named the load on a starved core reached
#: none of the prompts it would have changed. Whole, the same prompts run 26 KB at the
#: median and 39 KB at most — about 14 thousand tokens beside a system prompt of under 6
#: thousand, in a 32768-token window.
#:
#: So a prompt goes whole, and is made smaller only when something outside this stage says
#: it has to be: the transport's body limit, the model's context window, or an operator
#: who passes ``prompt_cap_tokens`` for a model whose window is small. This is the cap a
#: part is rendered at when nothing does: one no rendering reaches.
_WHOLE = 1 << 30

#: How much of the model's window a prompt rebuilt after a window refusal aims for. The
#: server counts tokens and this stage counts bytes, so the rebuild works from an exchange
#: rate the refusal only bounds — vLLM stops counting a prompt once it is past the window —
#: and a tenth is what that estimate may be wrong by before the next refusal corrects it.
_WINDOW_SLACK = 0.9

#: Ceilings on a report's own size. A model given a big budget writes a big report, and
#: a report nobody finishes reading is worse than a short one that names the next check.
MAX_CAUSES = 4
MAX_TIMELINE = 12
MAX_LIST = 6
MAX_SENTENCE = 400

#: How many notes one record retrieves, from every knowledge base together. The chain
#: interleaves its parts, so four is the best two of each of two.
KB_NOTES = 4

#: The most ONE note may cost in a prompt. Notes go whole: of the 256 the 71 records of
#: 2026-09-24 retrieved, the team's ran 1.4 KB at the median and 2.1 KB at most, and a PTP
#: knowledge-base case arrives as the gateway's chunk, 1.0 KB and 1.4 KB. Twice the longest
#: in use, so none of them is cut — the last cut that bit stopped inside the clause that
#: named the mechanism — and a note somebody writes at twenty times that length still
#: arrives as its head.
NOTE_BYTES = 4096

#: All of a record's notes together. It binds only a prompt that something outside this
#: stage has made smaller, and there precedent is paid last, out of what the measurements
#: leave: the notes describe OTHER stations. A note that does not fit is named in the
#: report as retrieved-and-dropped rather than listed among the notes the analyst was
#: given, because a note listed there that it never saw is a false claim about the
#: reasoning.
NOTES_BYTES = KB_NOTES * NOTE_BYTES

#: The least a note may be shortened to and still be one. Below about this a passage is a
#: title and a truncation notice, which costs prompt and teaches the model nothing — so a
#: budget this small buys fewer notes rather than smaller ones. Measured on the shipped
#: notes: 200 B stops mid-sentence inside the first claim, 400 B carries that claim whole
#: plus the first line of what to do about it, which is the least that changes a reading.
MIN_NOTE_BYTES = 400

#: Room the two documents give up so that ONE note can ride along: the shortest note
#: worth sending plus the id, title and quoting the serializer puts around it. Precedent
#: is paid last out of what is left, but not out of nothing — a retrieval nobody reads is
#: a knowledge base that may as well be switched off, and the first note is the one the
#: search ranked highest.
NOTE_RESERVE_BYTES = MIN_NOTE_BYTES + 200

#: How many notes the measurements leave room for, at most: one for each knowledge base
#: that answered. One reservation for the whole chain is what made the PTP knowledge base
#: invisible — measured over the 71 reports of 2026-09-21/22, a retrieved case reached the
#: model in 14 and was cited in none, because the chain puts the team's notes first and a
#: prompt with room for one note carried the team's note every time. Two, not more: the
#: third note is precedent bidding against a measurement of this station.
RESERVED_NOTES = 2

#: How far the parts may be squeezed when a prompt has to be smaller than the whole and the
#: notes are gone. A bundle at its floor still carries every tool, its status and the first
#: lines of every summary; a record at its floor still carries the grade, the findings and
#: their fields; the history at its floor still carries the event this incident began
#: with. Below these there is no point sending anything.
BUNDLE_FLOOR_BYTES = 1536
RECORD_FLOOR_BYTES = 2048
EARLIER_FLOOR_BYTES = 480

#: How finely the shared level is searched. A part's rendering moves in whole fields — a
#: dropped block, a shortened summary — so a level resolved to the byte keeps no more of
#: the prompt than one resolved to about fifty, and every step of the search is a whole
#: assembly of the payload.
LEVEL_GRAIN = 48

#: How much the notes' budget comes down per attempt at fitting them into a prompt. Wider
#: than a line of a note, so that every attempt asks for a different excerpt.
_NOTE_FIT_STEP = 64

_CONFIDENCE = CONFIDENCE

#: How many causes from earlier records of this incident ride along in the prompt. Two:
#: they are readings to test against this record, taken while the fault was measurable,
#: and every one more is one more sentence a small model can repeat instead of reading
#: the record in front of it. They go whole — a statement cut at 220 characters, as they
#: were, is a claim with its qualifier missing.
PRIOR_IN_PROMPT = 2

#: How many measurements may be re-taken because a cause this incident is still carrying
#: rests on them. Two, the same as the loopback: this is the evidence the earlier reading
#: was built on, not a second look at the incident.
REGROUND_LIMIT = 2

_TASK = """
## Your task

You are a timing engineer reading one record from one radio base station. A detector and
read-only tools on that station measured everything in it. Say what most likely happened,
in a form somebody can act on.

Evidence:
- Cite everything. A `ref` is an evidence ref of the record (`e1`), a rule id of a
  finding, an abstention code, a tool that ran, or a note id. What you cannot cite goes in
  `unresolved`, not in `causes`.
- `empty` is a measurement: "no kernel message named this interface" is a finding.
  `denied`, `not_run`, `error` and `timeout` measured NOTHING: never cite one, and never
  write what it would have shown — traffic, a domain, a master. Name the missing
  measurement in `unresolved` instead.
- A capture covers only its own seconds. Empty, it says nothing about an event that had
  already ended, nor on its own which end of the link went quiet; if a daemon printed a
  master offset or a tool saw a grandmaster during those seconds, the frames flowed and
  the capture missed them.
- A result with `incident_open_at_capture: false` cannot clear the incident.
- `scope.reported_config` is what a daemon printed about its OWN configuration. A
  measurement that contradicts it — a domain, a port, a master — is the most diagnostic
  fact in the record: state it in `summary` and cite both sides.
- A scheduler state is never a cause. `S` is where every healthy daemon waits for a
  packet; only `T`, `t`, `Z` or `X` means a process is not doing its job.

Time:
- The incident began at `onset_mono_s`. A finding that began minutes later is what the
  station did afterwards — on a station being repaired, often the repair. Find the
  earliest finding, in `earlier_in_this_incident` when the record no longer holds it, and
  say what changed THERE. Cite those findings by rule id.
- `state: closed` means the fault ENDED: `severity` is `info` because the station is well
  now, `peak_severity` is what it reached, and its findings are in `cleared`. Report what
  happened and why, not that it recovered.
- `causes_named_earlier` are hypotheses YOU formed from an earlier record of this
  incident: test them, do not repeat them. Which measurement in THIS record bears each
  out, and which argues against it? What this record has and that one did not (a tool
  run since, a number that moved) can overturn it; say so when it does. Keep one only
  if this record still supports it, state it from what is measured HERE, and cite it
  with strings copied from its `cite_again` — one per `ref`, never the field name or
  the record number. If you drop one, say which and why in `unresolved`.

Knowledge:
- `notes` are precedent from OTHER stations: ids starting `erag:` are cases retrieved
  from the PTP knowledge base, the others are the team's own notes. Read every one
  before you name a cause, and after your causes say in `knowledge` whether each
  describes this record's mechanism and which measurement here matches or contradicts
  it. `applies` is `yes` only when the measurements here show the note's mechanism, `no`
  when they show another or contradict it, `unclear` when nothing here decides it — and
  it says what `how` says. A note is judged against this station's measurements, never
  the other way round.
- A note can suggest a cause and a check; it is never evidence about this station. Cite
  a note in a cause beside the refs from this station that bear it out.

Causes:
- Name the thing that was DIFFERENT: a setting, a device, a daemon, a packet that did not
  arrive. "Misconfigured", "instability", "a transient failure", "a problem with X" name
  nothing. When the evidence does not reach a thing, say in `summary` how far it reaches.
- A restart, a daemon that stopped printing, or a service outside systemd is a
  mechanism: say what came back different or what the daemon could no longer do, or say
  that you do not know what restarted it.
- Each cause has `end`, one of {ends}, and `layer`, one of {layers}. `configuration`
  is an option in `scope.reported_config`: name that OPTION and how it disagrees with
  what was measured. `the host` is everything else on this machine — another process or
  service beside the daemons (even one enabled on purpose), its load, a device or driver;
  `the servo` is a daemon's own steering; `the wire` is what arrived or did not.
  `unknown`, or configuration without its option, is held at `{ceiling}`: answer from
  the evidence, not to raise the confidence.
- When the evidence allows more than one reading, give each, best first, and give every
  cause a `discriminator` — the one observation that would confirm or kill it, the most
  useful line in the report.
- Read the findings AND `wrote`: a fault no rule describes shows up first as a line or a
  measurement that no cause explains. Put each such fact, and each one that argues
  against your first cause, in `contradictions` with its ref.
- Say what you do not know in `unresolved`. Guessing to fill a field is worse.

Reply with JSON only, keys in this order — the summary last, once you have reasoned:

{{"timeline": ["1160.4 s: what happened, from the record"],
  "causes": [{{"statement": "...", "confidence": "high|medium|low",
              "end": "{ends}", "layer": "{layers}",
              "citations": [{{"ref": "e1", "note": "what it shows"}}],
              "discriminator": "the observation that would confirm or kill this"}}],
  "contradictions": ["e7: what it shows that no cause explains"],
  "knowledge": [{{"id": "a note id", "how": "what here matches or contradicts it",
                 "applies": "yes|no|unclear"}}],
  "checks_next": ["what a human should do next, most useful first"],
  "unresolved": ["what could not be determined and why"],
  "ask_for": [{{"tool": "...", "args": {{}}, "reason": "..."}}],
  "severity": "{severities}",
  "agrees_with_detector": true,
  "disagreement": "why, if you graded it differently",
  "summary": "two or three sentences, the answer first"}}

`ask_for` is at most {loopback} measurements from `tools_available` that would settle a
cause. Leave it empty when the evidence is enough.
""".strip()


class Analyst(Protocol):
    name: str

    def analyse(self, envelope: Envelope,
                seq: Optional[int] = None) -> Report:
        ...


@dataclass
class Material:
    """Exactly what an analyst was given, so a report can be reproduced."""

    observation: Observation
    bundles: List[EvidenceBundle]
    #: Everything the search returned, in its order, never pruned. What a given prompt
    #: could afford is ``shown``.
    notes: List[KbDoc]
    #: Findings of the same incident that the record can no longer show, each with the
    #: record it came from. The detector's window is 120 s and a fault outlives it; without
    #: these, an analyst reading a record from late in an incident is being asked to
    #: explain a fault whose beginning has scrolled off the page.
    earlier: Tuple[Tuple[int, Finding], ...] = ()
    #: What this incident was already diagnosed as, from earlier records of it. A closing
    #: record measures a station that has recovered, so an analyst given only that record
    #: is being asked to explain a fault with nothing in front of it — and it answers, as
    #: it should, about what it can see: the recovery. These are the readings taken while
    #: the fault was still there, to be confirmed or rejected rather than re-derived.
    prior: Tuple[PriorCause, ...] = ()
    #: The ids of the notes that actually reached a prompt that was SENT, in the order
    #: they first did. Recorded by the caller rather than by ``notes_within``, because
    #: fitting a prompt takes several attempts and the notes in a draft that was rebuilt
    #: smaller were never shown to anybody. There are two rounds with different budgets —
    #: the first carries the tool catalogue and can afford one short note, the second has
    #: that space back — so this is a union over the prompts, not the last one.
    shown: List[str] = field(default_factory=list)
    #: Why this record's prompt was assembled smaller than whole — the transport's body
    #: limit or the model's context window said so, not this stage. Carried into the
    #: report, because the alternative is what happened on 2026-09-21: a prompt over the
    #: gateway's limit is refused whole, the report becomes a transcription, and the
    #: scoreboard reads the fallback writer's words as the pipeline's answer. A report
    #: assembled smaller is a report worth reading; it should just say so.
    held_smaller: str = ""
    #: What the prompt that was answered left out, off the receipts inside it: the
    #: record's fields that went, the evidence bundles whose summaries were shortened, the
    #: earlier findings that did not fit. Empty for a whole prompt. Taken from the prompt
    #: SENT, because re-rendering the record afterwards at some view's cap — which is how
    #: the report used to say this — describes a prompt nobody sent.
    trimmed: Tuple[str, ...] = ()
    #: How every knowledge base answered the question this record asked, in chain order.
    #: The notes alone cannot tell "nothing matched" from "the corpus was unreachable".
    searches: Tuple[KbSearch, ...] = ()
    #: The text of each shown note as a prompt that was sent carried it — the longest,
    #: when two rounds carried it at two lengths — so the report can quote what the analyst
    #: read instead of what the knowledge base holds.
    excerpts: Dict[str, str] = field(default_factory=dict)

    @property
    def retrieved(self) -> Tuple[str, ...]:
        return tuple(note.doc_id for note in self.notes)

    @property
    def reserved_notes(self) -> int:
        """How many notes the measurements must leave room for: one per answering base."""
        return min(len({note.kb for note in self.notes}), RESERVED_NOTES)

    @property
    def measured(self) -> set:
        """The tools that produced a measurement, whatever they were asked to do.

        A refused or failed call is in the bundle and the model reads it — recording a
        refusal is the whole point of ``DENIED`` — but it measured nothing, so it is not
        something a statement about this station can rest on.

        The live failure this closes: a capture was denied for naming a port outside the
        incident, and the report went on to describe the PTP traffic that capture had
        supposedly seen, cited as ``measured``. The refusal was in the prompt, in the same
        item, sixty-six bytes long. A rule in the prompt already said a denied result means
        nothing is known; a rule the mechanism does not enforce is a suggestion.
        """
        return {item.tool for bundle in self.bundles for item in bundle.items
                if item.status not in BLIND_STATUSES}

    @property
    def refs(self) -> set:
        """Every ref a citation may legally point at."""
        allowed = {line.ref for line in self.observation.evidence}
        allowed |= {f.rule for f in self.observation.findings}
        allowed |= {f.rule for f in self.observation.cleared}
        allowed |= {f.rule for _, f in self.earlier}
        allowed |= {a.code.value for a in self.observation.abstentions}
        allowed |= self.measured
        # Only the notes a prompt actually carried: a citation of a note the model was
        # never shown is not a citation, it is the id of a document it inferred.
        allowed |= set(self.shown)
        return allowed

    def notes_within(self, budget_bytes: int = NOTES_BYTES) -> List[Dict[str, str]]:
        """The notes as the model sees them, inside one budget.

        The budget is passed in because the notes are the part of a prompt that yields:
        the record is the finding and the evidence is what was measured on the station,
        and precedent is what a report can be written without. An incident with eight
        measurements gets shorter notes rather than fewer measurements.

        Below ``MIN_NOTE_BYTES`` a note stops being a note, so a budget that cannot pay
        that for all of them leaves out the least relevant instead — the search returns
        them best first. What it does NOT do is forget them: this used to prune
        ``self.notes`` one-way, which meant a note squeezed out of the first prompt could
        not come back in the second even after the tool catalogue had freed 1.7 KB, and
        the report said no note had been retrieved at all when three had.
        """
        affordable = max(budget_bytes, 0) // MIN_NOTE_BYTES
        fitting = self.notes[:affordable]
        if not fitting:
            return []
        share = max(budget_bytes // len(fitting), MIN_NOTE_BYTES)
        return [{"id": note.doc_id, "title": note.title, "text": note.excerpt(share)}
                for note in fitting]

    def record_shown(self, notes: Sequence[Mapping[str, str]]) -> None:
        """Remember which notes a prompt about to be sent carries, and as what text."""
        for note in notes:
            doc_id = str(note.get("id", ""))
            if doc_id and doc_id not in self.shown:
                self.shown.append(doc_id)
            text = str(note.get("text", ""))
            if doc_id and len(text) > len(self.excerpts.get(doc_id, "")):
                self.excerpts[doc_id] = text


def material_for(envelope: Envelope, kb: KnowledgeBase,
                 seq: Optional[int] = None) -> Optional[Material]:
    """The record to analyse, its evidence, and the precedent it retrieves.

    A knowledge base filed by code is asked by the record's rules and codes; one that
    retrieves by meaning is also given the record described in words — its findings in
    the detector's own definitions and the daemon lines that were new or unusual — so the
    same question reaches it whichever fault produced the record, including one nobody has
    written a rule for.
    """
    observation = _pick(envelope, seq)
    if observation is None:
        return None
    bundles = list(envelope.bundles_about(observation))
    rules, codes, words = terms_for(observation)
    found = lookup(kb, rules, codes, words, limit=KB_NOTES, text=describe(observation))
    return Material(observation, bundles, list(found.docs),
                    earlier=envelope.earlier_findings(observation),
                    prior=envelope.earlier_causes(observation, PRIOR_IN_PROMPT),
                    searches=found.searches)


class TranscriptAnalyst:
    """No model: state what was measured, and refuse to interpret it.

    This is not a degraded report, it is a different document with a stated purpose. It
    proposes no cause at all — a deterministic component in this pipeline is not allowed
    to diagnose, and a table of guesses labelled "analysis" would be exactly that with a
    friendlier name.
    """

    name = "transcript (no model)"

    def analyse(self, envelope: Envelope, seq: Optional[int] = None) -> Report:
        observation = _pick(envelope, seq)
        if observation is None:
            raise ValueError("nothing to analyse: the envelope holds no observation")
        bundles = list(envelope.bundles_about(observation))
        # Worded by ``unusable`` rather than here: the report derives the same list
        # from the same bundles, and the two wordings became two bullets.
        missing = [unusable(item)
                   for bundle in bundles for item in bundle.items
                   if item.status in BLIND_STATUSES]
        return Report(
            incident_id=observation.incident_id,
            observation_seq=observation.record_seq,
            analyst=self.name,
            detector_severity=observation.severity,
            analyst_severity=observation.severity,
            summary=(f"{observation.headline}. No analyst model answered, so this is a "
                     f"transcription of the measurements and not a diagnosis."),
            generated_mono_s=_generated_at(observation),
            timeline=_timeline(observation, bundles)[:MAX_TIMELINE],
            checks_next=tuple(open_questions(observation)[:MAX_LIST]),
            unresolved=tuple([*(f"{a.code.value} ({a.subject}): {a.detail}".strip(": ")
                                for a in observation.abstentions), *missing][:MAX_LIST]))


class ModelAnalyst:
    """A model, its knowledge base, and one optional round of asking for more."""

    def __init__(self, chat: Chat, kb: Optional[KnowledgeBase] = None,
                 source: Optional[Any] = None,
                 loopback_limit: int = MAX_LOOPBACK_CALLS,
                 prompt_cap_tokens: Optional[int] = None) -> None:
        self.chat = chat
        self.kb = kb or NoKb()
        self.source = source
        self.loopback_limit = loopback_limit
        #: The most the record, its evidence, the history and the notes may cost together,
        #: when an operator says so — for a model with a small window, or to measure what a
        #: cap costs. ``None``, the default, is no cap: see ``_WHOLE``.
        self.prompt_cap_bytes = (None if prompt_cap_tokens is None
                                 else int(prompt_cap_tokens * BYTES_PER_TOKEN))
        self.name = f"{getattr(chat, 'name', 'model')} + kb:{self.kb.name}"
        self.fallback = TranscriptAnalyst()

    def analyse(self, envelope: Envelope, seq: Optional[int] = None) -> Report:
        material = material_for(envelope, self.kb, seq)
        if material is None:
            raise ValueError("nothing to analyse: the envelope holds no observation")

        for bundle in self._reground(material, envelope):
            material.bundles.append(bundle)
            envelope.bundles.append(bundle)

        try:
            reply = self._ask(material, may_ask_for=self.source is not None)
        except ChatError as exc:
            return self._transcribe(envelope, seq, f"the analyst model failed: {exc}",
                                    material)

        asked = [r for r in (Request.parse(raw) for raw in _list(reply.get("ask_for")))
                 if r][:self.loopback_limit]
        if asked and self.source is not None:
            bundle = self.source.run(material.observation.incident_id,
                                     [{"tool": r.tool, "args": dict(r.args),
                                       "reason": r.reason} for r in asked])
            material.bundles.append(bundle)
            envelope.bundles.append(bundle)
            try:
                # One more pass, with the answers in hand and no further asking. A
                # second round would be a conversation, and a conversation with a
                # CPU-served model is minutes an engineer spends waiting.
                reply = self._ask(material, may_ask_for=False)
            except ChatError:
                pass                      # keep the first reading; the evidence stands

        return _build(material, reply, self.name, asked)

    # -- internals ---------------------------------------------------------
    def _reground(self, material: Material,
                  envelope: Envelope) -> List[EvidenceBundle]:
        """Re-measure what this incident's standing causes rest on, before asking again.

        A cause carried forward is worth no more than the citation under it, and a
        citation only survives into the next record if the tool it names measured
        something THERE: ``_prior`` intersects the earlier refs with what this record
        allows, and ``Material.measured`` holds no tool that was refused or never ran. But
        nothing plans against a conclusion — the deterministic table plans against the
        findings that are true now — so the one tool the diagnosis was built on leaves the
        evidence the moment the finding that ordered it clears, which on a recovering
        station is immediately.

        Measured on the 2026-09-17 sweep, `inc-c94aace74c43`. The injected fault — a second
        writer on CLOCK_REALTIME — was named at record 1 off ``time_sync_status`` and cited
        it. The sentence then travelled to records 2 and 3 as a carried cause with that
        citation intact, and the tool itself was in NEITHER record: the model was asked to
        confirm or drop its own conclusion with the measurement under it absent from the
        evidence it could read. It dropped it, and every record from 2 to the closing 8
        blamed grandmaster holdover instead.

        So the measurement is asked for again, with the arguments it was taken with, and
        the model gets to judge its own earlier cause against evidence rather than against
        an empty space. It costs at most ``REGROUND_LIMIT`` calls and only on a record that
        carries a cause forward at all.

        Necessary and not sufficient, stated because the same incident proves it: record 6
        did plan ``time_sync_status`` again, its summary said chronyd was running and that
        two steering loops on one clock cannot settle, and that report still blamed
        holdover. What it lost to is a CONSTANT — ``ptp_management_status`` reported
        clockClass 248 in all eight records, including the closing one where the station
        was 1 ns from the master. Putting the evidence back in the record is this method's
        job; not reading a standing value as an event is not.
        """
        if self.source is None or not material.prior:
            return []
        have = material.measured
        wanted: List[Request] = []
        for prior in material.prior:
            for citation in prior.cause.citations:
                if citation.kind is not Provenance.MEASURED:
                    continue
                if citation.ref in have or any(r.tool == citation.ref for r in wanted):
                    continue
                wanted.append(Request(
                    citation.ref, _args_used(envelope, citation.ref),
                    f"the cause named at record {prior.record_seq} rests on this "
                    f"measurement and this record does not carry it"))
        if not wanted:
            return []
        return [self.source.run(material.observation.incident_id,
                                [{"tool": r.tool, "args": dict(r.args),
                                  "reason": r.reason}
                                 for r in wanted[:REGROUND_LIMIT]])]

    def _ask(self, material: Material, may_ask_for: bool) -> Dict[str, Any]:
        """Ask the model with the whole record, unless something it has to pass says no.

        Two things can: the transport's body limit, a gateway's, counted in what the WHOLE
        request costs — the legend and the task that teach a model to read a record are
        18 KB of the body before this method has assembled anything — and the model's
        context window, counted in the server's own tokens. Neither is a choice this stage
        makes, and neither is known here until something states it, so the prompt is built
        whole (or at the operator's cap, when one was given) and only ever made smaller for
        a reason that can be put in the report.

        The body limit is asked for in advance and the assembly measured against it. What
        not doing that cost, measured: a round where the legend had grown by one rule sent
        33540-byte bodies at a 32768-byte gateway, which refused every one of them, and the
        reports for 29 of 39 records became transcriptions of the detector's own
        measurements with the reason buried in a summary line. The failure was silent in
        the place it mattered — the scoreboard graded the fallback writer.

        A transport may be wrong about its own room, and the window is only ever stated by
        a refusal. So a 413, or a model saying the prompt is longer than its window, is not
        the end of this record: the prompt is rebuilt inside what the refusal said, and a
        payload held down this way says so in the report — smaller is fine, unexplained is
        not.
        """
        system = self.system_prompt()
        room = self._room(system)
        cap, held = self.prompt_cap_bytes, ""
        for _ in range(_WIRE_TRIES):
            payload, notes = self._fit(material, may_ask_for, cap)
            if room is not None and wire_cost(payload) > room:
                smaller, why = self._smaller(cap, payload, room, system)
                if cap is None or smaller < cap:
                    cap, held = smaller, why
                    continue
            cut = False
            try:
                text = self.chat.complete(system, payload, max_tokens=REPORT_TOKENS)
            except ContextExceeded as refused:
                smaller, why = self._within_window(cap, payload, system, refused)
                if cap is not None and smaller >= cap:
                    raise
                cap, held = smaller, why
                continue
            except BodyTooLarge:
                learnt = self._room(system)
                if room is None or learnt is None or learnt >= room:
                    raise
                room = learnt
                cap, held = self._smaller(cap, payload, learnt, system)
                continue
            except Truncated as stopped:
                text, cut = stopped.text, True
            # Only the notes of a prompt the model actually received count as shown: a
            # citation of a note that went out in a body the far end refused is the id of
            # a document nothing ever read.
            material.record_shown(notes)
            reply = self._read(material, system, payload, text, cut)
            # And only the prompt that was answered is the one the report describes.
            material.held_smaller, material.trimmed = held, _trims(payload)
            return reply
        raise ChatError(
            f"no prompt for record {material.observation.record_seq} of "
            f"{material.observation.incident_id} fitted what {self.chat.name} carries, "
            f"after {_WIRE_TRIES} attempts")

    def _read(self, material: Material, system: str, payload: str, text: str,
              cut: bool) -> Dict[str, Any]:
        """The report in a reply — and, once, the same question in words when it ran out.

        Ran out means the reply stopped before it had finished a single cause: at the token
        limit, or broken off in a way that leaves the outer object open. What it did finish
        is kept whatever happens next, so this can only add an answer, never lose one.

        Measured on 2026-09-23 against gemma-4-26b-a4b-it, on a record whose prompt carried
        four notes. The reply wrote its reading of the first note, slipped on the next key
        — ``"causes': [{"``, a quote the wrong shape — and the JSON grammar, which can only
        allow what keeps the object valid, allowed whitespace: 2000 tokens of it, 80
        seconds of a CPU, and a report that named no cause. The same prompt, the same
        model, without the grammar: a whole answer in 21 seconds, twice out of twice. So
        the second question is asked without ``response_format`` — a transport that
        already asks in words would only be asked the same thing again, and is not.
        """
        reply = _report_in(text)
        if not _stopped_short(reply, cut) or getattr(self.chat, "want_json", True) is False:
            if reply is None:
                raise ChatError(NO_REPORT)
            return reply
        first = (f"the analyst's first reply "
                 f"{f'stopped at its {REPORT_TOKENS}-token limit' if cut else 'broke off'} "
                 f"after {len(text.encode('utf-8'))} B, before it had finished a cause")
        again_cut = False
        try:
            again = self.chat.complete(system, payload, max_tokens=REPORT_TOKENS,
                                       want_json=False)
        except Truncated as stopped:
            again, again_cut = stopped.text, True
        except ChatError as exc:
            if reply is None:
                raise ChatError(f"{first}; asked once more in words, which failed: "
                                f"{exc}") from exc
            return dict(reply, **{_ASKED_AGAIN: (
                f"{first}; asked once more without constrained decoding, which failed "
                f"({exc}): this report is what the first reply had finished")})
        second = _report_in(again)
        if second is not None and not _stopped_short(second, again_cut):
            return dict(second, **{_ASKED_AGAIN: (
                f"{first}; this report is the answer to the same prompt asked once more "
                f"without constrained decoding")})
        if reply is None and second is None:
            raise ChatError(f"{first}; asked once more in words: {NO_REPORT}")
        kept = reply if reply is not None else second
        return dict(kept, **{_ASKED_AGAIN: (
            f"{first}; asked once more without constrained decoding, it ran out too: this "
            f"report is what the {'first' if reply is not None else 'second'} reply had "
            f"finished")})

    def _room(self, system: str) -> Optional[int]:
        """What the transport has left for a payload beside this system prompt.

        ``None`` from a transport with no limit to state. A limit that does not leave room
        for a record at its floor is not something this stage can assemble its way out of,
        and it is said in the terms an engineer can act on — the legend, not the record, is
        what does not fit — because it arrives as a report summary.
        """
        room = room_for_payload(self.chat, system, max_tokens=REPORT_TOKENS)
        if room is not None and room < RECORD_FLOOR_BYTES:
            raise ChatError(
                f"{self.chat.name} carries {room} B of payload beside a "
                f"{len(system.encode('utf-8'))} B system prompt, less than the "
                f"{RECORD_FLOOR_BYTES} B a record needs: the prompt's legend and task, "
                f"not this record, are what does not fit in the body limit")
        return room

    def _smaller(self, cap: Optional[int], payload: str, room: int,
                 system: str) -> Tuple[int, str]:
        """A cap that would have fitted this payload, and the receipt that says why."""
        fits = _within(room, payload)
        smaller = max(fits if cap is None else min(fits, cap - LEVEL_GRAIN),
                      RECORD_FLOOR_BYTES)
        return smaller, (
            f"assembled to {smaller} B where the record and its evidence came to "
            f"{len(payload.encode('utf-8'))} B: {self.chat.name} has {room} B of body "
            f"left beside its {len(system.encode('utf-8'))} B system prompt")

    def _within_window(self, cap: Optional[int], payload: str, system: str,
                       refused: ContextExceeded) -> Tuple[int, str]:
        """A cap for a prompt the model refused as longer than its window, and the receipt.

        The server counts tokens and this stage bytes, so what one byte of THIS request
        costs is taken from the server's own count when the refusal gives the whole of it,
        and otherwise never put below this pipeline's measured rate — a refusal that
        stopped counting past the window gives only a lower bound. The report's own tokens
        come out of the window first, because a prompt that fits and leaves the answer no
        room is the same refusal.
        """
        own, legend = len(payload.encode("utf-8")), len(system.encode("utf-8"))
        limit, ceiling = refused.limit_tokens, own if cap is None else cap
        if limit is None:
            # A window refusal that did not say how big the window is: a quarter less,
            # and the next refusal says more or the attempts run out.
            smaller = max(ceiling * 3 // 4, RECORD_FLOOR_BYTES)
            why = "the model refused it as longer than its context window"
        else:
            counted = (refused.prompt_tokens or 0) / (own + legend)
            per_byte = counted if refused.exact and counted else max(
                counted, 1 / BYTES_PER_TOKEN)
            fits = int((limit - REPORT_TOKENS) * _WINDOW_SLACK / per_byte) - legend
            if fits < RECORD_FLOOR_BYTES:
                raise ChatError(
                    f"{self.chat.name} has a {limit}-token context window: beside a "
                    f"{legend} B system prompt and a {REPORT_TOKENS}-token report it "
                    f"leaves {max(fits, 0)} B of prompt, less than the "
                    f"{RECORD_FLOOR_BYTES} B a record needs") from refused
            smaller = max(min(fits, ceiling - LEVEL_GRAIN), RECORD_FLOOR_BYTES)
            why = (f"{self.chat.name} has a {limit}-token context window and "
                   f"{REPORT_TOKENS} tokens of it are the report's")
        return smaller, (f"assembled to {smaller} B where the record and its evidence "
                         f"came to {own} B: {why}")

    def _fit(self, material: Material, may_ask_for: bool,
             cap: Optional[int] = None) -> Tuple[str, List[Dict[str, str]]]:
        """Build one prompt: whole, or inside ONE budget with a receipt for what paid.

        Without a cap, which is how every prompt starts, nothing is rendered below its whole
        size — the record, every bundle, the incident's history and the notes go as they
        are, and the receipt in each part says only how big it is.

        With one, the parts used to be capped independently, which is no cap at all on the
        thing that matters — their sum. What each part gets is decided here, and each
        rendering carries a ``_view`` receipt naming what it lost.

        What decides it is a single LEVEL: the most that any ONE part of this prompt may
        cost. Every part is rendered at that level or whole, whichever is smaller, and never
        below its own floor — so the parts come down together, the biggest gives the most,
        and no part can be crowded out by another that happened to be larger when the
        squeezing started. The level is searched for: the highest one whose whole assembly
        fits.

        What that replaces is worth stating, because this prompt is the whole of what the
        RCA model reasons from. The old pass took the ENTIRE overage off whichever part was
        bigger at that moment, in one step. A record and its bundles come out about the same
        size — 3287 against 3164 bytes, medians over the 78 records of the 2026-09-11 store
        — so whichever was ahead by a hundred bytes paid for all of it: across those 78
        prompts the bundles never gave up one byte, while the record went out without the
        daemons' own log lines in 48 of them, without ``wrote`` in 42, and without
        ``cleared`` — the entire account of an incident that had just closed — in 23 of the
        38 records that had one. The findings kept their ``evidence_refs`` and pointed into
        a ledger that was no longer in the prompt.

        Precedent yields first by being paid LAST: the parts are rendered, and the notes get
        what is left of the cap, never more than ``NOTES_BYTES``. Written that way after the
        alternative failed — a fixed notes budget reduced by each overage ratchets down and
        never comes back up, so once the documents had been squeezed to fit there was 2.6 KB
        of headroom in the prompt and no note in it, and the report said nothing had been
        retrieved when three things had. Deriving the notes' room every pass means the last
        thing to shrink is also the first thing to grow again.

        Measured on the exact serialization the model receives, because an estimate taken
        from an indented payload is wrong by about a tenth, and a tenth is the whole margin.
        """
        request: Dict[str, Any] = {}
        if may_ask_for:
            from ..evidence.toolserver import catalogue
            request["tools_available"] = catalogue()
            request["ask_for_limit"] = self.loopback_limit
        else:
            request["ask_for_limit"] = 0

        # What the search holds the notes to: the room each answering knowledge base's
        # first note needs, so the level it finds is the level the MEASUREMENTS need rather
        # than the one that makes room for all of the precedent.
        reserve = material.reserved_notes * NOTE_RESERVE_BYTES

        def build(caps: Mapping[str, int], notes_at: int) -> Tuple[str, int]:
            """The whole prompt at these caps, and what it still owes.

            The debt is bytes over the cap — or, when a prompt that had precedent to carry
            carries none of it, the room the first note needed and did not get. One assembly,
            so the two are one number and the search reads it once. Note that only the
            MEASUREMENTS can put a prompt over its cap: the notes are paid out of what is
            left over, so their part of the debt is a room the parts have to leave, and never
            bytes to take back. A prompt with no cap owes nothing.
            """
            request["record"] = render(material.observation,
                                       _at(ANALYST_VIEW, caps["record"]))
            if material.earlier:
                shown, held_back = _earlier(material.earlier, caps["earlier"])
                request["earlier_in_this_incident"] = shown
                request.pop("earlier_in_this_incident_not_shown", None)
                if held_back:
                    request["earlier_in_this_incident_not_shown"] = held_back
            if material.prior:
                request["causes_named_earlier"] = _prior(material)
            request["evidence"] = [render(b, _at(BUNDLE_VIEW, caps["bundle"]))
                                   for b in material.bundles]
            request["notes"] = []
            if cap is None:
                request["notes"] = _notes_fitting(material, notes_at)
                return dumps(request), 0
            room = cap - len(dumps(request).encode("utf-8"))
            request["notes"] = _notes_fitting(material, min(room, notes_at))
            text = dumps(request)
            owed = len(text.encode("utf-8")) - cap
            if len(request["notes"]) < material.reserved_notes:
                # The measurements alone fill the prompt. They give up one note's worth of
                # it for each knowledge base that answered, which is the difference between
                # a knowledge base and a knowledge base nobody reads. That much, and not the
                # notes' whole budget: what is being decided here is how much of the prompt
                # the measurements keep, and precedent from other stations does not get to
                # bid for that.
                owed = max(owed, reserve - room)
            return text, owed

        if cap is None:
            payload, _ = build({"record": _WHOLE, "bundle": _WHOLE, "earlier": _WHOLE},
                               NOTES_BYTES)
            return payload, list(request["notes"])

        # What each part costs whole: the level above which it stops growing. The search
        # needs a top that is a size, and a part may never be given more than it can use.
        ceiling = _whole_sizes(material)

        def caps_at(level: int) -> Dict[str, int]:
            """What each part of the prompt may cost when the level is this."""
            return {"record": _held(level, ceiling["record"], RECORD_FLOOR_BYTES),
                    "bundle": _held(level, ceiling["bundle"], BUNDLE_FLOOR_BYTES),
                    "earlier": _held(level, ceiling["earlier"], EARLIER_FLOOR_BYTES)}

        def room_for(at: Mapping[str, int], part: str, most: int) -> int:
            """The most this part can cost with the others where they are.

            A bigger cap renders more or the same, so "the whole thing fits" is monotone in
            one part's cap and the largest that fits takes a handful of assemblies to find.
            Searched and not computed, because a cap is not a size: a ladder puts back whole
            fields, so the answer is usually far above what the part renders now and far
            below what the whole part would cost.
            """
            if build({**at, part: most}, reserve)[1] <= 0:
                return most
            low, high = at[part], most
            while high - low > LEVEL_GRAIN:
                middle = (low + high) // 2
                if build({**at, part: middle}, reserve)[1] > 0:
                    high = middle
                else:
                    low = middle
            return low

        # Every part whole first, because a cap is normally far above what a prompt needs
        # and a search that always runs pays for the worst case on every incident.
        top = max(ceiling.values())
        caps = caps_at(top)
        payload, owed = build(caps, NOTES_BYTES)
        if owed > 0:
            # Halve towards the highest level that fits. Lowering the level can only make
            # every part smaller or leave it alone, and a smaller assembly leaves more room
            # for the notes, so "it fits" is monotone in the level and can be bisected. The
            # search holds the notes to the reserve, one per knowledge base that answered.
            floor = min(RECORD_FLOOR_BYTES, BUNDLE_FLOOR_BYTES, EARLIER_FLOOR_BYTES)
            fits, low, high = None, floor, max(top, floor)
            while high - low > LEVEL_GRAIN:
                middle = (low + high) // 2
                if build(caps_at(middle), reserve)[1] > 0:
                    high = middle
                else:
                    fits, low = middle, middle
            # If nothing fitted, not even every part at its floor, the prompt goes as it is
            # — and the receipts in it say by how much, which is a number somebody can act
            # on.
            caps = caps_at(fits if fits is not None else floor)

            # Then spend what one level could not. A part's rendering moves in whole fields,
            # so the highest level all the parts can share still leaves bytes that none of
            # them could use at that level TOGETHER while one of them alone can. Each part is
            # offered the room in turn, this station's own record first, then the tools'
            # measurements, then the incident's history; what comes back is whatever that
            # part's ladder ranks highest among the things it gave up.
            for part in ("record", "bundle", "earlier"):
                if caps[part] < ceiling[part]:
                    caps = {**caps, part: room_for(caps, part, ceiling[part])}
            payload, owed = build(caps, reserve)

            # And last, the one trade a shared level cannot make. The level is fair in bytes,
            # which is right while both parts are giving up the same KIND of thing, and stops
            # being right at the edge of a block: on `fixed_by_restart` seq 5 the record was
            # 965 bytes short of the findings of the incident that had just closed — the whole
            # account of what happened, in a record whose own severity is `info` because the
            # station is well now — while the bundles held 2753 bytes of tool summaries that
            # `_shrink` would have SHORTENED rather than dropped. So when the record has given
            # up a measurement, the bundles are asked once, down to their floor, and the
            # answer is kept only if a measurement actually comes back and everything still
            # fits. Then they are given back everything the record turned out not to need.
            gave = _lost(request["record"]) & frozenset(MEASURED_PATHS)
            if gave and caps["bundle"] > BUNDLE_FLOOR_BYTES:
                trade = {**caps, "bundle": BUNDLE_FLOOR_BYTES}
                trade["record"] = room_for(trade, "record", ceiling["record"])
                text, after = build(trade, reserve)
                if after <= 0 and gave - _lost(request["record"]):
                    trade["bundle"] = room_for(trade, "bundle", caps["bundle"])
                    caps = trade
                payload, owed = build(caps, reserve)

        # Precedent is paid last, out of what the measurements left, and the assembly that
        # goes has to be the last one built: what is sent is this `request`, and the notes it
        # names are recorded as having been offered to the model.
        payload, owed = build(caps, NOTES_BYTES)
        return payload, list(request["notes"])

    def system_prompt(self) -> str:
        return guide_text() + "\n" + _TASK.format(
            severities="|".join(s.value for s in Severity),
            ends="|".join(CAUSE_ENDS), layers="|".join(CAUSE_LAYERS),
            ceiling=UNFRAMED_CEILING,
            loopback=self.loopback_limit) + "\n"

    def _transcribe(self, envelope: Envelope, seq: Optional[int], why: str,
                    material: Optional[Material] = None) -> Report:
        report = self.fallback.analyse(envelope, seq)
        # What the knowledge bases answered is still true when the model did not: an
        # operator reading a transcription is the reader with the most use for a case that
        # matched, and the report says the analyst never read it.
        kb = {} if material is None else {
            "kb_searches": material.searches,
            "kb": tuple(replace(use, given=False, excerpt="")
                        for use in _knowledge(material, {}, ()))}
        return Report(**{**report.__dict__, **kb,
                         "analyst": f"{self.name} {UNANSWERED}",
                         "summary": f"{report.summary} Reason: {why}."})


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _build(material: Material, reply: Mapping[str, Any], analyst: str,
           asked: Sequence[Request]) -> Report:
    observation = material.observation
    detector_severity = observation.severity
    analyst_severity = _severity(reply.get("severity"), detector_severity)
    disagreement = _text(reply.get("disagreement"))
    agrees = analyst_severity is detector_severity and not disagreement
    if not agrees and not disagreement:
        disagreement = (f"the analyst graded this {analyst_severity.value} where the "
                        f"detector measured {detector_severity.value}, without saying "
                        f"why")

    causes, dropped, capped, unframed = _causes(reply.get("causes"), material)
    unresolved = [_text(u) for u in _list(reply.get("unresolved"))][:MAX_LIST]
    # The validator's own notes go after the model's list and are not subject to its
    # length cap: they are the account of what this stage changed, and a model that filled
    # `unresolved` with five sentences must not be able to push them out of the report.
    notes: List[str] = []
    if material.held_smaller:
        # First, because it is about the prompt everything else in this report came from.
        notes.append(f"the prompt was {material.held_smaller}")
    if material.trimmed:
        notes.append(f"the analyst read a trimmed prompt: {'; '.join(material.trimmed)}")
    if reply.get(_ASKED_AGAIN):
        notes.append(str(reply[_ASKED_AGAIN]))
    if dropped:
        notes.append(f"{dropped} citation(s) in the analyst's answer pointed at "
                     f"nothing in this incident and were removed")
    for statement in capped:
        notes.append(f"held at {UNGROUNDED_CEILING} confidence — nothing measured or "
                     f"logged on this station supports it, only precedent: {statement}")
    for gap in unframed:
        notes.append(f"held at {UNFRAMED_CEILING} confidence — {gap}")
    if reply.get(_CUT_OFF):
        notes.append(f"the analyst's reply broke off while it wrote `{reply[_CUT_OFF]}` — "
                     f"cut off at its {REPORT_TOKENS}-token limit or malformed there: only "
                     f"what it had finished is in this report")

    return Report(
        incident_id=observation.incident_id,
        observation_seq=observation.record_seq,
        analyst=analyst,
        detector_severity=detector_severity,
        analyst_severity=analyst_severity,
        summary=_text(reply.get("summary")) or _summary_of(observation, causes),
        generated_mono_s=_generated_at(observation),
        agrees_with_detector=agrees,
        disagreement=disagreement,
        timeline=_ordered(_text(t) for t in _list(reply.get("timeline"))[:MAX_TIMELINE]),
        causes=tuple(causes),
        checks_next=_sentences(reply.get("checks_next")),
        unresolved=tuple(unresolved + notes),
        evidence_requested=tuple(r.render() for r in asked),
        kb_docs=tuple(material.shown),
        kb_dropped=tuple(d for d in material.retrieved if d not in material.shown),
        contradictions=_sentences(reply.get("contradictions")),
        kb_searches=material.searches,
        kb=_knowledge(material, reply, causes))


def _summary_of(observation: Observation, causes: Sequence[Cause]) -> str:
    """A summary for a reply that has none — the detector's headline and the first cause.

    The reply writes its summary last, so a reply cut off by the token limit loses it
    first; the causes it did finish are the answer, and the headline alone would say less
    than the report beneath it.
    """
    if not causes:
        return observation.headline
    first = causes[0]
    return _text(f"{observation.headline}. Leading reading ({first.confidence}): "
                 f"{first.statement}")


def _sentences(raw: Any) -> Tuple[str, ...]:
    """A list of sentences, whatever shape each came back in.

    A model asked for strings sometimes writes objects — ``{"ref": "e7", "note": ...}``
    in a list of contradictions — and the words are still the answer, so they are kept
    joined rather than printed as a dictionary.
    """
    out: List[str] = []
    for entry in _list(raw):
        if isinstance(entry, Mapping):
            entry = " — ".join(str(value) for value in entry.values() if value)
        text = _text(entry)
        if text:
            out.append(text)
        if len(out) >= MAX_LIST:
            break
    return tuple(out)


def _knowledge(material: Material, reply: Mapping[str, Any],
               causes: Sequence[Cause]) -> Tuple[KbUse, ...]:
    """Every retrieved note, and what this report made of it.

    The analyst's own reading of a note is kept only for a note it was shown: a verdict on
    a document that never reached a prompt is a verdict on a title. Which causes cite a
    note is read off the validated causes, not off the reply, so a citation the gate
    removed does not count as use.
    """
    readings: Dict[str, Tuple[Optional[bool], str]] = {}
    for entry in _list(reply.get("knowledge")):
        if not isinstance(entry, Mapping):
            continue
        doc_id = _shown_id(str(entry.get("id", "")).strip(), material.shown)
        if doc_id and doc_id not in readings:
            readings[doc_id] = (_yes_no(entry.get("applies")),
                                _text(entry.get("how") or entry.get("reading")))
    uses: List[KbUse] = []
    for note in material.notes:
        applies, reading = readings.get(note.doc_id, (None, ""))
        uses.append(KbUse(
            doc_id=note.doc_id, kb=note.kb, title=note.title,
            score=note.score or None,
            given=note.doc_id in material.shown,
            excerpt=material.excerpts.get(note.doc_id, ""),
            cited_by=tuple(index for index, cause in enumerate(causes, 1)
                           if any(c.ref == note.doc_id for c in cause.citations)),
            applies=applies, reading=reading))
    return tuple(uses)


def _shown_id(written: str, shown: Sequence[str]) -> str:
    """The shown note a model meant, allowing for the one slip it makes with ids.

    Exact first. Otherwise a single shown id that ends in what was written after its
    base's prefix — ``ips-00412`` for ``erag:ips-00412`` — because a model copying a
    namespaced id drops the namespace more often than it gets anything else wrong. Two
    candidates is no answer.
    """
    if written in shown:
        return written
    matches = [doc_id for doc_id in shown
               if written and doc_id.split(":", 1)[-1] == written]
    return matches[0] if len(matches) == 1 else ""


def _yes_no(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in ("true", "yes", "applies", "partly", "partially"):
        return True
    if text in ("false", "no", "does not apply"):
        return False
    return None


#: Where a salvaged reply records the field it was writing when it was cut off. Not a
#: field a model is asked for, so one it wrote itself would only add a note.
_CUT_OFF = "_cut_off"

#: Where a reply records that it is the second answer to its prompt, and why. Carried on
#: the reply rather than the material, because the report is built from ONE reply and a
#: loopback round may replace the reply the note was about.
_ASKED_AGAIN = "_asked_again"

#: The keys a reply must carry at least one of to be a report at all.
_REPORT_KEYS = ("summary", "causes", "timeline", "checks_next", "unresolved", "severity",
                "knowledge", "contradictions")


#: What a reply with no report in it is reported as.
NO_REPORT = "the reply held no report: no object with a summary, causes or timeline in it"


def _report_in(text: str) -> Optional[Dict[str, Any]]:
    """``_reply_from``, with ``None`` for a reply that holds no report at all."""
    try:
        return _reply_from(text)
    except ChatError:
        return None


def _stopped_short(reply: Optional[Mapping[str, Any]], cut: bool) -> bool:
    """A reply that ran out before it finished a cause — or before it finished anything.

    ``cut`` is the transport saying the reply stopped at the token limit; a reply whose
    outer object never closed says the same thing by itself. A reply that closed without a
    cause has not run out: "none proposed" is an answer.
    """
    if reply is None:
        return cut
    return bool(cut or reply.get(_CUT_OFF)) and not _list(reply.get("causes"))


def _reply_from(text: str) -> Dict[str, Any]:
    """The report object in a reply — or what the model finished of it before the limit.

    ``extract_json`` returns the first object that parses, and in a reply cut off by the
    token limit the outer object never closes: the first object that DOES parse is one
    inside it, a citation or a note's reading, and a report built on that is an empty
    answer that looks like one. So the object must be a report, and when the outer one
    does not close, the fields it finished writing are taken — each value whole, and a
    list whole up to its last complete entry. Nothing is completed or guessed: what was
    being written when the reply stopped is left out, and the report says so.
    """
    try:
        reply = extract_json(text)
    except ChatError:
        reply = {}
    if any(key in reply for key in _REPORT_KEYS):
        return reply
    for start in (m.start() for m in re.finditer(r"\{", text)):
        salvaged, cut_off = _finished_fields(text, start)
        if any(key in salvaged for key in _REPORT_KEYS):
            if cut_off:
                salvaged[_CUT_OFF] = cut_off
            return salvaged
    raise ChatError(NO_REPORT)


_DECODER = json.JSONDecoder()
_SPACE = re.compile(r"\s*")


def _finished_fields(text: str, start: int) -> Tuple[Dict[str, Any], str]:
    """The key/value pairs of the object at ``start`` that were written in full.

    Returns them and the key that was being written when the text ran out, or ``""``
    when the object closed.
    """
    out: Dict[str, Any] = {}
    at = start + 1
    while True:
        at = _SPACE.match(text, at).end()
        if at >= len(text) or text[at] != '"':
            return out, ("" if text[at:at + 1] == "}" else "…")
        try:
            key, at = _DECODER.raw_decode(text, at)
        except json.JSONDecodeError:
            return out, "…"
        at = _SPACE.match(text, at).end()
        if text[at:at + 1] != ":":
            return out, str(key)
        at = _SPACE.match(text, at + 1).end()
        try:
            value, at = _DECODER.raw_decode(text, at)
        except json.JSONDecodeError:
            partial = _finished_entries(text, at)
            if partial:
                out[str(key)] = partial
            return out, str(key)
        out[str(key)] = value
        at = _SPACE.match(text, at).end()
        if text[at:at + 1] != ",":
            return out, ("" if text[at:at + 1] == "}" else str(key))
        at += 1


def _finished_entries(text: str, at: int) -> List[Any]:
    """The complete entries of a list that was cut off part-way."""
    if text[at:at + 1] != "[":
        return []
    out: List[Any] = []
    at += 1
    while True:
        at = _SPACE.match(text, at).end()
        try:
            value, at = _DECODER.raw_decode(text, at)
        except json.JSONDecodeError:
            return out
        out.append(value)
        at = _SPACE.match(text, at).end()
        if text[at:at + 1] != ",":
            return out
        at += 1


#: The two provenances that are evidence about THIS station: something a daemon on it
#: printed, or something a tool measured on it. A retrieved precedent describes a
#: different station on a different day, and an inference is the analyst's own sentence.
GROUNDED = (Provenance.OBSERVED, Provenance.MEASURED)

#: What a cause may claim when nothing grounded supports it. The prompt already forbids
#: citing a note as evidence; this is the part that holds when the model does it anyway.
UNGROUNDED_CEILING = "low"

#: What a cause may claim when it does not say which end of the link and which layer it is
#: about, or blames a setting it does not name. The same value as the ceiling above and for
#: the same reason: both are the report saying "look here", and neither is a thing to act
#: on. Enforced here and not left to the prompt because the sentence this exists to stop —
#: m12's "a transient physical path change or network instability", high confidence, on a
#: station whose services had been restarted by hand — is exactly what a model writes when
#: the rule is a suggestion.
UNFRAMED_CEILING = "low"

#: The shortest word from a setting's name that counts as having named it. ``domainNumber``
#: is split into ``domain`` and ``number`` before matching, because a correct report writes
#: "configured for domain 37" and not the option's camel case, and a check that demanded the
#: identifier would hold the sweep's two right answers at ``low``.
_SETTING_WORD_MIN = 4


def _framed(value: Any, allowed: Sequence[str]) -> str:
    """One of a closed list, or ``unknown`` — never the model's own wording.

    A value near-miss is the common case and not an error worth losing the answer over:
    ``"host"`` for ``"this host"``, ``"Servo"``, ``"grandmaster"`` for ``"the master"``. So
    each option is matched by the one word that distinguishes it — ``host``, ``wire``,
    ``master``, ``servo``, ``configuration`` — and anything else is ``unknown``, which the
    caller then holds at ``UNFRAMED_CEILING`` rather than guessing at.
    """
    text = str(value or "").strip().lower()
    if not text:
        return FRAME_UNKNOWN
    for option in allowed:
        if text == option:
            return option
    for option in allowed:
        if option == FRAME_UNKNOWN:
            continue
        word = option.rsplit(" ", 1)[-1]
        if re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text):
            return option
    if re.search(r"(?<![\w-])(grand ?master|gm)(?![\w-])", text) \
            and "the master" in allowed:
        return "the master"
    return FRAME_UNKNOWN


def _names_a_setting(statement: str, material: Material,
                     citations: Sequence[Citation] = ()) -> bool:
    """Whether a cause that blames configuration names a setting the record carries.

    The record's own vocabulary and nothing else: the option names a daemon printed, split
    on camel case, and the sections it filed them under — which is where an undeclared
    device like ``bad0`` lives. A record with no configuration in it at all cannot answer
    the question either way, so this says yes and leaves the confidence alone rather than
    holding a cause down for a gap in the evidence it was given.

    Or the process to change, by the name a measurement the cause cites found it under —
    configuration of the machine rather than of a daemon, and as concrete as an option.
    Which of the two labels a model gives "a second daemon steers this clock" is a coin
    toss: on 2026-09-23 the same four prompts, one unrelated sentence apart, filed the two
    m07 records under `the host` at high and then under `configuration`, held at low. What
    the check exists to stop names nothing ("ptp4l is misconfigured"), and that still does.
    """
    config = material.observation.scope.reported_config or {}
    if not config:
        return True
    words = _measured_processes(citations, material)
    for key in config:
        parts = str(key).split(".")
        words.update(p.lower() for p in parts[1:-1] if p not in ("(null)", "global", ""))
        option = parts[-1]
        words.update(w.lower() for w in re.findall(r"[A-Za-z][a-z]+|\d+", option))
        words.add(option.lower())
    lowered = statement.lower()
    # In the plural too: "operating in different PTP domains" names the domain as surely as
    # "domain 37" does. The closing report of the 2026-09-24 m06 round wrote exactly that
    # and was held at low, beside nine live reports of the same incident that wrote it in
    # the singular and were not.
    return any(len(word) >= _SETTING_WORD_MIN
               and re.search(rf"(?<![\w-]){re.escape(word)}(?:e?s)?(?![\w-])", lowered)
               for word in words)


#: How a tool here writes a process it found: ``chronyd IS running (pid 1746046)``,
#: ``phc2sys (pid 78513) in 5 s`` — and, for a name that runs twice, ``2 chronyd processes
#: (pids 4003513, 4003514)`` in the headline and ``chronyd pid 4003513: may write …`` on
#: the line for each. The name is the word before any of them. ``time_sync_status`` has
#: counted a name that runs twice since the 2026-09-23 round, and until this read those
#: two forms, the chronyd that tool found on the 2026-09-24 m07 round was invisible here:
#: the closing report named it, cited the tool, and was held at low for naming nothing.
_PROCESS_IN_SUMMARY = re.compile(
    r"(?<![\w.@-])([A-Za-z][\w@-]*?)(?:\.service)?\s+(?:process(?:es)?\s+)?"
    r"(?:IS running\b|\(pids?\b|pids?\s+\d)")


def _measured_processes(citations: Sequence[Citation], material: Material) -> set:
    """The processes the measurements a cause cites found on this host, bar the daemons.

    Only a measurement's own words count, and only what it wrote as a process. The
    record's declared daemons are the subject of every cause, so naming one is not
    naming what to change; a word the prompt itself uses (``process``, in "a ptp4l
    process IS running") is not a name at all.
    """
    cited = {c.ref for c in citations if c.kind is Provenance.MEASURED}
    if not cited:
        return set()
    daemons = {p.lower() for p in material.observation.scope.processes}
    found = set()
    for bundle in material.bundles:
        for item in bundle.items:
            if item.tool in cited and item.status not in BLIND_STATUSES:
                found.update(m.lower() for m in _PROCESS_IN_SUMMARY.findall(item.summary or ""))
    return found - daemons - _prompt_words()


@functools.lru_cache(maxsize=1)
def _prompt_words() -> frozenset:
    """Every word the analyst's own instructions use: vocabulary, not a name."""
    return frozenset(w.lower() for w in re.findall(r"[A-Za-z][\w-]*", guide_text() + _TASK))


def _at_most(confidence: str, ceiling: str) -> str:
    """The weaker of what the model claimed and what its support allows."""
    return (ceiling if _CONFIDENCE.index(confidence) < _CONFIDENCE.index(ceiling)
            else confidence)


def _unframed(end: str, layer: str, statement: str, material: Material,
              citations: Sequence[Citation] = ()) -> str:
    """Which of the three questions a cause left unanswered, worded for the report.

    Empty when it answered them. One string rather than a flag because the reader of the
    report is who this is for: "held at low confidence — it does not say which end of the
    link" is a sentence an operator can act on, and a lowered number with no reason is the
    report hiding its own arithmetic.
    """
    missing = []
    if end == FRAME_UNKNOWN:
        missing.append("which end of the link it is about")
    if layer == FRAME_UNKNOWN:
        missing.append("whether it is configuration, the wire, the servo or the host")
    if missing:
        return "it does not say " + " or ".join(missing)
    if layer == "configuration" and _BLAMES_CONFIGURATION.search(statement) \
            and not _names_a_setting(statement, material, citations):
        return ("it blames configuration without naming the setting that disagrees with "
                "what was measured")
    return ""


#: A cause that blames configuration in its own words: ``misconfigured``, ``not configured
#: to match``, ``the wrong settings``. The label alone is not enough, because which label a
#: model gives a cause is a coin toss: the closing report of the 2026-09-24 m12 round filed
#: "the ptp4l daemon was restarted, which broke the handshake" under ``configuration`` and
#: was held at low for not naming a setting it never blamed, where the live report of the
#: same incident had filed the same cause under ``the host`` at high. Needing both the
#: label and the words can only lift a hold, never add one.
_BLAMES_CONFIGURATION = re.compile(
    r"(?<![\w-])(?:(?:mis|re|un)?config(?:ur\w*)?|settings?|options?|parameters?)(?![\w-])",
    re.IGNORECASE)


#: The DPLL feed's process name and the prefix of the DPLL tools, for ``_downstream_only``.
_DPLL_PROCESS = "dpll"
_DPLL_TOOL_PREFIX = "dpll_"


#: What a cause's own subject is: its words up to the first "causing", "which", comma...
_CONSEQUENCE = re.compile(
    r"\b(?:caus\w*|which|leading|led|result\w*|trigger\w*|so that|therefore|then)\b|[,;:(]",
    re.IGNORECASE)
#: A subject that is the clock tree: the DPLL, its 1PPS input, the holdover it is in.
_DPLL_SUBJECT = re.compile(r"(?<![\w-])(?:dpll\w*|1pps\w*|pps input|holdover|zl3073x\w*)(?![\w-])",
                           re.IGNORECASE)


def _downstream_only(statement: str, citations: Sequence[Citation],
                     material: Material) -> str:
    """Why a cause that blames a downstream DPLL is held, or "".

    On a station whose DPLL follows its own PHC (``dpll.inputs_from_phc``) a timing fault
    moves that PHC and the DPLL drops its input — a consequence the detector marks
    ``downstream_of_ptp`` on ``dpll_lock_changed``, naming the input's feed in
    ``input_fed_by``. The guide says so, and on 2026-10-23 the closing reports of case07,
    case08 and m12 named the holdover as the cause anyway — case07 with the DPLL change
    0.7 s AFTER the offset step in its own timeline, case08 at high as "1PPS_IN0 was lost,
    triggering a synchronization fault in ptp4l", which the profile's topology rules out:
    that input IS the PHC ptp4l steers. A rule in the prompt the mechanism does not
    enforce is a suggestion. Held when the cause rests on nothing but DPLL evidence, or
    when its own subject — its words before the first "causing", "which" or comma — is the
    DPLL, its 1PPS input or the holdover. A cause that names the wire or the master first
    and the holdover after it is saying what the topology says, and is left alone.
    """
    findings = list(material.observation.findings) + [f for _, f in material.earlier]
    downstream = [f for f in findings if f.rule == "dpll_lock_changed"
                  and f.fields.get("downstream_of_ptp") is True]
    if not downstream:
        return ""
    fed = next((str(f.fields["input_fed_by"]) for f in downstream
                if f.fields.get("input_fed_by")), "")
    dpll_lines = {line.ref for line in material.observation.evidence
                  if line.process == _DPLL_PROCESS}
    grounded = [c for c in citations if c.kind in GROUNDED]
    only_dpll = bool(grounded) and all(
        c.ref == "dpll_lock_changed" or c.ref in dpll_lines
        or c.ref.startswith(_DPLL_TOOL_PREFIX) for c in grounded)
    subject = _CONSEQUENCE.split(statement, maxsplit=1)[0]
    blames_dpll = bool(fed) and bool(_DPLL_SUBJECT.search(subject))
    if not (only_dpll or blames_dpll):
        return ""
    feed = f" ({fed})" if fed else ""
    return (f"it blames the DPLL, whose input this station's own PHC feeds{feed}: the "
            f"detector found the PTP side moving with it, and a DPLL downstream of the "
            f"servo loses that input because the PHC moved")


def _causes(raw: Any, material: Material) -> Tuple[List[Cause], int, List[str], List[str]]:
    causes: List[Cause] = []
    downstream: List[Cause] = []
    dropped = 0
    capped: List[str] = []
    unframed: List[str] = []
    for entry in _list(raw)[:MAX_CAUSES]:
        if not isinstance(entry, Mapping):
            continue
        statement = _text(entry.get("statement"))
        if not statement:
            continue
        citations, lost = _citations(entry.get("citations"), material)
        dropped += lost
        if not citations:
            citations = _named_in_text(
                f"{statement} {entry.get('discriminator') or ''}", material)
        confidence = str(entry.get("confidence", "")).strip().lower()
        if confidence not in _CONFIDENCE:
            confidence = "low"
        end = _framed(entry.get("end"), CAUSE_ENDS)
        layer = _framed(entry.get("layer"), CAUSE_LAYERS)
        held = ""
        if not citations:
            # Kept, relabelled. The reader sees that the analyst thought it and that
            # nothing in the record supports it, which is more useful than either
            # deleting it or leaving it looking evidenced. No ceiling below this one, and
            # no second note: a cause nothing supports is already saying the worst about
            # itself, and "held at low" beside "unsupported" reads as a disagreement.
            confidence = "unsupported"
        else:
            if not any(c.kind in GROUNDED for c in citations):
                # A precedent that matches is a reason to look, not a reason to believe:
                # the same symptom in another incident says nothing about what is true
                # here. Cite-checking cannot catch this, because the citation resolves —
                # so the ceiling is applied here, and named in the report so nobody has to
                # notice the provenance labels to see why the confidence dropped.
                capped.append(statement)
                confidence = _at_most(confidence, UNGROUNDED_CEILING)
            gap = _unframed(end, layer, statement, material, citations)
            if gap:
                # Both reasons, when both hold. They are lowered to the same value, so a
                # single note would leave the report stating one of two true things and a
                # reader repairing the wrong one.
                unframed.append(f"{gap}: {statement}")
                confidence = _at_most(confidence, UNFRAMED_CEILING)
            held = _downstream_only(statement, citations, material)
            if held:
                unframed.append(f"{held}: {statement}")
                confidence = _at_most(confidence, UNFRAMED_CEILING)
        cause = Cause(statement=statement, confidence=confidence,
                      citations=tuple(citations),
                      discriminator=_text(entry.get("discriminator")),
                      end=end, layer=layer)
        # After the others: the first cause is the one a wall tile and an operator read
        # as the diagnosis, and this one is the consequence of whatever the next says.
        (downstream if held else causes).append(cause)
    return causes + downstream, dropped, capped, unframed


def _citations(raw: Any, material: Material) -> Tuple[List[Citation], int]:
    allowed = material.refs
    note_ids = {note.doc_id for note in material.notes}
    tools = material.measured
    out: List[Citation] = []
    dropped = 0
    for entry in _list(raw)[:6]:
        if not isinstance(entry, Mapping):
            dropped += 1
            continue
        ref = str(entry.get("ref", "")).strip()
        if ref not in allowed:
            if str(entry.get("kind", "")).lower() == Provenance.INFERRED.value:
                out.append(Citation(Provenance.INFERRED, "analyst",
                                    _text(entry.get("note"))))
            else:
                dropped += 1
            continue
        out.append(Citation(_kind_for(ref, note_ids, tools), ref,
                            _text(entry.get("note"))))
    return out, dropped


#: The most refs to take out of a sentence. A statement is one claim, and a claim resting
#: on four things is a paragraph the model put in the wrong field.
_SALVAGED_MAX = 3

#: Shortest ref worth looking for in prose. ``e1`` and ``e2`` are the only refs this short
#: and they do appear in sentences ("as e1 shows"); the guard is against a two-letter rule
#: id, if one is ever written, matching an English word.
_SALVAGE_MIN_LEN = 2


def _named_in_text(text: str, material: Material) -> List[Citation]:
    """Refs the model wrote into the sentence instead of into ``citations``.

    Only refs the record already allows are looked for, and the provenance still comes
    from what each one points at, so this cannot admit anything the citation gate would
    have rejected — a denied tool is not in ``Material.refs`` and stays uncitable. What it
    recovers is a formatting failure, and the failure is common enough to be worth
    recovering: on `inc-3c81b1245d19` seq 6 both carried causes came back with an empty
    citation list and the string ``[cite_again: record_seq: 4, rule: reference_lost]``
    inside the statement, so two conclusions that WERE supported by the record — the rule,
    the capture and the management status were all legal refs — were published as
    ``unsupported``.

    Marked in the citation's note, because a reader deciding how much to trust a line is
    entitled to know that the analyst named the evidence in prose and the validator
    matched it.
    """
    note_ids = {note.doc_id for note in material.notes}
    tools = material.measured
    out: List[Citation] = []
    # Longest first, so that a ref which contains another (a tool name inside a longer
    # one) is credited to the one the model actually wrote.
    for ref in sorted(material.refs, key=lambda r: (-len(r), r)):
        if len(ref) < _SALVAGE_MIN_LEN:
            continue
        if any(c.ref == ref for c in out):
            continue
        if re.search(rf"(?<![\w.-]){re.escape(ref)}(?![\w-])", text):
            out.append(Citation(_kind_for(ref, note_ids, tools), ref,
                                "named in the statement, not in the citation list"))
        if len(out) >= _SALVAGED_MAX:
            break
    return out


def _kind_for(ref: str, note_ids: set, tools: set) -> Provenance:
    """Provenance from what the ref points at, never from what the model called it."""
    if ref in note_ids:
        return Provenance.RETRIEVED
    if ref in tools:
        return Provenance.MEASURED
    return Provenance.OBSERVED


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _args_used(envelope: Envelope, tool: str) -> Dict[str, Any]:
    """The arguments this incident last measured something with, for one tool.

    A re-measurement has to be the SAME measurement: a capture on another port, or another
    daemon's service state, answers a different question and settles nothing about the
    cause it was asked for. The analyst cannot fill a device argument itself — which of
    the incident's devices a given tool accepts is the station's business, published in
    its tool list — so the arguments come from the call that produced the citation.

    Nothing is invented when there is no such call: an empty argument is refused by the
    server, which says in the refusal which device it wanted, and that refusal is in the
    bundle for the model and the report to read.
    """
    for bundle in reversed(envelope.bundles):
        for item in reversed(bundle.items):
            if item.tool == tool and item.status not in BLIND_STATUSES:
                return dict(item.args)
    return {}


def _at(view: View, cap_bytes: int) -> View:
    """The same view under a tighter budget: same priorities, less room."""
    return replace(view, cap_bytes=cap_bytes)


def _lost(rendered: Mapping[str, Any]) -> frozenset:
    """Which field paths a rendering gave up, off its own receipt."""
    return frozenset(rendered.get("_view", {}).get("dropped") or ())


def _held(level: int, whole_bytes: int, floor_bytes: int) -> int:
    """What one part of a prompt may cost at this level: never more than it costs whole,
    never less than its floor. Both ends matter — a level above a part's whole size buys it
    nothing and makes the search longer, and a level below its floor would send something
    not worth reading in place of dropping it outright."""
    return max(min(level, whole_bytes), floor_bytes)


def _whole_sizes(material: Material) -> Dict[str, int]:
    """What each part of a prompt costs rendered whole — the biggest bundle for the
    bundles, because they share one cap."""
    def size(rendered: Any) -> int:
        return len(dumps(rendered).encode("utf-8"))
    return {"record": size(render(material.observation, _at(ANALYST_VIEW, _WHOLE))),
            "bundle": max((size(render(b, _at(BUNDLE_VIEW, _WHOLE)))
                           for b in material.bundles), default=0),
            "earlier": size({"earlier_in_this_incident":
                             _earlier(material.earlier, _WHOLE)[0]})
            if material.earlier else 0}


def _trims(payload: str) -> Tuple[str, ...]:
    """What a prompt left out, in words, off the receipts it carries.

    Each rendered part says what it lost; this reads those receipts back out of the exact
    text that was sent, so the report cannot describe a different prompt from the one the
    analyst answered. A whole prompt yields nothing.
    """
    try:
        sent = json.loads(payload)
    except ValueError:
        return ()
    out: List[str] = []
    dropped = (sent.get("record") or {}).get("_view", {}).get("dropped") or ()
    if dropped:
        out.append(f"the record without {', '.join(f'`{p}`' for p in dropped)}")
    bundles = sent.get("evidence") or []
    shortened = sum(1 for b in bundles if b.get("_view", {}).get("shortened"))
    if shortened:
        out.append(f"the tool summaries shortened in {shortened} of {len(bundles)} "
                   f"evidence bundle(s)")
    held_back = sent.get("earlier_in_this_incident_not_shown") or 0
    if held_back:
        out.append(f"{held_back} earlier finding(s) of this incident left out")
    return tuple(out)


def _within(room: int, payload: str) -> int:
    """The cap that would have fitted this payload into ``room`` bytes of request body.

    A cap is in the payload's own bytes and the room is in escaped ones, so the two are
    not the same currency: the exchange rate is how much THIS payload grew when it was
    serialized into the body, which is measured here rather than assumed. A record that is
    mostly quoted log lines escapes differently from one that is mostly numbers, and the
    ratio ran between 1.08 and 1.13 across the 2026-09-21 store.
    """
    own = max(len(payload.encode("utf-8")), 1)
    grew = max(wire_cost(payload), own) / own
    return int(room / grew)


def _notes_fitting(material: Material, room_bytes: int) -> List[Dict[str, str]]:
    """As much precedent as ``room_bytes`` of prompt will actually hold.

    ``notes_within`` budgets the note TEXT; what a prompt pays for is the serialized
    object — each note's id, its title, the quoting and any escaped character. That
    difference is small and it is not zero, so it is measured on the same serializer the
    prompt uses rather than allowed for with a guess.

    The descent is by a fixed step and not by the overage, because an excerpt is cut on a
    line boundary and can come back slightly LONGER than the budget asked for. Taking off
    exactly what the last attempt was over then buys the same excerpt again, one byte
    cheaper each pass — which is how a prompt with 650 B free in it ended up carrying no
    note at all. A step of ``_NOTE_FIT_STEP`` crosses a boundary; the loop runs until a
    note fits or there is no room for one, and each pass is a serialization of three short
    strings.
    """
    budget = min(NOTES_BYTES, room_bytes)
    while budget >= MIN_NOTE_BYTES:
        notes = material.notes_within(budget)
        if not notes:
            return []
        cost = len(dumps({"notes": notes}).encode("utf-8"))
        if cost <= room_bytes:
            return notes
        budget -= max(cost - room_bytes, _NOTE_FIT_STEP)
    return []


def _pick(envelope: Envelope, seq: Optional[int]) -> Optional[Observation]:
    if seq is None:
        return envelope.latest
    return next((o for o in envelope.observations if o.record_seq == seq), None)


def _timeline(observation: Observation,
              bundles: Sequence[EvidenceBundle]) -> Tuple[str, ...]:
    """What happened, in the log's clock, from the documents alone.

    A tool whose timestamp is not on this log's clock is left off rather than sorted
    into it by a number that means something else; the report says that separately.
    """
    events: List[Tuple[float, str]] = [
        (f.since_mono_s, f"{f.rule} on {f.process} became true "
                         f"({f.severity.value})") for f in observation.findings]
    events += [(f.since_mono_s, f"{f.rule} on {f.process} had been true and cleared")
               for f in observation.cleared]
    events += [(item.started_mono_s, f"{item.tool} ran: {item.status.value}")
               for bundle in bundles for item in bundle.items
               if on_the_same_clock(observation, item.started_mono_s)]
    # The end of the fault is an event of it. Without this line a closed record's
    # timeline stops at the last onset and reads as an incident still running.
    if observation.recovered_mono_s is not None:
        span = observation.recovered_mono_s - observation.onset_mono_s
        events.append((observation.recovered_mono_s,
                       f"the last finding stopped being true — the fault had lasted "
                       f"{span:.0f} s"))
    return tuple(f"{when:.1f} s: {what}" for when, what in sorted(events))


_STAMP = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s\b")


def _ordered(entries: Iterable[str]) -> Tuple[str, ...]:
    """A timeline in the order the events happened, whatever order the model wrote them.

    A model asked for a timeline lists the events in the order it thought of them, which
    is by importance: on the record this was written for, ptp4l "loses reference" at
    160760.5 s two lines above "fails to reach servo state" at 160752.9 s. A reader takes
    a timeline's order as the order of events — that is what a timeline is — and reads a
    consequence as the thing that came first.

    Only entries that state a time can be placed. The rest keep their relative order at
    the end, because inventing a position for them would be the same mistake.
    """
    stamped: List[Tuple[float, int, str]] = []
    loose: List[str] = []
    for index, entry in enumerate(entries):
        match = _STAMP.match(entry)
        if match:
            stamped.append((float(match.group(1)), index, entry))
        else:
            loose.append(entry)
    return tuple([entry for _, _, entry in sorted(stamped)] + loose)


#: How much of one earlier finding may ride along: the rule, the daemon, when, and its
#: numbers. Trimmed per value rather than per entry so that every finding keeps every
#: field name — a field list with holes in it reads as a measurement that was not taken.
_EARLIER_VALUE_CHARS = 80


def _earlier(entries: Sequence[Tuple[int, Finding]],
             cap_bytes: int) -> Tuple[List[Dict[str, Any]], int]:
    """The incident's own history, small enough to sit next to the record.

    Earliest first and cut from the END, because a cause precedes its consequences: the
    event this incident began with is the one a later record cannot reconstruct, and the
    later ones are what the station was doing about it.

    Bounded in bytes as well as in entries, for a prompt that something has made smaller
    than whole. Nothing here is shortened and the count of what did not fit is returned
    instead, so the prompt can say so: a finding with holes in its fields reads as a
    measurement that was not taken, and one silently missing reads as an incident that
    began where the list starts.

    There are deliberately no ``evidence_refs``. A ref is numbered per record — ``e3`` is a
    different log line in every one of them — and this record's ledger is what the validator
    checks a citation against, so carrying another record's refs here offered a citation
    that passes validation and points at an unrelated line. What crosses records is the rule
    id, which the task prompt says to cite these by.
    """
    kept: List[Dict[str, Any]] = []
    for seq, finding in entries:
        kept.append({"record_seq": seq,
                     "rule": finding.rule,
                     "process": finding.process,
                     "severity": finding.severity.value,
                     "since_mono_s": finding.since_mono_s,
                     "still_true_then": finding.still_true,
                     "fields": {name: str(value)[:_EARLIER_VALUE_CHARS]
                                for name, value in sorted(finding.fields.items())}})
        # Measured with the key the prompt will carry it under, because that key and the
        # brackets around the list are part of what the budget pays for.
        if len(kept) > 1 and len(dumps({"earlier_in_this_incident": kept})
                                 .encode("utf-8")) > cap_bytes:
            kept.pop()
            break
    return kept, len(entries) - len(kept)


def _prior(material: Material) -> List[Dict[str, Any]]:
    """The incident's earlier conclusions, with the refs that are still citable.

    ``cite_again`` is the part that makes this usable rather than a trap. An evidence ref
    is numbered per record — ``e1`` is a different log line in every one of them — so a
    cause carried forward with its original citations would cite whatever happens to be
    ``e1`` here. What survives across records is what is stable: a rule id, a tool name,
    an abstention code. Those are intersected with the refs this record actually allows,
    so the model is told which half of its earlier reasoning it may lean on again.
    """
    allowed = material.refs
    out: List[Dict[str, Any]] = []
    for prior in material.prior:
        entry: Dict[str, Any] = {
            "record_seq": prior.record_seq,
            "record_severity": prior.severity.value,
            "hypothesis": prior.cause.statement,
            "confidence": prior.cause.confidence,
            "cite_again": [c.ref for c in prior.cause.citations if c.ref in allowed]}
        if prior.at_peak:
            entry["was_the_worst_record_of_this_incident"] = True
        if prior.cause.discriminator:
            entry["discriminator"] = prior.cause.discriminator
        out.append(entry)
    return out


def _generated_at(observation: Observation) -> Optional[float]:
    """The analyst's own clock, but only when it is the station's clock.

    A monotonic time from a different machine sitting next to the station's timestamps
    is an invitation to subtract them. Comparing boot ids first is cheap, and where they
    differ the field is simply absent — the report says which record it is about, which
    is what a reader actually needs.
    """
    if clock.boot_id() != observation.timebase.boot_id:
        return None
    now = clock.uptime_s()
    return None if now is None else round(now, 3)


def _severity(value: Any, fallback: Severity) -> Severity:
    try:
        return Severity(str(value).strip().lower())
    except ValueError:
        return fallback


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())[:MAX_SENTENCE]


def _list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _first_line(text: str) -> str:
    return text.splitlines()[0] if text else ""
