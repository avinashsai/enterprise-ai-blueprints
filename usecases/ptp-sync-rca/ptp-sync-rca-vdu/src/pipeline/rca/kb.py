# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""What somebody already knows about PTP, as files, retrieved by what a record says.

The retrieval key is not the record's prose — it is the codes. A rule id and an
abstention code are stable, small, and mean the same thing on every station, so a note
filed under ``reference_lost`` is found by every incident with that finding regardless
of how the headline was worded. Embedding-based retrieval needs a service, a model and a
corpus; this needs a directory. Where that service does exist, ``erag.py`` implements the
same ``KnowledgeBase`` seam over it and ``ChainKb`` runs both — the codes are still what
the query is built from.

WHAT A NOTE IS NOT. It is not evidence about the station being analysed. A note says
what happened somewhere else, and the analyst is required to cite it as ``retrieved``
so that a reader can see the difference between a measurement and a precedent. That
distinction is the whole reason retrieval is safe to use on a small model.
"""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from ..contracts import KbSearch

#: How much of a note travels into a prompt. Two agents share one budget and a long
#: note crowds out the measurements it is supposed to help interpret.
EXCERPT_BYTES = 900

#: How many of a record's unusual log lines go into the sentence a retriever embeds. The
#: daemon's own words are the strongest key a support case can be found by — a case quotes
#: the line its station printed — and three is enough for the departures of one incident
#: without the query turning into a log.
RETRIEVAL_LINES = 3
RETRIEVAL_LINE_CHARS = 120
#: How many of a record's rules are described to a retriever, worst first. A record late in
#: a long incident carries seven, and seven detector definitions in one sentence embed as
#: "a PTP problem" — the same vector for every incident — with the daemons' lines cut off.
RETRIEVAL_RULES = 3

#: Which census verdicts make a line worth searching precedent for: the ones that say the
#: daemon departed from its own habits. ``steady`` lines are what every healthy station says.
_UNUSUAL = ("new", "unseen_before", "faster")

#: What a match is worth, by channel. A rule id and an abstention code are the record's own
#: vocabulary: a note filed under the rule that fired is about this incident. A tag is a
#: noun somebody chose, and the nouns that match most often are the ones EVERY record on a
#: station carries — the daemon names, the interface name — so the soft side is capped below
#: a single structural match and can only order notes, never outrank the structure.
#:
#: Measured before the cap, on the 2026-09-21 replay store: a note tagged ``ptp4l, phc2sys``
#: scored 2.0 + 2.0 on every record this pipeline produces, which TIED with the note that
#: matched the rule that fired, and the tie broke alphabetically by filename. The winner was
#: a note about a daemon restart, in every prompt of a case whose fault was a second daemon
#: steering the clock, ahead of the two notes filed under that case's own rules.
STRUCTURAL_SCORE = 4.0
TAG_SCORE = 1.0
SOFT_SCORE_CAP = 3.0

_HEADER = re.compile(r"^(?P<key>rules|codes|tags|title):\s*(?P<value>.*)$", re.I)
_WORD = re.compile(r"[a-z0-9_]{3,}")

#: Where a sentence ends: a stop, any quote or bracket closing around it, then a space or a
#: line end. ``**Holdover.**`` is a label, not a sentence, so ``*`` does not close one.
_SENTENCE_END = re.compile(r"[.!?][\"'`)\]]*(?=\s|$)")
_NOT_AN_END = ("e.g.", "i.e.", "vs.", "cf.")
#: What an excerpt must not end on: a heading, or a lead-in whose list was cut off.
_DANGLING = re.compile(r"^\s*(?:#{1,6}\s.*|.*:|[-*]\s*|\s*)$")


@dataclass(frozen=True)
class KbDoc:
    doc_id: str
    title: str
    body: str
    rules: Tuple[str, ...] = ()
    codes: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    score: float = 0.0
    #: Which knowledge base returned it, by that knowledge base's name. Set by the one that
    #: answered, so a report can say where a precedent came from without parsing its id.
    kb: str = ""

    def excerpt(self, limit: int = EXCERPT_BYTES) -> str:
        """The note's head, cut where a sentence ends so no claim is half-quoted.

        Notes are hard-wrapped, so a line boundary is usually the middle of a sentence. Cut
        there, the note on an unanswered ``phc2sys`` handshake reached the model as
        "`ptp4l` answers only", and a retrieved case as its next heading with nothing
        under it. The cut backs off to the last sentence end, then drops a heading or a
        lead-in ("What separates them:") left with nothing under it. Where that would give
        up more than half the budget, the cut is on a line; a first line longer than the
        whole budget, one long retrieved paragraph, is cut on a word.
        """
        raw = self.body.encode("utf-8")
        if len(raw) <= limit:
            return self.body
        cut = raw[:limit].decode("utf-8", "ignore")
        floor = len(cut) // 2
        lines = cut[:cut.rstrip("\n").rfind("\n")] if "\n" in cut.rstrip("\n") else ""
        for head in (_undangled(_to_sentence(cut)), _undangled(lines)):
            if len(head) >= floor:
                return head + "\n[note trimmed]"
        words = cut[:cut.rfind(" ")] if " " in cut else cut
        return words.rstrip(" ,;:") + " …\n[note trimmed]"


def _to_sentence(text: str) -> str:
    """``text`` up to its last complete sentence, or ``""`` when none ends in it."""
    ends = [m.end() for m in _SENTENCE_END.finditer(text)
            if not text[:m.end()].lower().endswith(_NOT_AN_END)]
    return text[:ends[-1]] if ends else ""


def _undangled(text: str) -> str:
    """``text`` without the heading or lead-in its cut left with nothing under it."""
    lines = text.rstrip().splitlines()
    while lines and _DANGLING.match(lines[-1]):
        lines.pop()
    return "\n".join(lines).rstrip()


@dataclass(frozen=True)
class Lookup:
    """What one retrieval returned, and how every knowledge base behind it answered."""

    docs: Tuple[KbDoc, ...] = ()
    searches: Tuple[KbSearch, ...] = ()


class KnowledgeBase(Protocol):
    name: str

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[KbDoc]:
        ...


def lookup(kb: Any, rules: Sequence[str], codes: Sequence[str],
           words: Sequence[str] = (), limit: int = 3, text: str = "") -> Lookup:
    """Search one knowledge base and account for its answer. Never raises.

    ``text`` is the record described in words, for a knowledge base that retrieves by
    meaning; one that files notes by code ignores it. A knowledge base that only has
    ``search`` — anything written against the older seam — is asked that way and its
    answer is accounted for here, so no implementation has to know about reports.
    """
    name = str(getattr(kb, "name", type(kb).__name__))
    if isinstance(kb, NoKb):
        return Lookup()
    own = getattr(kb, "lookup", None)
    try:
        if callable(own):
            return own(rules, codes, words, limit=limit, text=text)
        docs = tuple(replace(doc, kb=doc.kb or name)
                     for doc in kb.search(rules, codes, words, limit))
    except Exception as exc:                    # a note is never worth a report
        return Lookup((), (KbSearch(name, _filed_under(rules, codes), 0,
                                    f"{type(exc).__name__}: {exc}"),))
    return Lookup(docs, (KbSearch(name, _filed_under(rules, codes), len(docs)),))


def _filed_under(rules: Sequence[str], codes: Sequence[str]) -> str:
    """The query a code-filed knowledge base answers, said the way a reader can check."""
    terms = [*rules, *(c for c in codes if c not in rules)]
    return ("notes filed under " + ", ".join(terms)) if terms else ""


class FileKb:
    """A directory of markdown notes with a short header block.

        title: what this note is about
        rules: reference_lost, lock_lost
        codes: no_announce_data
        tags: grandmaster, switch, vlan
        ---
        body, in whatever prose the author likes

    Human-authored and human-editable on purpose: the people who know why a station
    behaves this way are not going to maintain a schema, and a note nobody updates is
    worse than no note.

    TWO THINGS ASKED OF AN AUTHOR, both of them consequences of the prompt budget rather
    than house style:

    - Lead with the mechanism. A note travels into a prompt as its first bytes — see
      ``KbDoc.excerpt`` and ``MIN_NOTE_BYTES`` — so the tail is what a busy incident cuts.
      One note here was written applicability-first, its 400-byte share was spent entirely
      on how to tell whether the note applied, and the sentence naming the mechanism was
      cut on every record of the case it was written for.
    - Tag what narrows, not what is always true. A tag matches against the record's own
      nouns, so ``ptp4l`` and ``phc2sys`` match every incident this pipeline will ever
      produce and a specific interface name matches one host. The soft cap keeps such tags
      from outranking the rule that fired; it cannot make them informative.
    """

    def __init__(self, root: str, name: str = "") -> None:
        self.root = os.path.abspath(root)
        self.name = name or f"files:{os.path.basename(self.root)}"
        self.docs: Dict[str, KbDoc] = {}
        self.reload()

    def reload(self) -> int:
        self.docs = {}
        for filename in sorted(_listdir(self.root)):
            if not filename.endswith((".md", ".txt")):
                continue
            doc = _parse(os.path.join(self.root, filename))
            if doc is not None:
                self.docs[doc.doc_id] = doc
        return len(self.docs)

    def get(self, doc_id: str) -> Optional[KbDoc]:
        return self.docs.get(doc_id)

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[KbDoc]:
        """Score by code overlap first, tags and prose only as a tie-break.

        A note that names the rule that fired is relevant; a note that happens to share
        the word "offset" with every PTP document ever written is not, so prose can only
        order notes that already matched on something structural.

        Tags qualify a note on their own — that is how a note about a grandmaster or a
        switch is ever found — but they are pooled with prose under one cap that is
        smaller than a single structural match, because the tags that match are the words
        a record always carries: its daemons, its interfaces, its configured domain. A
        note tagged with two daemon names would otherwise be retrieved for every incident
        on the station, at a score that ties the note filed under the rule that fired.

        A TIE IS BROKEN BY WHICH TERM MATCHED, in the order the caller asked for them —
        ``terms_for`` puts the record's worst finding first — and then by how much of the
        note's own filing this record accounts for, and only then by filename. Two notes
        filed under two different rules of the same record score identically, the prompt
        budget fits the first one or two, and the caller is the only party that knows which
        of its findings is the one to read about. Filename order knew nothing.

        The second key is precision, and it is what separates two notes filed under the SAME
        rule. Filing a note under four rules and three codes is a claim that it applies to
        all of them; a record that holds one of the seven is retrieving it on its weakest
        claim, while a note filed under exactly the rule that fired is about this incident and
        nothing else. Measured on the 2026-09-11 replay, case m06: ``samples_stopped`` retrieves
        both ``daemon-restart-mid-fault`` (two rules, one code, one of them present) and
        ``phc2sys-handshake-unanswered`` (that rule alone) at 6.5, the alphabet put the broad
        one first on all six records, and the narrow one — the only document either agent was
        offered that named the mechanism behind the fault — was dropped for the prompt budget.
        Recall still outranks precision: a note matching two of the record's terms scores 8.0
        and this key never sees it.
        """
        wanted_rules = {r.lower() for r in rules}
        wanted_codes = {c.lower() for c in codes}
        wanted_words = {w.lower() for w in words}
        # Asked-for position, rules before codes: a rule has a severity behind it and a code
        # does not, so the ordering the caller could put meaning into goes first.
        where = {r.lower(): i for i, r in enumerate(rules)}
        where.update({c.lower(): len(rules) + i for i, c in enumerate(codes)
                      if c.lower() not in where})
        last = len(where)
        hits: List[Tuple[int, float, KbDoc]] = []
        for doc in self.docs.values():
            hit_rules = {r.lower() for r in doc.rules} & wanted_rules
            hit_codes = {c.lower() for c in doc.codes} & wanted_codes
            structural = STRUCTURAL_SCORE * (len(hit_rules) + len(hit_codes))
            soft = TAG_SCORE * len(wanted_words & {t.lower() for t in doc.tags})
            if structural <= 0 and soft <= 0:
                continue
            overlap = wanted_words & set(_WORD.findall(doc.body.lower()))
            score = structural + min(SOFT_SCORE_CAP, soft + 0.25 * len(overlap))
            first = min((where[term] for term in hit_rules | hit_codes), default=last)
            filed = len(set(doc.rules) | set(doc.codes)) or 1
            precision = (len(hit_rules) + len(hit_codes)) / filed
            hits.append((first, precision,
                         KbDoc(doc.doc_id, doc.title, doc.body, doc.rules, doc.codes,
                               doc.tags, round(score, 2), kb=self.name)))
        hits.sort(key=lambda hit: (-hit[2].score, hit[0], -hit[1], hit[2].doc_id))
        return [doc for _, _, doc in hits[:limit]]

    def lookup(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3, text: str = "") -> Lookup:
        docs = tuple(self.search(rules, codes, words, limit))
        return Lookup(docs, (KbSearch(self.name, _filed_under(rules, codes), len(docs)),))


class NoKb:
    """No knowledge base. Named rather than ``None`` so a report can say so."""

    name = "none"

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[KbDoc]:
        return []

    def lookup(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3, text: str = "") -> Lookup:
        return Lookup()


class ChainKb:
    """Several knowledge bases behind one seam, taken one note at a time from each.

    Round-robin rather than sorted, because the scores are not the same quantity: a
    ``FileKb`` score counts code overlap and a retriever's is a reranker's opinion, so
    ordering them together would be arithmetic on two different units. Interleaving
    keeps the guarantee that actually matters — a rich corpus cannot crowd out the local
    note somebody wrote for this station.
    """

    def __init__(self, parts: Sequence["KnowledgeBase"]) -> None:
        self.parts = [part for part in parts if not isinstance(part, NoKb)]
        self.name = "+".join(part.name for part in self.parts) or "none"

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[KbDoc]:
        pools = [list(part.search(rules, codes, words, limit)) for part in self.parts]
        return _interleave(pools, limit)

    def lookup(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3, text: str = "") -> Lookup:
        """Every part asked for ``limit`` notes, the answers interleaved, every search kept.

        A part that failed still leaves its search in the answer, with the reason — that is
        how a report can tell "the corpus had nothing" from "the corpus was not reachable".
        """
        answers = [lookup(part, rules, codes, words, limit, text) for part in self.parts]
        return Lookup(tuple(_interleave([list(a.docs) for a in answers], limit)),
                      tuple(search for a in answers for search in a.searches))


def _interleave(pools: Sequence[List[KbDoc]], limit: int) -> List[KbDoc]:
    out: List[KbDoc] = []
    seen = set()
    for row in itertools.zip_longest(*pools):
        for doc in row:
            if doc is None or doc.doc_id in seen:
                continue
            seen.add(doc.doc_id)
            out.append(doc)
            if len(out) >= limit:
                return out
    return out


def terms_for(observation) -> Tuple[List[str], List[str], List[str]]:
    """The retrieval key of one record: its rules, its codes, and a few nouns.

    Taken from the record's structure rather than from its headline, so retrieval does
    not drift when the wording of a headline changes.

    THE RULES COME BACK WORST FIRST, and earliest first among equals, because the order is
    not cosmetic: two notes that both match one rule score the same, only the first few
    notes fit a prompt's budget, and something has to decide which. Alphabetical order
    decided it before this, which is a property of a filename. A rule carries a severity and
    an onset, so the record can say which of its own findings is the one to read precedent
    about. Measured on the 2026-09-11 replay, case m06: the note filed under the critical
    ``samples_stopped`` was retrieved and then dropped for the prompt budget in favour of one
    filed under a warning ``daemon_restarted``, on every record of the case, and the dropped
    note was the only document either agent was offered that named the mechanism behind the
    fault. Nothing here ranks the NOTES — ``FileKb.search`` still scores them — this only
    says which of the record's own findings it is answering first.
    """
    graded = [*observation.findings, *observation.cleared]
    worst_first: Dict[str, Tuple[int, float, str]] = {}
    for f in graded:
        key = (-f.severity.rank, f.since_mono_s, f.rule)
        if f.rule not in worst_first or key < worst_first[f.rule]:
            worst_first[f.rule] = key
    rules = sorted(worst_first, key=lambda rule: worst_first[rule])
    codes = sorted({a.code.value for a in observation.abstentions})
    words = sorted({*observation.scope.processes, *observation.scope.interfaces,
                    *(str(v) for v in observation.scope.reported_config.values())})
    return rules, codes, [w for w in words if len(w) >= 3][:12]


def describe(observation, limit: int = 900) -> str:
    """The record in words, for a knowledge base that retrieves by meaning rather than code.

    A retriever embeds a sentence, and the sentence the old query gave it — the rule ids
    spelled out and then the station's own interface names and configured domain — was the
    same few words for every incident on one station. It found the same two cases for 121
    of 150 reports, in which nothing the station had actually said took part.

    Three things go in, all read off the record's structure, none of them a verdict:

    - what each finding measures, worst first, in the words the rule was registered with
      (``RuleSpec.measures``) — the fault class, not this station's instance of it;
    - which of the daemons' questions could not be answered (the abstention codes that
      describe the station rather than the detector's own limits);
    - the lines the daemons wrote that departed from their own habits, as they wrote them,
      with the numbers, clock ids and device names taken out. This is the part that finds
      precedent for an anomaly no rule reads — a support case quotes the line its station
      printed, and ``clockcheck: clock jumped forward`` is found by those words, not by any
      rule id.

    Device names are removed rather than kept: an interface name is what this host calls a
    port, and in a corpus of other people's stations it only ever matches by accident.
    """
    scope = observation.scope
    daemons = ", ".join(scope.processes)
    lead = ("PTP time synchronisation problem on a linuxptp station"
            + (f" ({daemons})." if daemons else "."))
    sentences: List[str] = []
    graded = [*observation.findings, *observation.cleared]
    worst: Dict[str, Any] = {}
    for f in sorted(graded, key=lambda f: (-f.severity.rank, f.since_mono_s, f.rule)):
        worst.setdefault(f.rule, f)
    for rule, f in list(worst.items())[:RETRIEVAL_RULES]:
        measures = _gist(_MEASURES().get(rule, ""))
        said = f"{f.process} {_words(rule)}" if f.process else _words(rule)
        sentences.append(f"{said}: {measures}." if measures else f"{said}.")
    station_facts = sorted({_words(a.code.value) for a in observation.abstentions
                            if a.code.value not in _DETECTOR_LIMITS})
    if station_facts:
        sentences.append("Could not be measured: " + ", ".join(station_facts) + ".")
    lines = _unusual_lines(observation)
    if lines:
        sentences.append("The daemons wrote: " + "; ".join(lines) + ".")
    if not sentences:
        return ""
    text = lead
    for sentence in sentences:
        if len(text) + 1 + len(sentence) > limit:
            break
        text += " " + sentence
    return text


#: Abstention codes that say what the detector could not do, not what the station did. A
#: short baseline is a property of when the monitor started; a precedent cannot explain it.
_DETECTOR_LIMITS = frozenset({"baseline_too_short", "signal_not_in_profile",
                              "unrecognised_format"})

_STAMP = re.compile(r"\[\s*[\d.]+\s*\]:?\s*")
_PARENTHESISED = re.compile(r"\s*\([^()]*\)")
_CLOCK_ID = re.compile(r"\b[0-9a-f]{6}\.[0-9a-f]{4}\.[0-9a-f]{6}(?:-\d+)?\b", re.I)
_NUMBER = re.compile(r"(?<![\w/])[+-]?\d+(?:\.\d+)?(?![\w.])")
_SPACE_BEFORE = re.compile(r"\s+([:,;!?])")


def _unusual_lines(observation) -> List[str]:
    """The daemons' own words for what changed, most unusual first, at most a few."""
    device_names = sorted({*observation.scope.interfaces, *observation.scope.pci_addresses},
                          key=len, reverse=True)
    picked: List[str] = []
    seen = set()
    for wanted in (_UNUSUAL, ("stopped",)):
        for entry in observation.wrote:
            if entry.versus_baseline not in wanted or len(picked) >= RETRIEVAL_LINES:
                continue
            plain = _plain(entry.example or entry.shape, device_names)
            if not plain or (entry.process, plain) in seen:
                continue
            seen.add((entry.process, plain))
            verb = "stopped writing" if entry.versus_baseline == "stopped" else "wrote"
            picked.append(f'{entry.process} {verb} "{plain}"' if entry.process
                          else f'"{plain}"')
    return picked


def _plain(line: str, device_names: Sequence[str] = ()) -> str:
    """One log line with what only this station would say taken out of it."""
    head = [m for m in _STAMP.finditer(line) if m.start() < 100]
    text = line[head[-1].end():] if head else line
    for name in device_names:
        if name:
            text = text.replace(name, "")
    text = _PARENTHESISED.sub("", text)
    text = _CLOCK_ID.sub("", text)
    text = _NUMBER.sub("", text)
    text = _SPACE_BEFORE.sub(r"\1", " ".join(text.split()))
    text = text.strip(" :,;=-")
    return text[:RETRIEVAL_LINE_CHARS].rstrip() if len(text) >= 4 else ""


def _gist(measures: str) -> str:
    """A rule's definition up to its first qualification, when that is still a phrase.

    ``time since the last proof that a master is being followed, counted in announce cycles
    rather than in seconds`` says how the detector counts; only the first clause is about
    the station, and only the station's side is in anybody else's case notes. A first
    clause too short to mean anything on its own (``an offset that moved``) keeps the rest.
    """
    head = measures.split(",", 1)[0].strip()
    return head if len(head.split()) >= 5 else measures


def _words(code: str) -> str:
    return str(code).replace("_", " ").strip()


def _MEASURES() -> Dict[str, str]:
    """What each registered rule measures, by id, read from the registry when asked.

    Read lazily and from the registry itself, so a rule added tomorrow is described in its
    own words the day it is registered and nothing here has to learn its name.
    """
    from ..detect.rules import RULES
    return {spec.id: spec.measures.strip().rstrip(".") for spec in RULES}


def _parse(path: str) -> Optional[KbDoc]:
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    header, _, body = text.partition("\n---")
    fields: Dict[str, List[str]] = {}
    leftover: List[str] = []
    for line in header.splitlines():
        match = _HEADER.match(line.strip())
        if match:
            key = match.group("key").lower()
            fields[key] = [part.strip() for part in match.group("value").split(",")
                           if part.strip()]
        elif line.strip():
            leftover.append(line)
    doc_id = os.path.splitext(os.path.basename(path))[0]
    title = (fields.get("title") or [""])[0] or doc_id
    return KbDoc(doc_id=doc_id, title=title,
                 body=(body or "\n".join(leftover)).strip() + "\n",
                 rules=tuple(fields.get("rules", ())),
                 codes=tuple(fields.get("codes", ())),
                 tags=tuple(fields.get("tags", ())))


def _listdir(path: str) -> List[str]:
    try:
        return os.listdir(path)
    except OSError:
        return []
