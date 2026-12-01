# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The deliverable: one incident as markdown somebody can read at 3 a.m.

Written for a specific reader — an engineer who has just been paged, does not know this
station, and has about ninety seconds before deciding what to touch. Everything about the
layout follows from that.

*The verdict is the first line and the next action is above the evidence.* A report that
buries "check whether the grandmaster is still transmitting" under a table of counters is
a report that gets skimmed and abandoned.

*Every claim carries where it came from, inline.* `observed` is a line the daemon wrote,
`measured` is a tool run on the station, `retrieved` is somebody else's ticket, and
`inferred` is the analyst reasoning. A reader who cannot see that difference cannot
calibrate the report, and the fourth one is the one that gets a station rebooted for
nothing.

*What was NOT measured gets its own section.* This is the part a summary normally loses.
A tool that was denied, a check that ran out of budget, a record trimmed to fit a prompt
— each of those is a hole in the analysis, and an unstated hole reads exactly like a
clean result.

*Precedent is shown, and shown as precedent.* What the knowledge bases answered — the
question each was asked, every note it returned, which ones the analyst read, what it made
of each and which cause leans on it — has a section of its own, named in the header. It
sits below the next steps and never above them: the notes quote OTHER stations' root
causes, and the region above the next steps is where this report makes its own claims.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts import (BLIND_STATUSES, CONFIDENCE, FRAME_UNKNOWN, Cause, Citation,
                         Envelope, EvidenceBundle, IncidentState, KbUse,
                         Observation, PriorCause, Provenance, Report, on_the_same_clock,
                         unusable)
from ..detect.rules import open_questions
from ..detect.vocab import departure_of, split_companion
from .analyst import UNANSWERED
from .mediator import PRODUCER as LOOPBACK_PRODUCER
from ..sim import is_simulated

_CONFIDENCE_NOTE = {
    "unsupported": "nothing in this incident supports it — the analyst thought it anyway",
}

#: How many causes from earlier records of the same incident a report carries forward.
#: Three because they are ranked — the strongest diagnosis first — and the fourth-best
#: reading of a fault has never changed what anybody did about it. A cause the header
#: names is quoted whole below it as well, even past these three.
CARRIED_CAUSES = 3

#: How many further ``high`` diagnoses the header names after the one it quotes, each by
#: its opening clause. A high-confidence reading from ANY record of the incident belongs
#: above the fold: on the 2026-09-24 sweep the one that was the fault (m06, record 6:
#: phc2sys in a domain its ptp4l does not use) was quoted only in the history further
#: down, under a header quoting the peak record's ``medium`` guess.
HEADER_ALSO = 3

#: The heading that opens the quoted, superseded readings from earlier in this incident.
#: A constant because anything reading these documents back — a grader above all — has to
#: be able to tell what this document CLAIMS from what it is QUOTING, and a heading
#: reworded here would silently merge the two without failing anything.
CARRIED_HEADING = "### What this incident was diagnosed as while the fault was live"

#: The heading of what the analyst found that its own causes do not explain. A constant for
#: the same reason: a fact that fits no cause is not a cause this report named, and a
#: grader reading the causes back has to be able to stop in front of it.
CONTRADICTIONS_HEADING = "## What does not fit"

#: The heading of the station's driver and firmware builds, and the tool that measures
#: them. A section in every report, gathered or not: a cause read off a station whose ice
#: build nobody wrote down cannot be compared with the next station's, and a report that
#: is silent about it reads the same as one whose station was never asked.
DRIVERS_HEADING = "## Station drivers and firmware"
DRIVERS_TOOL = "ptp_driver_inventory"

#: The heading of the precedent the analyst was given.
KNOWLEDGE_HEADING = "## PTP Knowledge"

#: How the header lines that QUOTE an earlier record of the incident begin. Constants for
#: the reason ``CARRIED_HEADING`` is one: the header holds this document's own verdict and,
#: on a recovered incident, the peak's reading and the other confident ones beside it, and
#: a grader asking what this document claims has to be able to tell the two apart.
WHILE_LIVE_LEAD = "**While the fault was live**"
ALSO_LIVE_LEAD = "**Also named while live**"
NONE_NAMED_LEAD = "**Cause** none named for this record"
QUOTING_LEADS = (WHILE_LIVE_LEAD, ALSO_LIVE_LEAD, NONE_NAMED_LEAD)


def to_markdown(observation: Observation, report: Report,
                bundles: Sequence[EvidenceBundle] = (),
                detail_refs: Sequence[str] = (),
                earlier: Sequence[Tuple[int, "object"]] = (),
                prior: Sequence[PriorCause] = ()) -> str:
    out = _Writer()
    _head(out, observation, report, prior, bundles)
    _causes(out, report, prior, quoted_carried(observation, report, prior))
    _contradictions(out, report)
    _next(out, report, observation)
    _drivers(out, observation, bundles)
    _knowledge(out, report)
    _findings(out, observation, earlier)
    _timeline(out, report, observation)
    _evidence(out, observation, bundles, detail_refs)
    _quoted(out, observation)
    _wrote(out, observation)
    _blind_spots(out, observation, report, bundles)
    _provenance(out, observation, report)
    return out.text()


def from_envelope(envelope: Envelope, seq: Optional[int] = None,
                  detail_refs: Sequence[str] = ()) -> Optional[str]:
    """Markdown for the newest report in an envelope, or for one record's report."""
    reports = [r for r in envelope.reports if seq is None or r.observation_seq == seq]
    if not reports:
        return None
    report = reports[-1]
    observation = envelope.record(report.observation_seq) or envelope.latest
    if observation is None:
        return None
    return to_markdown(observation, report,
                       envelope.bundles_about(observation), detail_refs,
                       envelope.earlier_findings(observation),
                       envelope.earlier_causes(observation))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _head(out: "_Writer", observation: Observation, report: Report,
          prior: Sequence[PriorCause] = (),
          bundles: Sequence[EvidenceBundle] = ()) -> None:
    # The peak belongs in the title, not further down. A record that closes is graded
    # `info` because the station is well NOW, and a title reading "INFO" over a
    # four-minute outage is read as an informational note and filed unread.
    peak = observation.peak_severity
    reached = (f" (peaked {peak.value.upper()})"
               if peak is not None and peak is not report.analyst_severity else "")
    out.line(f"# {report.analyst_severity.value.upper()}{reached} — {observation.headline}")
    out.blank()
    simulated = is_simulated(getattr(observation.attestation, "profile_id", ""))
    if simulated:
        # First, before anything that reads like a station's: every measurement below was
        # rendered by the simulator, and a report pasted into a ticket must say so itself.
        out.line("> **SIMULATED station.** Its daemons, its wire and every measurement "
                 "below were produced by `pipeline.sim` for a demonstration; nothing here "
                 "was read off a real base station.")
        out.blank()
    out.line(f"**Station** `{observation.station}`{' (SIMULATED)' if simulated else ''} "
             f"· **incident** `{report.incident_id}` "
             f"· record seq {report.observation_seq} · {_lifetime(observation, prior)}")
    grade = f"detector **{report.detector_severity.value}**"
    if report.agrees_with_detector:
        grade += " · the analyst agrees"
    else:
        grade += (f" vs analyst **{report.analyst_severity.value}** — "
                  f"{report.disagreement or 'no reason given'}")
    out.line(f"**Grade** {grade} · **analyst** {report.analyst}")
    out.line(_verdict(report, prior))
    live = _while_live(observation, report, prior)
    if live:
        out.line(live)
    also = _also_live(*header_carried(observation, report, prior))
    if also:
        out.line(also)
    out.line(f"**Drivers** {_drivers_line(observation, bundles)} — "
             f"*{DRIVERS_HEADING.lstrip('# ')}* below")
    out.line(f"**PTP Knowledge** {knowledge(report)['line']} — *PTP Knowledge* below")
    out.blank()
    out.line(report.summary)
    out.blank()


def _lifetime(observation: Observation, prior: Sequence[PriorCause] = ()) -> str:
    """The incident's shape in one clause: when it began, and when it stopped.

    A closed record used to read ``**closed** since <onset>``, which is the state now
    beside the time of the opposite state — and the two numbers a reader of a recovered
    incident asks for, when it ended and how long it ran, were nowhere in the header at
    all. They were in a sentence further down, inside a section that only renders when
    there are cleared findings to render.

    The worst record is named whatever the state, because "the fault was worse four records
    ago" is how a reader knows this one is not the whole story. It is read off ``prior``
    when the record itself does not carry it, so that the header and the causes carried
    below cannot name two different worst moments.
    """
    began = (f"{observation.onset_mono_s:.1f} s after boot "
             f"`{observation.timebase.boot_id[:12]}`{_wall(observation)}")
    peak = observation.peak_record_seq
    if peak is None:
        peak = next((p.record_seq for p in prior if p.at_peak), None)
    worst = f", worst at record seq {peak}" if peak is not None else ""
    ended = observation.recovered_mono_s
    if ended is None:
        if observation.state is IncidentState.CLOSED:
            # Closed with no recovery time: a record from a replay that began mid-incident,
            # or one written before the field existed. Both are in the stores, and
            # "closed since <onset>" tells a reader the opposite of what it means.
            return f"**closed** — onset {began}, recovery time not recorded{worst}"
        return f"**{observation.state.value}** since {began}{worst}"
    span = ended - observation.onset_mono_s
    return (f"**{observation.state.value}** — onset {began}, recovered {ended:.1f} s, "
            f"lasted {span:.0f} s{worst}")


def _verdict(report: Report, prior: Sequence[PriorCause] = ()) -> str:
    """The cause, on one line, in the header — above the prose and above the fold.

    The first complaint anybody made about this deliverable was that they could not find
    the root cause in it. It was in the report, two sections down, under a heading; the
    reader had scrolled past a title, a grade and three sentences of summary and had
    stopped looking. A named line that always exists is the fix, and it has to state the
    absence too: "no cause was named" is information, and a missing line is not.
    """
    if report.causes:
        first = report.causes[0]
        more = (f" · {len(report.causes) - 1} more below"
                if len(report.causes) > 1 else "")
        return (f"**Cause** most likely, confidence {_confidence(first)}: "
                f"{first.statement}{more}")
    if prior:
        one = prior[0]
        return (f"{NONE_NAMED_LEAD} — while the fault was live "
                f"(record seq {one.record_seq}, {one.severity.value}, confidence "
                f"**{one.cause.confidence}**): {one.cause.statement}")
    return ("**Cause** none named — nothing in this incident was diagnosed, by this "
            "record or an earlier one. What was measured is below.")


def _while_live(observation: Observation, report: Report,
                prior: Sequence[PriorCause]) -> str:
    """The fault's own diagnosis, in the header of the report that says it is over.

    Only on a record that has recovered, and only when this record named a cause of its
    own — otherwise ``_verdict`` above is already carrying it. This is the line an
    operator asked for by name: a recovered incident whose report says what it WAS. The
    closing record's own cause is about a station that is well by then, and on this
    pipeline's own sweep it was routinely the weaker of the two: "the master became
    unavailable, medium" over the peak record's "ptp4l was moved to domain 37 and the
    master transmits in 24, high" — same incident, same envelope.
    """
    if not prior or not report.causes:
        return ""
    if observation.state is not IncidentState.CLOSED \
            and observation.recovered_mono_s is None:
        return ""
    one = prior[0]
    return (f"{WHILE_LIVE_LEAD} (record seq {one.record_seq}, "
            f"{one.severity.value}, confidence **{one.cause.confidence}**): "
            f"{one.cause.statement}")


def header_carried(observation: Observation, report: Report,
                   prior: Sequence[PriorCause]) -> Tuple[List[PriorCause], int]:
    """The earlier causes the header names, strongest first, and how many more it leaves.

    Nothing while the fault is live and this record has causes of its own: those are the
    current analysis. Otherwise the header quotes ``prior[0]`` — the strongest diagnosis
    this incident was given — and then names every further ``high`` one, up to
    ``HEADER_ALSO``, that is a different claim from everything already above it. One
    confident reading of an incident is often not the only one, and a reader of the header
    was shown the first and never told that others existed.

    "Different" is decided on the opening clause only, by :func:`_diagnosis`: a model
    restating its conclusion keeps the claim and changes the consequence it appends, and
    four records saying "the master for domain 37 stopped transmitting" are one line.
    """
    if not prior:
        return [], 0
    if report.causes and observation.state is not IncidentState.CLOSED \
            and observation.recovered_mono_s is None:
        return [], 0
    said = {_diagnosis(cause.statement) for cause in report.causes}
    said.add(_diagnosis(prior[0].cause.statement))
    named, more = [prior[0]], 0
    for one in prior[1:]:
        claim = _diagnosis(one.cause.statement)
        if one.cause.confidence != CONFIDENCE[0] or claim in said:
            continue
        said.add(claim)
        if len(named) <= HEADER_ALSO:
            named.append(one)
        else:
            more += 1
    return named, more


def quoted_carried(observation: Observation, report: Optional[Report],
                   prior: Sequence[PriorCause]) -> List[PriorCause]:
    """The earlier causes quoted whole: the best ``CARRIED_CAUSES``, and any the header names.

    One function for the markdown and the dashboard drawer, so a cause the header points
    at is always there to be read in full, in either.
    """
    named = header_carried(observation, report, prior)[0] if report is not None else []
    return [one for index, one in enumerate(prior)
            if index < CARRIED_CAUSES or one in named]


def _also_live(named: Sequence[PriorCause], more: int) -> str:
    if len(named) < 2:
        return ""
    items = " · ".join(f"seq {one.record_seq} — {_lead(one.cause.statement)}"
                       for one in named[1:])
    rest = f" · {more} more, by record below" if more else ""
    return f"{ALSO_LIVE_LEAD}, confidence **high**: {items}{rest}"


#: Where a cause statement's opening clause ends. Not before ``_LEAD_MIN`` characters, so
#: that a subject set off by commas ("ptp4l, running in domain 37, cannot …") is not
#: mistaken for the whole claim.
_CLAUSE_END = re.compile(r"[,;]\s|\s[—–]\s|\.\s|\.$")
_LEAD_MIN = 40
_LEAD_MAX = 120

#: Words that do not make two opening clauses different claims. The negations are not in
#: it: "phc2sys is running" and "phc2sys is not running" are opposite findings.
_FILLER = frozenset("a an the of to in on for by at from into with as and or its it that "
                    "this is was were be been being has have had".split())


def _lead(statement: str) -> str:
    """A cause's opening clause: the claim, without the consequence a model appends to it.

    Marked with an ellipsis when anything was cut, because the header quotes it and the
    whole sentence is in the carried section below.
    """
    text = " ".join(statement.split())
    whole = text.rstrip(".")
    head = whole
    for end in _CLAUSE_END.finditer(text):
        if end.start() >= _LEAD_MIN:
            head = text[:end.start()]
            break
    if len(head) > _LEAD_MAX:
        head = head[:_LEAD_MAX].rsplit(" ", 1)[0]
    return head if head == whole else head.rstrip(",;: ") + "…"


def _diagnosis(statement: str) -> frozenset:
    """The words of a cause's opening clause, filler removed: equal means the same claim.

    Set equality, not similarity. A near-match would fold "phc2sys runs in the wrong
    domain, so it stops steering" into "phc2sys was restarted, so it stops steering" as
    readily as it folds a rewording, and the first of those is the m06 fault.
    """
    words = re.sub(r"[^a-z0-9 ]+", " ", _lead(statement).lower()).split()
    return frozenset(word for word in words if word not in _FILLER)


def _causes(out: "_Writer", report: Report,
            prior: Sequence[PriorCause] = (),
            quoted: Optional[Sequence[PriorCause]] = None) -> None:
    out.line("## Probable causes")
    out.blank()
    if not report.causes:
        if prior:
            out.line("None for this record. It was written about a station that had "
                     "already recovered; what this incident was diagnosed as while it "
                     "was still happening is below, unchanged.")
        else:
            out.line("None proposed. The measurements below stand on their own; see "
                     "*Not measured, not known*.")
        out.blank()
    sources = {note["doc_id"]: note["source"] for note in knowledge(report)["notes"]}
    for index, cause in enumerate(report.causes, start=1):
        out.line(f"**{index}. {cause.statement}**  ")
        out.line(f"confidence: {_confidence(cause)}{_frame(cause)}")
        if cause.discriminator:
            out.line(f"- **tells it apart:** {cause.discriminator}")
        for citation in cause.citations:
            out.line(f"- {_citation(citation, sources)}")
        out.blank()
    _carried(out, prior, report.incident_id,
             prior[:CARRIED_CAUSES] if quoted is None else quoted)


def _carried(out: "_Writer", prior: Sequence[PriorCause], incident_id: str,
             quoted: Sequence[PriorCause]) -> None:
    """The diagnosis of this incident from the records that could still see the fault.

    A fault ends; the analysis of it does not travel with the recovery. The closing
    report is the one an operator opens — it is the newest, and it is the one the
    dashboard shows — and it is written from a record whose findings are all cleared and
    whose own tools measured a healthy station. On the 2026-09-11 sweep that report named
    the wrong domain in no incident at all, while the record at the peak of the same
    incident had named it correctly and was sitting in the same envelope.

    Quoted, never merged, and stamped with the record it came from: a carried cause is
    somebody else's reading of an earlier moment, and presenting it as this record's
    conclusion would trade one wrong report for another.
    """
    if not prior:
        return
    out.line(CARRIED_HEADING)
    out.blank()
    out.line("From the analyst's earlier reports on this same incident, quoted "
             "unchanged. These were written while there was still something to measure; "
             "the causes above, if any, were not.")
    out.blank()
    for one in quoted:
        worst = ", the worst record of this incident" if one.at_peak else ""
        out.line(f"- **record seq {one.record_seq}** ({one.severity.value}{worst}, "
                 f"confidence **{one.cause.confidence}**) — {one.cause.statement}")
        if one.cause.discriminator:
            out.line(f"  - **tells it apart:** {one.cause.discriminator}")
        cited = ", ".join(_citation(c) for c in one.cause.citations)
        if cited:
            out.line(f"  - cited: {cited}")
    rest = [one for one in prior if one not in quoted]
    if rest:
        # Counted and pointed at, not printed. A twenty-record incident has named a
        # dozen causes and a reader who wants the twelfth wants one record, not a list —
        # but a reader who is never told they exist stops at three and believes it.
        seqs = sorted({one.record_seq for one in rest})
        named = ", ".join(str(seq) for seq in seqs[:8])
        if len(seqs) > 8:
            named += f", … {seqs[-1]}"
        out.line(f"{len(rest)} further cause(s) were named earlier in this incident, in "
                 f"record(s) {named}. `report --incident {incident_id} --seq <n>` renders "
                 f"one of those records in full.")
    out.blank()


def _findings(out: "_Writer", observation: Observation,
              earlier: Sequence[Tuple[int, "object"]] = ()) -> None:
    """The measurements the causes above are supposed to explain.

    This section was missing, and its absence was the report's worst defect: the
    deliverable showed the analyst's prose and the raw log lines with nothing in between,
    so the reader had to take a small model's sentence on trust to learn that a daemon had
    asked for domain 37. A measured field is the part of a report that does not depend on
    the model having been right.

    A closed record has no live findings — the account of the incident is entirely in
    ``cleared`` — so the same table serves both, labelled for which it is showing.
    """
    live = list(observation.findings)
    rows = live or list(observation.cleared)
    if not rows:
        return
    out.line("## What the detector measured")
    out.blank()
    if not live:
        ended = observation.recovered_mono_s
        span = (f" Nothing was still true after {ended:.1f} s — "
                f"{ended - observation.onset_mono_s:.0f} s after the onset."
                if ended is not None else "")
        out.line("The fault has ended. These are the findings from while it was live, "
                 "each shown at its worst sighting." + span)
        out.blank()
    out.line("| finding | process | grade | started | held | measured |")
    out.line("| --- | --- | --- | --- | --- | --- |")
    now = observation.timebase.captured_mono_s
    for finding in rows:
        offset = finding.since_mono_s - observation.onset_mono_s
        started = f"{finding.since_mono_s:.1f} s ({offset:+.0f} s from onset)"
        # A cleared finding has no clear time of its own — the detector keeps its worst
        # sighting, not the tick it went away — so the honest statement is the one bound
        # the record does carry: by the recovery moment, it was false.
        ended = observation.recovered_mono_s
        held = (f"{max(0.0, now - finding.since_mono_s):.0f} s and counting"
                if finding.still_true else
                (f"false by {ended:.0f} s" if ended is not None else "until recovery"))
        out.line(f"| `{finding.rule}` | `{finding.process}` | "
                 f"{finding.severity.value} | {started} | {held} | "
                 f"{_cell(_pairs(dict(finding.fields))) or '—'} |")
    out.blank()
    refs = sorted({ref for finding in rows for ref in finding.evidence_refs})
    if refs:
        out.line(f"Quoted below: {', '.join(f'`{ref}`' for ref in refs)}.")
        out.blank()
    _earlier(out, observation, earlier)


def _earlier(out: "_Writer", observation: Observation,
             earlier: Sequence[Tuple[int, "object"]]) -> None:
    """The same incident, before the detector's window scrolled past its beginning.

    A record states what a 120 s window holds. A fault that lasts four minutes therefore
    has a middle in which its own beginning is no longer measurable, and the report of that
    middle read — correctly and uselessly — as "ptp4l restarted 5 s ago and is now in
    domain 24", which is the repair rather than the fault. These rows are the earlier
    records of this same incident, and they are labelled as history so that nobody reads
    them as current.
    """
    if not earlier:
        return
    out.line("### Earlier in this incident, no longer inside the window")
    out.blank()
    for seq, finding in earlier:
        offset = finding.since_mono_s - observation.onset_mono_s
        out.line(f"- {finding.since_mono_s:.1f} s ({offset:+.0f} s from onset) "
                 f"`{finding.rule}` on `{finding.process}` "
                 f"({finding.severity.value}, record seq {seq}): "
                 f"{_cell(_pairs(dict(finding.fields))) or 'no fields'}")
    out.blank()


def _next(out: "_Writer", report: Report, observation: Observation) -> None:
    # ``open_questions`` and not ``observation.questions``: the record carries only the
    # questions this station's own measurements raised, because the open question of each
    # rule is in the guide both agents read and does not need shipping in every payload.
    # The engineer reading this file has no such guide, so the join happens here.
    steps = list(report.checks_next) or list(open_questions(observation))
    if not steps:
        return
    out.line("## Do this next")
    out.blank()
    for index, step in enumerate(steps, start=1):
        out.line(f"{index}. {step}")
    out.blank()


def _contradictions(out: "_Writer", report: Report) -> None:
    """What the analyst measured or read that its causes do not explain.

    Directly under the causes, because it is what a confident answer is weighed against.
    A fault nobody has written a rule for shows up first as one of these — a line the
    daemon wrote, a counter that moved — and a report with nowhere to put it drops it.
    """
    if not report.contradictions:
        return
    out.line(CONTRADICTIONS_HEADING)
    out.blank()
    out.line("In the analyst's words: facts in this incident that the causes above do not "
             "explain, or that argue against the first of them. Each is a reason to hold "
             "the answer loosely, and the likeliest place a fault nobody has a rule for "
             "shows itself.")
    out.blank()
    for line in report.contradictions:
        out.line(f"- {line}")
    out.blank()


def _knowledge(out: "_Writer", report: Report) -> None:
    """Every knowledge base asked, every note it returned, and what became of each.

    Three outcomes look alike from a list of ids and need different repairs: a corpus that
    matched nothing, one that could not be reached, and one that answered and was crowded
    out of the prompt. Each is said in words. A note the analyst read carries the text it
    was shown, byte for byte, so "the report used PTP Knowledge" is a claim a reader can
    check rather than take on trust — and its reading of the note, so a reader can see
    whether the precedent was weighed or only listed.
    """
    view = knowledge(report)
    out.line(KNOWLEDGE_HEADING)
    out.blank()
    out.line("Precedent from other stations — support cases in PTP Knowledge (eRAG) and "
             "the team's own notes — retrieved for this record. None of it is a "
             "measurement of this station: a cause may lean on a note only beside "
             "something measured here.")
    out.blank()
    for search in view["searches"]:
        out.line(f"- {_searched(search, view['retrieved'])}")
    if view["searches"]:
        out.blank()
    if not view["notes"]:
        # Not "nothing matched" unless a search says so: an analyst with no knowledge
        # base never asked, and a report written before searches were recorded cannot
        # tell the two apart.
        out.line("No knowledge-base note was retrieved for this incident.")
        out.blank()
        return
    groups = (("read", "### Knowledge-base notes offered to the analyst"),
              ("dropped", "### Retrieved and then dropped for the prompt budget, so the "
                          "analyst never read them"),
              ("unread", "### Retrieved, and read by no model — the analyst's model did "
                         "not answer"))
    for fate, heading in groups:
        notes = [note for note in view["notes"] if note["fate"] == fate]
        if not notes:
            continue
        out.line(heading)
        out.blank()
        for note in notes:
            _note(out, note)
    out.blank()


def _searched(search: Mapping[str, Any], kept_in_all: int = 0) -> str:
    """One knowledge base's answer, as a sentence."""
    where = f"**{search['source']}** `{search['kb']}`"
    if search["error"]:
        return (f"{where} did not answer: {search['error']}. Nothing from it reached the "
                f"analyst, and the report was written without it.")
    asked = _asked(search)
    if not search["returned"]:
        return f"{where} was asked and matched nothing — {asked}"
    kept = search.get("kept")
    if kept is not None and kept < search["returned"]:
        return (f"{where} returned {search['returned']}, {kept} of them kept for this "
                f"record (it keeps {kept_in_all} in all, taken in turn from each knowledge "
                f"base) — {asked}")
    return f"{where} returned {search['returned']} — {asked}"


def _asked(search: Mapping[str, Any]) -> str:
    query = str(search["query"] or "")
    if not query:
        return "the question was not recorded"
    if search["source"].startswith("PTP Knowledge"):
        return f"asked, in words: \u201c{query}\u201d"
    return query


def _note(out: "_Writer", note: Mapping[str, Any]) -> None:
    score = f" · score {note['score']:g}" if note["score"] is not None else ""
    title = note["title"] or note["doc_id"]
    out.line(f"**{title}** — {note['source']} `{note['doc_id']}`{score}  ")
    if note["fate"] == "read":
        cited = note["cited_by"]
        use = (f"**cited by cause {', '.join(str(i) for i in cited)}**" if cited
               else "no cause cites it")
        out.line(f"read by the analyst · {use}")
        verdict = {True: "**applies**", False: "**does not apply**"}.get(note["applies"])
        if verdict or note["reading"]:
            reading = f" — {note['reading']}" if note["reading"] else ""
            out.line(f"- the analyst's reading: {verdict or 'no verdict'}{reading}")
        else:
            out.line("- the analyst did not say whether it applies")
    elif note["fate"] == "dropped":
        out.line("retrieved, then dropped for the prompt budget — the analyst never read it")
    else:
        out.line("retrieved; no model read it")
    if note["excerpt"]:
        out.blank()
        out.line(f"What the analyst was shown ({len(note['excerpt'].encode('utf-8'))} B):")
        out.blank()
        for line in note["excerpt"].splitlines():
            out.line(f"> {line}".rstrip())
    out.blank()


def _timeline(out: "_Writer", report: Report, observation: Observation) -> None:
    if not report.timeline:
        return
    out.line("## What happened")
    out.blank()
    out.line(f"Times are seconds since this boot — the same clock `dmesg` prints by "
             f"default. Newest evidence in the record: "
             f"{observation.timebase.captured_mono_s:.1f} s.")
    out.blank()
    for entry in report.timeline:
        out.line(f"- {entry}")
    out.blank()


def _drivers(out: "_Writer", observation: Observation,
             bundles: Sequence[EvidenceBundle]) -> None:
    """The builds this record was measured on, as a table a reader takes in at a glance.

    Directly under the next steps: the first thing an engineer checks against a cause is
    which driver and firmware it was read on, and further down it sat under a hundred lines
    of precedent. This record's own reading when it has one, else the newest of the
    incident's: a closing record whose evidence round failed is still about a station whose
    builds were read a minute earlier, and the section says which record it quotes.
    """
    out.line(DRIVERS_HEADING)
    out.blank()
    found = _inventory_item(observation, bundles)
    if isinstance(found, str):
        out.line(f"Not read for this record: {found}. Which driver and firmware builds "
                 f"the station runs is unknown here, not absent.")
        out.blank()
        return
    bundle, item = found
    whose = ("" if bundle.observation_seq == observation.record_seq
             else f", for record seq {bundle.observation_seq}")
    inv = inventory(item.summary)
    if inv is None:
        # Not the shape this renderer knows — an older or newer tool. Its own lines, then,
        # rather than a table that silently drops what it could not place.
        out.line(f"Read on the station by `{DRIVERS_TOOL}` at "
                 f"{_when(observation, item)}{whose}.")
        out.blank()
        for line in item.summary.splitlines():
            out.line(f"- {line.strip()}")
        out.blank()
        return
    out.line("| | |")
    out.line("| --- | --- |")
    for label, value, kind in drivers_brief(inv):
        shown = f"**{value}**" if kind == "warn" else value
        out.line(f"| **{label}** | {_cell(shown)} |")
    out.blank()
    out.line(f"Read on the station by `{DRIVERS_TOOL}` at {_when(observation, item)}"
             f"{whose}.")
    out.blank()
    # The rest of what the tool read — PCI addresses, EETRACK, netlist, PHC, every other
    # module and card — folded: worth having when two stations are compared line by line,
    # and noise on the page an engineer opens to find out what broke.
    out.line("<details><summary>Full driver and firmware inventory</summary>")
    out.blank()
    _drivers_full(out, inv)
    out.line("</details>")
    out.blank()


def _drivers_full(out: "_Writer", inv: Mapping[str, Any]) -> None:
    """Every row of the inventory, as the tool read it."""
    rows: List[Tuple[str, str]] = [("Kernel", inv["kernel"] or "unread")]
    modules = {m["name"]: m for m in inv["modules"]}
    shown = set()
    for port in inv["ports"]:
        where = f"`{port['iface']}`" + (f" ({port['pci']})" if port["pci"] else "")
        if port["unread"]:
            rows.append((f"NIC driver · {where}", f"unread: {port['unread']}"))
            continue
        module = modules.get(port["driver"].replace("-", "_"))
        shown.add(port["driver"].replace("-", "_"))
        rows.append((f"NIC driver · {where}",
                     _build(port["driver"], port["version"], module)))
        fields = dict(port["fields"])
        firmware = " · ".join(f"{label} {_bold(label, value)}"
                              for label, value in port["fields"]
                              if label in _FIRMWARE_LABELS)
        if firmware:
            rows.append(("NIC firmware", firmware))
        for label, name in (("DDP", "DDP package"), ("netlist", "Netlist"),
                            ("CGU", "CGU"), ("PHC", "PHC")):
            if fields.get(label):
                rows.append((name, fields[label]))
    for flash in inv["flash"]:
        rows.append(("**Flash ≠ running**", flash))
    for dpll in inv["dplls"]:
        # ``zl3073x-i2c`` is the bus glue; without its own entry the core module speaks
        # for the build.
        name = dpll["driver"].replace("-", "_")
        if name not in modules:
            name = name.split("_")[0]
        module = modules.get(name)
        shown.add(name)
        details = " · ".join(f"{label} {_bold(label, value)}"
                             for label, value in dpll["fields"])
        rows.append((f"DPLL · `{dpll['name']}`",
                     _build(dpll["driver"], "", module)
                     + (f" · {details}" if details else "")))
    rest = [m for name, m in modules.items() if name not in shown]
    if rest:
        rows.append(("Other modules", ", ".join(
            f"{m['name']} {m['version']} ({m['build']})".replace("  ", " ")
            for m in rest)))
    out.line("| | |")
    out.line("| --- | --- |")
    for label, value in rows:
        bold = label if label.startswith("**") else f"**{label}**"
        out.line(f"| {bold} | {_cell(value)} |")
    out.blank()
    if inv["cards"]:
        out.line("Other cards on this station:")
        out.blank()
        out.line("| card | driver | board | NVM | DDP | netlist |")
        out.line("| --- | --- | --- | --- | --- | --- |")
        for card in inv["cards"]:
            fields = dict(card["fields"])
            out.line(f"| {card['card']} | {card['driver']} | "
                     + " | ".join(_cell(fields.get(key, "—"))
                                  for key in ("board", "NVM", "DDP", "netlist"))
                     + " |")
        out.blank()
        if inv["cards_more"]:
            out.line(f"And {inv['cards_more']}.")
            out.blank()
    for note in inv["notes"]:
        out.line(f"- {note}")
    if inv["notes"]:
        out.blank()


def drivers_brief(inv: Mapping[str, Any]) -> List[Tuple[str, str, str]]:
    """The builds that decide how this station keeps time, and nothing else.

    ``(label, value, kind)``, ``kind`` = ``"warn"`` for the one comparison worth an alarm
    (a flash that differs from what runs). The kernel; each incident port's driver with its
    NVM and DDP package; the DPLL driver modules actually in use — the core and the bus
    glue the chip is bound through, not every sibling that happens to be loaded — and the
    chip's own identity and firmware; and the NVM any OTHER card runs when it is not the
    port's, because a timing fault that follows one card is the first thing that asks.
    Everything else the tool read (PCI addresses, EETRACK, netlist, PHC, UNDI, srcversion,
    unrelated modules) stays in the full inventory.
    """
    rows: List[Tuple[str, str, str]] = [("Kernel", inv["kernel"] or "unread", "")]
    modules = {m["name"]: m for m in inv["modules"]}
    ports = [p for p in inv["ports"] if not p["unread"]]
    ours_nvm = set()
    for port in ports:
        fields = dict(port["fields"])
        tag = f" · {port['iface']}" if len(ports) > 1 else ""
        rows.append((f"{port['driver']}{tag}", port["version"] or "?", ""))
        if fields.get("NVM"):
            ours_nvm.add(fields["NVM"])
            rows.append((f"NVM{tag}", fields["NVM"], ""))
        if fields.get("DDP"):
            rows.append((f"DDP{tag}", fields["DDP"].split(" (")[0], ""))
    for port in inv["ports"]:
        if port["unread"]:
            rows.append((f"Driver · {port['iface']}", f"unread: {port['unread']}", "warn"))
    used: List[str] = []
    for dpll in inv["dplls"]:
        bus = dpll["driver"].replace("-", "_")
        for name in (bus.split("_")[0], bus):
            if name in modules and name not in used:
                used.append(name)
    if used:
        rows.append(("DPLL modules", ", ".join(used), ""))
    for dpll in inv["dplls"]:
        fields = dict(dpll["fields"])
        rows.append((dpll["driver"], " · ".join(
            f"{label} {fields[label]}" for label in ("asic", "rev", "fw", "config")
            if fields.get(label)) or "no versions reported", ""))
    others: Dict[str, int] = {}
    for card in inv["cards"]:
        nvm = dict(card["fields"]).get("NVM")
        if nvm and nvm not in ours_nvm:
            others[nvm] = others.get(nvm, 0) + 1
    if others:
        rows.append(("Other cards", ", ".join(
            f"NVM {nvm}" + (f" ×{n}" if n > 1 else "") for nvm, n in sorted(others.items())),
            ""))
    for flash in inv["flash"]:
        rows.append(("Flash ≠ running", flash, "warn"))
    return rows


def drivers_view(observation: Observation,
                 bundles: Sequence[EvidenceBundle]) -> Dict[str, Any]:
    """The drivers section as data, for a page that lays it out itself (the wall)."""
    found = _inventory_item(observation, bundles)
    if isinstance(found, str):
        return {"read": False, "why": found}
    bundle, item = found
    inv = inventory(item.summary)
    return {"read": True, "record_seq": bundle.observation_seq,
            "started_mono_s": item.started_mono_s,
            "brief": ([{"label": label, "value": value, "kind": kind}
                       for label, value, kind in drivers_brief(inv)] if inv else []),
            "summary": item.summary}


def _drivers_line(observation: Observation,
                  bundles: Sequence[EvidenceBundle]) -> str:
    """The builds in one header clause: the port's driver and firmware, the DPLL, the kernel."""
    found = _inventory_item(observation, bundles)
    if isinstance(found, str):
        return "not read for this record"
    inv = inventory(found[1].summary)
    if inv is None:
        return found[1].summary.splitlines()[0]
    parts = []
    for label, value, kind in drivers_brief(inv):
        if label == "Kernel":
            continue
        if label == "DPLL modules" or label == "Other cards":
            continue
        if kind == "warn":
            parts.append(f"**{label.lower()}**")
            continue
        if label.startswith(("NVM", "DDP")):
            parts.append(f"{label.split(' · ')[0]} {value}")
        elif " fw " in f" {value} ":
            parts.append(f"{label} fw {dict(p.split(' ', 1) for p in value.split(' · ')).get('fw')}")
        else:
            parts.append(f"{label} **{value}**")
    parts.append(f"kernel {inv['kernel'] or 'unread'}")
    return " · ".join(parts)


def _inventory_item(observation: Observation, bundles: Sequence[EvidenceBundle]):
    """The reading to show, as ``(bundle, item)``, or why there is none, as a sentence."""
    tried = [(bundle, item) for bundle in bundles for item in bundle.items
             if item.tool == DRIVERS_TOOL]
    read = [(bundle, item) for bundle, item in tried
            if item.status not in BLIND_STATUSES]
    if not read:
        return ("; ".join(sorted({unusable(item) for _, item in tried}))
                or "the station's round did not include it")
    return max(read, key=lambda pair: (
        pair[0].observation_seq == observation.record_seq, pair[0].observation_seq))


#: The firmware labels ``ptp_driver_inventory`` writes for a port, in its own words, that
#: belong on the firmware row; DDP, netlist, CGU and PHC have rows of their own.
_FIRMWARE_LABELS = ("board", "NVM", "EETRACK", "fw.mgmt", "UNDI", "firmware-version")

#: The values a reader compares first between two stations, set in bold.
_BOLD_LABELS = ("NVM", "fw")

#: Builds not worth a word in the header: the ordinary case.
_PLAIN_BUILDS = ("in-tree", "built in")

_INV_PORT = re.compile(r"^(?P<iface>[^\s:]+)(?: \((?P<pci>[^)]+)\))?: (?P<body>.+)$")
_INV_SRC = re.compile(r" \(srcversion (?P<src>[^)]+)\)")


def inventory(summary: str) -> Optional[Dict[str, Any]]:
    """``ptp_driver_inventory``'s summary, back into its parts; ``None`` when it is not one.

    Parsed rather than shipped as a second structure because the summary is what every
    stage already carries, budgets and stores; the shape it is read in is the tool's own
    (``evidence/tools.py``), and a test renders one through the other so the two cannot
    drift apart without failing.
    """
    lines = (summary or "").splitlines()
    head = re.match(r"^kernel (\S+?);?(?: |$)", lines[0]) if lines else None
    if head is None:
        return None
    inv: Dict[str, Any] = {"kernel": "" if head.group(1) == "unread" else head.group(1),
                           "modules": [], "ports": [], "flash": [], "dplls": [],
                           "cards": [], "cards_more": "", "notes": []}
    for raw in lines[1:]:
        line = raw.strip()
        if line.startswith("modules: "):
            for text in line[len("modules: "):].split("; "):
                src = _INV_SRC.search(text)
                text = _INV_SRC.sub("", text)
                name, _, rest = text.partition(" ")
                version, _, build = rest.partition(" ")
                if not any(ch.isdigit() for ch in version):
                    version, build = "", rest
                inv["modules"].append({"name": name, "version": version,
                                       "build": build.lstrip(", ") or "?",
                                       "srcversion": src.group("src") if src else ""})
        elif "flash holds a different image" in line:
            inv["flash"].append(line.split(": ", 1)[-1])
        elif line.startswith("DPLL "):
            name, _, body = line[len("DPLL "):].partition(": ")
            driver, *pairs = body.split(", ")
            inv["dplls"].append({"name": name, "driver": driver,
                                 "fields": [_pair(p) for p in pairs]})
        elif line.startswith("other cards: "):
            for text in line[len("other cards: "):].split("; "):
                if text.endswith("more in the detail"):
                    inv["cards_more"] = text
                    continue
                card, _, rest = text.partition(" ")
                driver, _, rest = rest.partition(" ")
                inv["cards"].append({"card": card, "driver": driver,
                                     "fields": [_pair(p) for p in rest.split(", ")
                                                if p]})
        elif _INV_PORT.match(line) and not line.startswith(("firmware unread", "/sys/")):
            port = _INV_PORT.match(line)
            body = port.group("body")
            entry = {"iface": port.group("iface"), "pci": port.group("pci") or "",
                     "driver": "", "version": "", "fields": [], "unread": ""}
            if body.startswith("driver unread, "):
                entry["unread"] = body[len("driver unread, "):]
            else:
                first, *pairs = body.split(", ")
                entry["driver"], _, entry["version"] = first.partition(" ")
                entry["fields"] = [_pair(p) for p in pairs]
            inv["ports"].append(entry)
        elif line:
            inv["notes"].append(line)
    return inv


def _pair(text: str) -> Tuple[str, str]:
    """``NVM 4.12`` as ``("NVM", "4.12")``; ``firmware-version "x y"`` keeps its quotes off."""
    label, _, value = text.partition(" ")
    return label, value.strip('"')


def _build(driver: str, version: str, module: Optional[Mapping[str, str]]) -> str:
    text = f"{driver} **{version}**" if version else driver
    if module:
        text += f" — {module['build']}"
        if module.get("srcversion"):
            text += f", srcversion {module['srcversion']}"
    return text


def _bold(label: str, value: str) -> str:
    return f"**{value}**" if label in _BOLD_LABELS else value


def from_the_analyst(bundle: EvidenceBundle) -> bool:
    """Whether this bundle is the analyst's own question, put to the station after reading.

    The station's round is planned from the findings before any model has read them; a
    loopback bundle was asked for by the model that then wrote the report. A reader
    weighing a cause needs to know which one a measurement came from — the second kind
    was chosen to settle a question the first left open, and says so in its reason.
    """
    return bundle.produced_by == LOOPBACK_PRODUCER


def _evidence(out: "_Writer", observation: Observation,
              bundles: Sequence[EvidenceBundle],
              detail_refs: Sequence[str]) -> None:
    # The driver inventory has a section of its own, above; a row here would say it twice.
    planned = [(bundle, item) for bundle in bundles if not from_the_analyst(bundle)
               for item in bundle.items if item.tool != DRIVERS_TOOL]
    asked = [(bundle, item) for bundle in bundles if from_the_analyst(bundle)
             for item in bundle.items]
    if not planned and not asked:
        return
    out.line("## Evidence gathered on the station")
    out.blank()
    if planned:
        out.line("| tool | result | when | incident open? | what it showed |")
        out.line("| --- | --- | --- | --- | --- |")
        for (bundle, item), repeats in _same_answer(planned):
            out.line(f"| `{item.tool}` | {item.status.value} | "
                     f"{_when(observation, item)}{_reuse(item)}{_again(repeats)} | "
                     f"{_open_at(item)} | {_cell(item.summary)} |")
        out.blank()
        asked_by = sorted({item.requested_by for _, item in planned})
        producers = sorted({bundle.produced_by for bundle in bundles
                            if not from_the_analyst(bundle)})
        out.line(f"Requested by: {', '.join(asked_by)}. Collected by: "
                 f"{', '.join(producers)}.")
    else:
        out.line("The station's own round gathered nothing for this record.")
    out.blank()
    if asked:
        # Its own table rather than a column, because the reason is the point: the
        # planned round explains itself by the finding that planned it, and a loopback
        # measurement explains itself only by the question the analyst wrote down.
        out.line("### Asked for by the analyst")
        out.blank()
        out.line("After reading the record the analyst asked the station for these "
                 "itself, to settle what the round above left open. They were measured "
                 "on the station, on request, after that round.")
        out.blank()
        out.line("| tool | why it was asked for | result | when | incident open? | "
                 "what it showed |")
        out.line("| --- | --- | --- | --- | --- | --- |")
        for (bundle, item), repeats in _same_answer(asked):
            out.line(f"| `{item.tool}` | {_cell(item.reason or '—')} | "
                     f"{item.status.value} | {_when(observation, item)}{_again(repeats)} "
                     f"| {_open_at(item)} | {_cell(item.summary)} |")
        out.blank()
    out.line("Only these summaries were shipped; the full output of each tool stayed on "
             "the station. `pull <incident> <tool>` fetches one.")
    if detail_refs:
        # Counted per tool rather than listed. Fifty refs is fifty lines of a report an
        # engineer is reading in ninety seconds, and every one of them says the same
        # thing: the full output is here, ask for it by name.
        out.blank()
        out.line(f"Full output already fetched and held beside this report: "
                 f"{_per_tool(detail_refs)}.")
    out.blank()


def _reuse(item) -> str:
    seq = getattr(item, "reused_from_seq", None)
    return f", measured for seq {seq}" if seq else ""


def _open_at(item) -> str:
    return {True: "yes", False: "**no — after recovery**",
            None: "unknown"}[item.incident_open_at_capture]


def _again(repeats: int) -> str:
    return f", {repeats}× more with the same result" if repeats else ""


def _quoted(out: "_Writer", observation: Observation) -> None:
    if not observation.evidence:
        return
    # "and asked about", because the ledger is no longer only the findings' lines: a
    # question about a device the profile does not declare quotes the line that named it,
    # which nothing fired on and which a cause is nonetheless allowed to cite.
    out.line("## Log lines the detector fired on, or asked about")
    out.blank()
    out.line("```")
    for line in observation.evidence:
        stamp = f"{line.mono_s:>10.1f}" if line.mono_s is not None else " " * 10
        out.line(f"{line.ref:>4}  {stamp}  {line.line}")
    out.line("```")
    out.blank()


def _wrote(out: "_Writer", observation: Observation) -> None:
    """What the daemons said that nothing graded, for the reader rather than the model.

    The section exists because of what the reader does next. An engineer who disagrees
    with a report goes to the log — and the part of the log a report never showed them was
    the part no rule reads, which on a real station is most of it. These rows are that
    part, already narrowed to the lines this station does not normally write at this rate,
    with one of them quoted as written so it can be grepped for.

    It sits after the graded lines and before the blind spots, and it says twice that it
    is not a diagnosis. A table of unusual output directly under a verdict invites being
    read as the evidence for the verdict, and the analyst may well not have used any of it.
    """
    if not observation.wrote:
        return
    out.line("## What the daemons wrote that no rule measures")
    out.blank()
    tracked = observation.counts.get("shapes_tracked")
    outof = f", out of {tracked} distinct shapes this boot" if tracked else ""
    when = ("while the incident ran — not from now, it has recovered"
            if observation.state is IncidentState.CLOSED else "in the newest window")
    out.line(f"Grouped by shape, with numbers and device names replaced, and counted "
             f"against what the same daemon wrote earlier in this log{outof}. Measured "
             f"{when}. Nothing here is graded, nothing fired on it, and none of it is "
             f"necessarily what the analyst reasoned from: it is the log read over your "
             f"shoulder. Shapes the daemon wrote at the same moments share one row — "
             f"linuxptp prints one delay calculation as seven lines under one timestamp "
             f"— so the last column may hold several shapes with their own counts.")
    out.blank()
    out.line("| daemon | vs its own past | in the window | its own baseline "
             "| last written | one of those lines, as written "
             "| written at the same moments |")
    out.line("| --- | --- | --- | --- | --- | --- | --- |")
    for entry in observation.wrote:
        if entry.baseline_per_s is None:
            # No log from this daemon before the window at all — it started inside it.
            baseline = "nothing to compare with"
        elif not entry.baseline_per_s:
            baseline = f"never, in {entry.baseline_span_s:.0f} s before"
        else:
            baseline = (f"{entry.baseline_per_s:.4g}/s over "
                        f"{entry.baseline_span_s:.0f} s")
        last = ("—" if entry.last_mono_s is None else f"{entry.last_mono_s:.1f} s")
        out.line(f"| `{entry.process}` | {_moved(entry)} | {entry.in_window} "
                 f"({entry.per_s:.4g}/s) | {baseline} | {last} | "
                 f"`{_cell(entry.example or entry.shape)}` | {_with_lines(entry)} |")
    out.blank()


def _with_lines(entry) -> str:
    """The companions this row stands for, or a dash.

    Each one as its own item, because they are separate sentences the daemon wrote and a
    reader greps for one of them at a time. The count travels with each: a group is only
    one utterance in TIME, and the members do not have to appear the same number of times
    — ``t2 - t3`` and ``t4 - t1`` reduce to the same shape, so that one is written twice
    per calculation and its neighbours once.

    The count is set OUTSIDE the code span the shape sits in, splitting the entry on the
    form ``vocab.fold`` writes it in. A cell a reader copies to grep with has to be the
    shape and nothing else, and the report's own annotation inside the backticks is the
    quickest way to make it match nothing.
    """
    cells = []
    for item in entry.with_lines:
        shape, count = split_companion(item)
        if not shape:
            cells.append(_cell(item))          # the overflow note is prose, not a line
        elif count is None:
            cells.append(f"`{_cell(shape)}`")
        else:
            cells.append(f"`{_cell(shape)}` (n={count})")
    return "; ".join(cells) if cells else "—"


def _moved(entry) -> str:
    """One cell: which way it departed, and by how much where that is a ratio."""
    word = entry.versus_baseline
    text = word if word == "steady" else f"**{word}**"
    if word in ("faster", "slower"):
        text += f" ×{departure_of(entry):.3g}"
    if entry.first_mono_s is not None:
        text += f", first at {entry.first_mono_s:.1f} s"
    return text


def _blind_spots(out: "_Writer", observation: Observation, report: Report,
                 bundles: Sequence[EvidenceBundle]) -> None:
    """The section that keeps a short report honest."""
    holes: List[str] = []
    for abstention in observation.abstentions:
        detail = f": {abstention.detail}" if abstention.detail else ""
        holes.append(f"`{abstention.code.value}` on {abstention.subject or 'this station'}"
                     f" — the detector refused to grade it{detail}")
    off_clock = 0
    for bundle in bundles:
        for item in bundle.items:
            if item.status in BLIND_STATUSES:
                holes.append(unusable(item))
            elif item.incident_open_at_capture is False:
                holes.append(f"`{item.tool}` ran after the incident had closed, so its "
                             f"result describes a recovered station")
            if item.started_mono_s is not None \
                    and not on_the_same_clock(observation, item.started_mono_s):
                off_clock += 1
    if off_clock:
        holes.append(f"{off_clock} tool timestamp(s) are not on this log's clock — the "
                     f"evidence was gathered on a different boot than the record, so "
                     f"when each tool ran relative to the fault is unknown and they are "
                     f"absent from the timeline")
    for line in report.unresolved:
        holes.append(line)
    # One bullet per hole. An analyst that transcribes the failed tools reaches the same
    # conclusion from the same bundles, and the same sentence twice reads as two separate
    # things that went wrong — which is why both sides word it with ``unusable``.
    holes = list(dict.fromkeys(holes))
    if not holes:
        return
    out.line("## Not measured, not known")
    out.blank()
    for hole in holes:
        out.line(f"- {hole}")
    out.blank()


def _provenance(out: "_Writer", observation: Observation, report: Report) -> None:
    att = observation.attestation
    out.line("## Provenance")
    out.blank()
    facts = [f"detector `{att.detector or 'unknown'}`",
             f"profile `{att.profile_id or 'none'}`",
             f"schema `{att.schema_version}`" + (f"/{att.schema_hash[:8]}"
                                                if att.schema_hash else ""),
             f"guide `{att.guide_sha[:8] or 'none'}`",
             f"emitted because `{observation.emitted_because.value}`",
             f"signature `{observation.signature}`"]
    out.line(" · ".join(facts))
    if report.kb_searches:
        out.line(f"Knowledge bases asked: "
                 f"{', '.join(f'`{s.kb}`' for s in report.kb_searches)} — what each "
                 f"answered is under *PTP Knowledge*.")
    if report.evidence_requested:
        out.line(f"The analyst asked the station for: "
                 f"{', '.join(f'`{r}`' for r in report.evidence_requested)}.")
    if observation.counts:
        out.line(f"Detector counts: {_pairs(observation.counts)}.")
    if observation.limits:
        out.line(f"Thresholds in force: {_pairs(observation.limits)}.")
    out.blank()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_PROVENANCE_WORD = {
    Provenance.OBSERVED: "observed",
    Provenance.MEASURED: "measured",
    Provenance.RETRIEVED: "retrieved elsewhere",
    Provenance.INFERRED: "inferred",
}


def _wall(observation: Observation) -> str:
    """A date for the onset, when the station shipped an offset to convert it with.

    Approximate on purpose, and marked as such. The offset was measured once, at
    capture, and the wall clock of a station whose timing is broken is the thing under
    repair — so this is here to let somebody line the fault up with a change window,
    not to be subtracted from anything.
    """
    offset = observation.timebase.wall_offset_s
    if not offset:
        return ""
    try:
        when = datetime.fromtimestamp(offset + observation.onset_mono_s)
    except (OverflowError, OSError, ValueError):
        return ""
    return f" (~{when.strftime('%Y-%m-%d %H:%M:%S')} local)"


def _when(observation: Observation, item) -> str:
    """When a tool ran, relative to the fault — or a warning that it cannot be said.

    The offset from onset is the number a reader actually wants: a capture taken four
    minutes into a fault means something different from one taken two seconds in.
    """
    if not on_the_same_clock(observation, item.started_mono_s):
        return "**other clock**"
    delta = item.started_mono_s - observation.onset_mono_s
    return f"{item.started_mono_s:.1f} s ({delta:+.0f} s from onset)"


def _citation(citation: Citation, sources: Optional[Mapping[str, str]] = None) -> str:
    where = _PROVENANCE_WORD.get(citation.kind, citation.kind.value)
    if citation.kind is Provenance.RETRIEVED and citation.ref:
        # Which corpus, by name. "Retrieved elsewhere" was true and told a reader nothing
        # about whether the precedent was a support case or a note the team wrote.
        source = (sources or {}).get(citation.ref) or kb_label(_kb_of(citation.ref))
        where = f"retrieved from {source}"
    ref = f" `{citation.ref}`" if citation.ref else ""
    note = f" — {citation.note}" if citation.note else ""
    return f"*{where}*{ref}{note}"


def kb_label(name: str) -> str:
    """What a reader calls the knowledge base a note came from.

    The eRAG corpus is the one the team knows as PTP Knowledge — support cases from other
    stations, retrieved by meaning; a directory of notes filed by rule is the team's own.
    The raw name travels beside the label wherever there is room: the label is a reading
    aid and the name is the address.
    """
    if "+" in name:
        # A chain's name, on a search from before a chain's searches were kept one per
        # base: it asked every base at once, so its label is every base's.
        return " + ".join(kb_label(part) for part in name.split("+"))
    if name.startswith("erag"):
        return "PTP Knowledge (eRAG)"
    if name.startswith("files:"):
        return "team notes"
    return name or "knowledge base"


def _kb_of(doc_id: str) -> str:
    """The knowledge base an id alone names: eRAG ids are namespaced, notes are stems."""
    if doc_id.startswith("erag:"):
        return "erag"
    return "files:" if ":" not in doc_id else ""


def knowledge(report: Report) -> Dict[str, Any]:
    """What the knowledge bases answered for one report, laid out once for every reader.

    The markdown and the dashboard both render this, so the two cannot disagree about
    whether a note was read. A note's ``fate`` is one of three: ``read`` (it was in the
    prompt the report was written from), ``dropped`` (the search returned it and the
    prompt budget did not carry it) and ``unread`` (the model never answered, so no model
    read anything). A report from before notes were accounted for one by one still has
    its ids, and they are laid out the same way with only the id known.
    """
    uses = list(report.kb) or _legacy_uses(report)
    dropped = set(report.kb_dropped)
    notes = []
    for use in uses:
        fate = ("read" if use.given else
                "dropped" if use.doc_id in dropped else "unread")
        notes.append({"doc_id": use.doc_id, "kb": use.kb,
                      "source": kb_label(use.kb or _kb_of(use.doc_id)),
                      "title": use.title, "score": use.score, "fate": fate,
                      "excerpt": use.excerpt,
                      "excerpt_bytes": len(use.excerpt.encode("utf-8")),
                      "cited_by": list(use.cited_by),
                      "applies": use.applies, "reading": use.reading})
    # How many of a base's answers the record kept. The chain keeps a few notes in all,
    # taken in turn from each base, so "returned 4" beside two of that base's notes is not
    # two notes gone missing, and a reader counting them should not have to know that.
    # Unknown (None) on a report from before a note carried the name of its base.
    # A search recorded under a chain's name answered for every base in it, so a note from
    # any of them was kept from that search.
    named = any(note["kb"] for note in notes)
    searches = [{"kb": s.kb, "source": kb_label(s.kb), "query": s.query,
                 "returned": s.returned, "error": s.error,
                 "kept": (sum(1 for note in notes
                              if note["kb"] in {s.kb, *s.kb.split("+")}) if named
                          else None)}
                for s in report.kb_searches]
    view: Dict[str, Any] = {
        "searches": searches, "notes": notes,
        "retrieved": len(notes),
        "read": sum(1 for note in notes if note["fate"] == "read"),
        "cited_by": sorted({i for note in notes for i in note["cited_by"]}),
        "unanswered": report.analyst.endswith(UNANSWERED),
        "unreachable": [s["source"] for s in searches if s["error"]]}
    view["line"], view["brief"] = _knowledge_line(view)
    return view


def _legacy_uses(report: Report) -> List[KbUse]:
    cited: Dict[str, List[int]] = {}
    for index, cause in enumerate(report.causes, start=1):
        for citation in cause.citations:
            cited.setdefault(citation.ref, []).append(index)
    return ([KbUse(doc_id, given=True, cited_by=tuple(cited.get(doc_id, ())))
             for doc_id in report.kb_docs]
            + [KbUse(doc_id) for doc_id in report.kb_dropped])


def _knowledge_line(view: Mapping[str, Any]) -> Tuple[str, str]:
    """The sentence about precedent for a report's header, and a few words for a tile.

    Counts and cause numbers, never a title: the header is the part of a report a grader
    reads as this report's own claims, and a note's title is another station's root cause.
    """
    notes = view["notes"]
    lost = ", ".join(view["unreachable"])
    if not notes:
        if lost:
            return (f"none — {lost} did not answer, so this report was written without "
                    f"precedent", "unreachable")
        if view["searches"]:
            return "asked, and nothing matched this record", "nothing matched"
        return "none — no knowledge base was searched for this record", "not searched"
    per: Dict[str, int] = {}
    for note in notes:
        per[note["source"]] = per.get(note["source"], 0) + 1
    whence = ", ".join(f"{count} from {source}" for source, count in per.items())
    cited = ", ".join(str(i) for i in view["cited_by"])
    if view["unanswered"]:
        use, brief = ("no model read them: the analyst's model did not answer",
                      f"{len(notes)} retrieved, none read")
    elif not view["read"]:
        use, brief = ("the analyst read none of them — the prompt budget dropped them",
                      f"{len(notes)} retrieved, none read")
    else:
        use = f"the analyst read {view['read']}" + (f", cited by cause {cited}" if cited
                                                     else ", and no cause cites them")
        brief = f"{view['read']} of {len(notes)} read" + (f" · cited by cause {cited}"
                                                           if cited else "")
    tail = f" · {lost} did not answer" if lost else ""
    return f"{len(notes)} retrieved ({whence}) · {use}{tail}", brief


def _confidence(cause: Cause) -> str:
    extra = _CONFIDENCE_NOTE.get(cause.confidence)
    return f"**{cause.confidence}**" + (f" ({extra})" if extra else "")


def _frame(cause: Cause) -> str:
    """Which end and which layer, on the confidence line, or nothing.

    An answered pair is four words a reader can route on before reading the sentence: an
    operator who owns the station and one who owns the network need to know within the
    first line whether this is theirs. An unanswered one prints nothing here — *Not
    measured, not known* already carries it as the reason the confidence was held down, and
    printing ``unknown · unknown`` beside a cause says only that a field exists.
    """
    parts = [p for p in (cause.end, cause.layer) if p and p != FRAME_UNKNOWN]
    return f" · {' · '.join(parts)}" if len(parts) == 2 else ""


def _same_answer(items: Sequence[Tuple[EvidenceBundle, "object"]]) -> List[Tuple[
        Tuple[EvidenceBundle, "object"], int]]:
    """One row per distinct answer, earliest first, with how often it came back again.

    Two records of one incident plan largely the same tools, so the table used to carry
    the same measurement twice with two timestamps — and a reader comparing rows looking
    for the difference finds only the clock. The repetition is worth a number, because a
    tool that answered the same thing at both ends of a fault is evidence of its own.
    """
    order: List[Tuple[EvidenceBundle, object]] = []
    counts: Dict[Tuple[str, str, str], int] = {}
    for pair in items:
        key = same_answer(pair[1])
        if key in counts:
            counts[key] += 1
            continue
        counts[key] = 0
        order.append(pair)
    return [(pair, counts[same_answer(pair[1])]) for pair in order]


def same_answer(item) -> Tuple[str, str, str]:
    """What makes two tool calls one answer: the same tool, status and summary.

    Public because the drawer folds repeats by it too, and a table and a panel that
    disagreed about which rows are repeats would each look like the other had lost one.
    """
    return (item.tool, item.status.value, item.summary)


def _per_tool(refs: Sequence[str]) -> str:
    """``seq3-02-dpll_lock_state`` … as ``dpll_lock_state ×7``."""
    counts: Dict[str, int] = {}
    for ref in refs:
        tool = ref.split("-", 2)[-1]
        counts[tool] = counts.get(tool, 0) + 1
    return ", ".join(f"`{tool}`" + (f" ×{n}" if n > 1 else "")
                     for tool, n in sorted(counts.items()))


def _cell(text: str) -> str:
    """One table cell: no newlines, no pipes, nothing that breaks the row."""
    return " ".join(text.replace("|", "/").split())


def _pairs(mapping: Dict[str, object]) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(mapping.items()))


class _Writer:
    """A tiny line buffer that will not emit two blank lines in a row."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def line(self, text: str) -> None:
        self.lines.append(text)

    def blank(self) -> None:
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def text(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"
