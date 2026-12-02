# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The incident wall: one tile per incident, a drawer with the whole report behind it.

This is the previous pipeline's dashboard, kept as a design and re-pointed at this
pipeline's documents. The layout and the palette are unchanged because they were arrived
at against a real NOC wall: WALL + DRAWER, a tile small enough to scan a hundred of from
across a room, status carried by an icon and a word as well as a colour, and colour
reserved for state so it never turns decorative. What changed is what it reads. The old
one read one rewritten ``incident__*.json`` per incident; this one reads the store the
receiver writes — observations, bundles and reports, appended and never rewritten — so
the wall can show the incident's whole history instead of only its latest opinion.

Three properties are worth stating because they are easy to lose in a rewrite.

*The tile's colour comes from the DETECTOR, the prose from the analyst.* Severity on a
tile is the reproducible grade; the model's summary is the sentence underneath it, and
the drawer shows both grades side by side whenever they differ. A wall that took its
colour from a model's opinion would be a wall that changes colour when the model is
swapped.

*A closed incident is history, whatever its last record graded.* The one bug this
dashboard's ancestor was fixed for: 32 tiles red and pulsing on a station whose PTP was
locked and clean, because the grade of the last captured window was being read as the
state of the network. ``active`` requires the incident to still be open.

*Nothing is drawer-only by accident.* The drawer renders every field of the observation,
every tool call in every bundle and every field of the report, and ends with the raw
JSON of exactly what the server sent — so a field this file forgot to lay out is still
visible rather than silently dropped.

One mutating route, and it forgets everything. ``POST /api/forget-all`` removes every
incident in the store — records, evidence, reports, the markdown and the tool output held
here — because deleting the reports alone is undone by the analyst's own sweep, which
analyses any record left without one. A forget is final: the files are gone from disk,
and an analysis in hand when it landed discards its answer (``Store.forget_all``). What
it cannot reach is the station, which keeps its own copy of what it sent; an incident
still open there carries on with its next record, on a wall that no longer knows its
past. A store that is somebody's evidence — a sweep's, a report's — is served with
``--dashboard-read-only``, which removes the button and refuses the route.

The route is guarded the way the lab's presses are, because a wall on 127.0.0.1 is
reachable from every tab the operator has open: it must carry the token this process
wrote into its own page, name this box in its ``Host``, come from this page's
``Origin``, and be JSON. Reads check the ``Host`` too, since the page carries the token.
"""
from __future__ import annotations

import json
import os
import hmac
import re
import secrets
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# The lab's request guards, not a copy of them: the wall's delete faces the same browser.
from .lab import MAX_BODY_BYTES, foreign_host, nav_link, not_this_page, own_names
from .contracts import (BLIND_STATUSES, Envelope, IncidentState,
                        Observation, Report, Severity, to_dict)
from .rca import report as markdown
from .sim import is_simulated
from .transport.store import Store

#: How often the browser asks for a new snapshot. Four seconds is the old wall's value:
#: fast enough that a recovery turns a tile green while somebody is still looking at it,
#: slow enough that a store of a hundred incidents is not re-read continuously.
DEFAULT_POLL_MS = 4000

#: How bad an OPEN incident has to be to be red rather than amber. A warning is
#: something to look at; red is reserved for what is failing now, because a wall where
#: everything is red has no signal in it.
_RED_FROM = Severity.MAJOR

#: Sort rank per severity for a live incident: higher sorts first (top-left).
_LIVE_RANK = {Severity.CRITICAL: 100, Severity.MAJOR: 90,
              Severity.WARNING: 60, Severity.INFO: 40}

#: Where a record nothing could be graded from lands: above an open warning, below an
#: open major. The detector grades these MAJOR — correctly, since what is broken is our
#: ability to see — but on a wall "we cannot see this station" is not the same claim as
#: "this station is failing", and an operator sorting by urgency wants the fault first.
_BLIND_RANK = 70

#: How far a CLOSED incident's rank drops when its last record still graded a fault.
#: Strictly below every live fault so a real alarm always sorts first, and above the
#: clean recoveries so a fault that has just ended is still near the top of the wall.
_RESOLVED_RANK_DROP = 35

#: A superseded incident: replaced by another one, so neither live nor a recovery.
_SUPERSEDED_RANK = 30

# ---------------------------------------------------------------------------
# Status model
# ---------------------------------------------------------------------------

def wall_state(observation: Observation) -> Tuple[str, str, int, bool]:
    """(label, css class, sort rank, active) for one incident's latest record.

    The label is a word, always, so the state is never carried by colour alone. It keeps
    the detector's own severity wording wherever the severity is what is being shown —
    relabelling MAJOR as "PROBLEM" here would put a second grading vocabulary in the one
    place where nobody could compare it with the record.
    """
    severity = observation.severity
    rank = _LIVE_RANK.get(severity, 40)
    if observation.state is IncidentState.SUPERSEDED:
        return "SUPERSEDED", "st-unknown", _SUPERSEDED_RANK, False
    if observation.state is IncidentState.CLOSED:
        if not observation.findings:
            return "RECOVERED", "st-good", 20, False
        # Closed, yet the final record still carries a live finding. The detector's own
        # close path cannot produce this (it closes with no findings and INFO), so this
        # is a store written by something else, or documents that arrived out of order.
        # Amber and demoted: not burning, not a verified recovery either.
        return severity.value.upper(), "st-unknown", rank - _RESOLVED_RANK_DROP, False
    if not observation.findings and observation.abstentions:
        return "NOT GRADED", "st-unknown", _BLIND_RANK, False
    if severity.rank >= _RED_FROM.rank:
        return severity.value.upper(), "st-critical", rank, True
    return severity.value.upper(), "st-unknown", rank, False


# ---------------------------------------------------------------------------
# Reading the store
# ---------------------------------------------------------------------------

def tile(envelope: Envelope, incident_id: str, updated_at: str = "") -> Optional[Dict]:
    """The scannable part of one incident: state, what broke, one line of why.

    Everything that needs reading up close is left to ``detail`` — the wall poll carries
    one of these per incident and is read every few seconds, so a snapshot that inlined
    the whole envelope would grow with the analysis and be paid for on every refresh.
    """
    observation = envelope.latest
    if observation is None:
        return None
    label, css, rank, active = wall_state(observation)
    report = envelope.reports[-1] if envelope.reports else None
    items = [item for bundle in envelope.bundles for item in bundle.items]
    unsupported = _unsupported_citations(envelope)
    return {
        "incident_id": incident_id,
        "station": observation.station,
        "simulated": is_simulated(getattr(observation.attestation, "profile_id", "")),
        "signature": observation.signature,
        "state_label": label,
        "state_class": css,
        "rank": rank,
        "active": active,
        "state": observation.state.value,
        "emitted_because": observation.emitted_because.value,
        "severity": observation.severity.value,
        "analyst_severity": report.analyst_severity.value if report else None,
        # The record the newest report was written about. It is the newest record except
        # while that one's analysis is still running, or after it failed — and then the
        # two grades above are about different records, which the page must not join
        # with an arrow as if the analyst had re-graded a record it never read.
        "report_seq": report.observation_seq if report else None,
        # Whether the newest record has a report at all, which a re-analysis of an earlier
        # record — the newest report, but not about the newest record — does not decide.
        "newest_reported": any(r.observation_seq == observation.record_seq
                               for r in envelope.reports),
        "headline": observation.headline,
        "summary": report.summary if report else "",
        "top_cause": _top_cause(envelope, report),
        # How much of the report leans on precedent, in the few words a tile has room
        # for. The whole account — what each base was asked, what it returned, what the
        # analyst made of each note — is the drawer's.
        "knowledge": _knowledge_brief(report),
        "record_seq": observation.record_seq,
        "onset_mono_s": observation.onset_mono_s,
        "captured_mono_s": observation.timebase.captured_mono_s,
        "boot_id": observation.timebase.boot_id,
        "updated_at": updated_at,
        # The stamp the browser compares to decide whether an open drawer is stale. It
        # names every document count, so a bundle or a report arriving for an incident
        # whose record_seq did not change still refreshes what is on screen.
        "stamp": (f"{observation.record_seq}/{len(envelope.observations)}"
                  f"/{len(envelope.bundles)}/{len(envelope.reports)}"
                  f"/{observation.state.value}/{observation.severity.value}"),
        "counts": {
            "records": len(envelope.observations),
            "reports": len(envelope.reports),
            "findings": len(observation.findings),
            "abstentions": len(observation.abstentions),
            "evidence": len(items),
            "steps": len(report.checks_next) if report else 0,
            "kb": len(report.kb_docs) if report else 0,
        },
        # Flags the tile turns into chips. Each one is a fact about how much the report
        # can be trusted, which is exactly what a reader scanning a wall needs first.
        "has_report": report is not None,
        "disagrees": bool(report and not report.agrees_with_detector),
        "abstained": bool(observation.abstentions),
        "blind_tools": sum(1 for item in items if item.status in BLIND_STATUSES),
        "after_recovery": sum(1 for item in items
                              if item.incident_open_at_capture is False),
        "unsupported_citations": unsupported,
    }


def detail(store: Store, incident_id: str) -> Optional[Dict]:
    """Everything the drawer shows, fetched when a tile is opened.

    The documents go out encoded exactly as they are stored — ``to_dict`` and nothing
    else — so what the drawer lays out and what the raw-JSON disclosure at the bottom of
    it shows are the same object, and a field this module forgot cannot hide.
    """
    envelope = store.load(incident_id)
    summary = tile(envelope, incident_id, _updated_at(store, incident_id))
    if summary is None:
        return None
    report = envelope.reports[-1] if envelope.reports else None
    about = _about(envelope, report)
    reported = sorted({r.observation_seq for r in envelope.reports})
    return {
        "tile": summary,
        "observation": to_dict(envelope.latest),
        "opened_with": (to_dict(envelope.observations[0])
                        if len(envelope.observations) > 1 else None),
        "history": [{"record_seq": o.record_seq,
                     "emitted_because": o.emitted_because.value,
                     "severity": o.severity.value,
                     "state": o.state.value,
                     "headline": o.headline,
                     "captured_mono_s": o.timebase.captured_mono_s,
                     "findings": len(o.findings),
                     "cleared": len(o.cleared),
                     "reported": o.record_seq in reported,
                     # A record left without a report because a newer one of its incident
                     # was analysed in its place: the analyst's queue passes over a record
                     # with a newer one waiting behind it, and a sweep asks for the newest.
                     "analysed_instead": (None if o.record_seq in reported else next(
                         (seq for seq in reported if seq > o.record_seq), None))}
                    for o in envelope.observations],
        # ``from_the_analyst`` is decided by the same function the markdown splits its
        # evidence table with, so the drawer and the document group a measurement alike;
        # ``same_as`` likewise folds a repeated answer the way the table counts it.
        "bundles": _drawer_bundles(envelope),
        "report": to_dict(report) if report else None,
        # The report's knowledge-base account laid out by the same function the markdown
        # uses, so the panel and the document cannot disagree about whether a note was
        # read. The raw ``kb`` and ``kb_searches`` are in ``report`` above as stored.
        "knowledge": markdown.knowledge(report) if report else None,
        # The station's driver and firmware builds, cut to the ones that decide timing by
        # the same function the markdown's table uses; the tool's full text rides along for
        # the disclosure under it.
        "drivers": markdown.drivers_view(about or envelope.latest,
                                         envelope.bundles_about(about or envelope.latest)),
        # What this incident was diagnosed as BEFORE the newest report — the drawer shows
        # the newest, and the newest report of a recovered incident is written about a
        # station that is well again. Same list, same order, same reason as the markdown's
        # carried-cause section; the drawer is where an operator actually clicks. Before
        # the record THAT REPORT is about, not before the newest record: when the newest
        # has no report yet, the shown report is one of the earlier ones, and its own
        # causes would come back a second time labelled as history.
        "prior_causes": [{"record_seq": p.record_seq, "severity": p.severity.value,
                          "at_peak": p.at_peak, "analyst": p.analyst,
                          **to_dict(p.cause)}
                         for p in markdown.quoted_carried(
                             about, report, envelope.earlier_causes(about))],
        "reports": [{"observation_seq": r.observation_seq, "analyst": r.analyst,
                     "detector_severity": r.detector_severity.value,
                     "analyst_severity": r.analyst_severity.value,
                     "summary": r.summary}
                    for r in envelope.reports],
        # Which tool outputs are held HERE. Everything else is still on the station and
        # is fetched with `pull`, which the drawer prints rather than implying the text
        # is a click away.
        "details_held": store.details(incident_id),
        # Regenerated from the documents above, never read back from disk: the markdown
        # is one presentation of a Report, and the moment anything reads the stored copy
        # it stops being safe to rewrite it.
        "markdown": markdown.from_envelope(envelope,
                                           detail_refs=store.details(incident_id)) or "",
    }


def snapshot(store: Store) -> Dict:
    """The wall, worst first."""
    tiles: List[Dict] = []
    for incident_id in store.incidents():
        one = tile(store.load(incident_id), incident_id,
                   _updated_at(store, incident_id))
        if one is not None:
            tiles.append(one)
    counts = {"active": 0, "recovered": 0, "other": 0, "total": len(tiles)}
    for one in tiles:
        if one["active"]:
            counts["active"] += 1
        elif one["state_class"] == "st-good":
            counts["recovered"] += 1
        else:
            counts["other"] += 1
    tiles.sort(key=lambda t: (t["rank"], t["updated_at"]), reverse=True)
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "store": store.root, "counts": counts, "incidents": tiles}


def _top_cause(envelope: Envelope, report: Optional[Report]) -> Optional[Dict]:
    """The one cause a tile has room for: this report's first, or the fault's own.

    A recovered incident's newest report is written about a station that is well again,
    and often names nothing; the cause the incident was given while the fault was live is
    the one somebody scanning the wall is looking for. It is labelled with where it came
    from, because it is a quote from an earlier report and not this one's conclusion.
    """
    if report is not None and report.causes:
        first = report.causes[0]
        return {"label": "cause", "statement": first.statement,
                "confidence": first.confidence}
    observation = envelope.latest
    about = _about(envelope, report)
    prior = envelope.earlier_causes(about, 1) if about is not None else ()
    if not prior:
        return None
    one = prior[0]
    closed = observation.state is not IncidentState.OPEN
    return {"label": "while live" if closed else f"record seq {one.record_seq}",
            "statement": one.cause.statement, "confidence": one.cause.confidence}


def _drawer_bundles(envelope: Envelope) -> List[Dict]:
    """The bundles as stored, each with two facts the drawer lays its cards out by.

    ``same_as`` has one entry per item: None for the first time an answer came back, else
    ``[bundle, item]`` of that first time. Each record of an incident plans largely the
    same tools, so a long incident's drawer was the same card five times with five
    timestamps, and the one measurement that changed was the hardest to find.
    """
    first: Dict[Tuple, List[int]] = {}
    out: List[Dict] = []
    for b, bundle in enumerate(envelope.bundles):
        asked = markdown.from_the_analyst(bundle)
        same_as: List[Optional[List[int]]] = []
        for i, item in enumerate(bundle.items):
            seen = first.setdefault((asked,) + markdown.same_answer(item), [b, i])
            same_as.append(None if seen == [b, i] else seen)
        out.append(dict(to_dict(bundle), from_the_analyst=asked, same_as=same_as))
    return out


def _about(envelope: Envelope, report: Optional[Report]) -> Optional[Observation]:
    """The record a report was written about, which is not always the newest one.

    The newest record has no report while its analysis runs, or at all if that analysis
    failed, and an operator can re-analyse an earlier record by hand. The markdown already
    lays a report out beside its own record; everything here that sets a report beside a
    record does the same, or one record's grade ends up next to another's analysis.
    """
    if report is not None:
        found = envelope.record(report.observation_seq)
        if found is not None:
            return found
    return envelope.latest


def _knowledge_brief(report: Optional[Report]) -> Optional[Dict]:
    if report is None:
        return None
    view = markdown.knowledge(report)
    return {"brief": view["brief"], "line": view["line"], "read": view["read"],
            "retrieved": view["retrieved"], "cited": bool(view["cited_by"]),
            "unreachable": bool(view["unreachable"])}


def _unsupported_citations(envelope: Envelope) -> List[str]:
    """Citation refs that nothing in this incident's own documents can account for.

    The analyst already drops these when it writes a report, so this only fires when the
    report and the documents stored beside it disagree — a report written against a
    bundle that never arrived here, or one carried over from an older schema. That is a
    provenance failure and it belongs on the tile, because every other citation on the
    page looks exactly as authoritative.
    """
    report = envelope.reports[-1] if envelope.reports else None
    observation = _about(envelope, report)
    if report is None or observation is None:
        return []
    # The same refs the analyst was allowed to cite: its own record's evidence lines and
    # abstentions, and the rules of the incident's records — the earlier ones reach the
    # prompt as its history, so a cause citing one of those rules cites the incident.
    known = {line.ref for line in observation.evidence}
    known |= {f.rule for o in envelope.observations for f in o.findings}
    known |= {f.rule for o in envelope.observations for f in o.cleared}
    known |= {a.code.value for a in observation.abstentions}
    known |= {item.tool for bundle in envelope.bundles for item in bundle.items}
    known |= set(report.kb_docs)
    known.add("analyst")                       # what an inferred citation points at
    return sorted({c.ref for cause in report.causes for c in cause.citations
                   if c.ref and c.ref not in known})


def _updated_at(store: Store, incident_id: str) -> str:
    """When this incident was last written, on the wall clock of THIS box.

    Not from the documents: everything in them is monotonic seconds since the station's
    boot, which is the right clock for placing a measurement inside an incident and no
    use at all for "is this from this morning". The mtime is the analyst's own clock and
    is labelled as such on the page.
    """
    path = os.path.join(store.root, incident_id)
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return ""
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

_INCIDENT_PATH = re.compile(r"^/api/incident/(?P<id>[A-Za-z0-9._-]{1,120})$")

#: The one mutating route. See the module docstring.
FORGET_PATH = "/api/forget-all"

#: The header the page sends its token in. Custom, so a cross-site page cannot set it
#: without a preflight, and the preflight is never answered.
TOKEN_HEADER = "X-Wall-Token"  # nosec B105 - a header name, not a credential


def safe_link(url: str, log=print) -> str:
    """Accept an operator-configured URL only if it is a plain http(s) link.

    It reaches the page as a real ``href``, so a typo'd or hostile scheme
    (``javascript:``, ``data:``) would be a script injection with the operator's own
    configuration as the vector. Anything else is dropped and no link is rendered.
    """
    url = (url or "").strip()
    if not url:
        return ""
    if not re.match(r"^https?://[^\s\"'<>]+$", url):
        log(f"[dashboard] ignoring knowledge-base panel URL {url!r} "
            f"(only plain http:// or https:// links are linked)")
        return ""
    return url


def page(poll_ms: int = DEFAULT_POLL_MS, kb_panel_url: str = "", log=print,  # nosec B107 - an empty default: no token = a read-only page
         token: str = "", lab_url: str = "") -> str:
    """The wall's page. ``token`` is "" for a read-only wall: no button is drawn."""
    return (_PAGE_HTML.replace("__POLL_MS__", str(int(poll_ms)))
            .replace("__KB_PANEL_URL__", json.dumps(safe_link(kb_panel_url, log)))
            .replace("__WALL_TOKEN__", json.dumps(token))
            .replace("__LAB_URL__", json.dumps(nav_link(lab_url, log, "lab URL"))))


def make_handler(store: Store, poll_ms: int = DEFAULT_POLL_MS,
                 kb_panel_url: str = "", log=print, read_only: bool = False,
                 token: Optional[str] = None, hosts=(), lab_url: str = ""):
    """The wall's HTTP surface. ``token`` is minted per process unless a test pins one."""
    token = token or secrets.token_urlsafe(24)
    names = own_names(hosts)
    html = page(poll_ms, kb_panel_url, log, "" if read_only else token,
                lab_url).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "np-dashboard/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass                     # one line per poll per browser is not observability

        def do_GET(self) -> None:                              # noqa: N802
            path = urlparse(self.path)
            why = foreign_host(self.headers.get("Host"), names)
            if why:
                return self._refuse(403, why)
            if path.path in ("/", "/index.html", "/index.htm"):
                return self._send(200, html, "text/html; charset=utf-8")
            if path.path == "/api/incidents":
                return self._json(200, snapshot(store))
            found = _INCIDENT_PATH.match(path.path)
            if found:
                one = detail(store, found.group("id"))
                if one is None:
                    return self._json(404, {"error": "no such incident",
                                            "incident_id": found.group("id")})
                return self._json(200, one)
            if path.path == "/api/detail":
                return self._detail(parse_qs(path.query))
            self._send(404, b"not found", "text/plain; charset=utf-8")

        do_HEAD = do_GET

        def do_POST(self) -> None:                             # noqa: N802
            if urlparse(self.path).path != FORGET_PATH:
                self.close_connection = True           # its body was never read
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            if read_only:
                return self._refuse(403, "this wall was started with "
                                         "--dashboard-read-only: its store is kept as "
                                         "evidence, and nothing here deletes it")
            why = not_this_page(self.headers, names)
            if why:
                return self._refuse(403, why)
            if self.headers.get_content_type() != "application/json":
                return self._refuse(415, "a forget is JSON: the page sends it that way, "
                                         "and a form on another site cannot")
            given = self.headers.get(TOKEN_HEADER, "")
            if not hmac.compare_digest(given.encode("utf-8", "replace"),
                                       token.encode("utf-8")):
                return self._refuse(403, f"a forget carries the {TOKEN_HEADER} this "
                                         f"process wrote into its own page; reload it")
            if not self._discard_body():
                return
            removed, left = store.forget_all()
            log(f"[dashboard] forgot {len(removed)} incident(s) in {store.root}"
                + (f"; still present: {', '.join(left)}" if left else ""))
            self._json(200, {"forgotten": removed, "left": left, "store": store.root,
                             "generation": store.generation()})

        def _discard_body(self) -> bool:
            """Read the body off the socket, or refuse it; its content means nothing."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._refuse(400, "Content-Length is not a number")
                return False
            if length > MAX_BODY_BYTES:
                self._refuse(413, f"body over {MAX_BODY_BYTES} B")
                return False
            if length > 0:
                self.rfile.read(length)
            return True

        def _refuse(self, status: int, why: str) -> None:
            # The connection goes with the answer: a body left unread in a keep-alive
            # socket is parsed as the next request.
            self.close_connection = True
            self._json(status, {"error": why})

        def _detail(self, query: Dict[str, List[str]]) -> None:
            incident_id = (query.get("incident_id") or [""])[0]
            ref = (query.get("ref") or [""])[0]
            if not incident_id or not ref:
                return self._send(400, b"detail needs incident_id and ref",
                                  "text/plain; charset=utf-8")
            found = store.find_detail(incident_id, ref)
            if found is None:
                # Not an error, and said in words: the analyst holds only what it asked
                # for by ref. The full output of everything else is on the station.
                return self._send(404, (f"no tool output for {ref} is held here; it is "
                                        f"still on the station — "
                                        f"`pull {incident_id} {ref} --station …`"
                                        ).encode("utf-8"),
                                  "text/plain; charset=utf-8")
            return self._send(200, found[1].encode("utf-8"),
                              "text/plain; charset=utf-8")

        def _json(self, status: int, payload: Dict) -> None:
            self._send(status, json.dumps(payload, default=str).encode("utf-8"),
                       "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

    return Handler


def start(store: Store, host: str = "127.0.0.1", port: int = 8081,
          poll_ms: int = DEFAULT_POLL_MS, kb_panel_url: str = "",
          log=print, read_only: bool = False, hosts=(),
          lab_url: str = "") -> ThreadingHTTPServer:
    """Serve the wall on a daemon thread and return the server.

    Non-blocking: the caller is the receiver, which has a socket of its own to sit on.
    """
    server = ThreadingHTTPServer((host, port), make_handler(
        store, poll_ms, kb_panel_url, log, read_only=read_only, hosts=hosts,
        lab_url=lab_url))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="dashboard",
                     daemon=True).start()
    log(f"[dashboard] incident wall on http://{host}:{port} — reads {store.root}, "
        f"refreshes every {poll_ms / 1000:g}s, "
        + ("read-only" if read_only else "its delete-all button removes the store's "
                                         "incidents for good"))
    return server


def serve(store: Store, host: str = "127.0.0.1", port: int = 8081,
          poll_ms: int = DEFAULT_POLL_MS, kb_panel_url: str = "", log=print,
          read_only: bool = False, hosts=(), lab_url: str = "") -> None:
    """The same wall, in the foreground, for looking at a store that already exists."""
    server = start(store, host, port, poll_ms, kb_panel_url, log, read_only, hosts,
                   lab_url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        log("\n[dashboard] stopped")
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# The page. Plain HTML/CSS/JS; polls /api/incidents and re-renders. Colours are the
# data-viz STATUS palette on a dark surface, reserved for state; every status carries
# an icon and a word so it is never conveyed by colour alone.
# ---------------------------------------------------------------------------
_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PTP Incident Wall</title>
<style>
  :root{
    --surface-0:#0d0d0d; --surface-1:#1a1a19; --surface-2:#222220;
    /* --muted is measured against the WASHED tile surfaces, not just surface-1: the
       status tint lifts the background, and #898781 fell to 4.0-4.3:1 on the amber
       and red tiles. #95938b clears 4.5:1 on all three and stays recessive. */
    --ink:#ffffff; --ink-2:#c3c2b7; --muted:#95938b;
    --border:rgba(255,255,255,0.10); --hair:#2c2c2a;
    --wash:rgba(255,255,255,0.04);
    /* status palette (fixed, dark-surface) — reserved for state, never decorative */
    --good:#0ca30c; --warning:#fab219; --serious:#ec835a; --critical:#d03b3b;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--surface-0);color:var(--ink);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif;}
  code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}

  /* ---- header: title + a KPI row (hero = the number the wall leads with) ---- */
  header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:24px;
    padding:10px 20px;background:var(--surface-1);border-bottom:1px solid var(--border);}
  header h1{font-size:15px;margin:0;letter-spacing:.02em;font-weight:600;white-space:nowrap;}
  #stamp{display:block;color:var(--muted);font-size:11px;margin-top:2px;
    font-variant-numeric:tabular-nums;}
  .kpis{display:flex;align-items:flex-start;gap:22px;margin-left:8px;}
  .kpi{display:flex;flex-direction:column;gap:1px;line-height:1;}
  .kpi .lab{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:600;
    letter-spacing:.08em;text-transform:uppercase;color:var(--muted);}
  .kpi .lab .icon{font-size:9px;line-height:1;}
  /* value size carries the hierarchy; the icon+label carries the state (never colour
     alone). Proportional figures: a hero number in tabular-nums reads loose. */
  .kpi .num{font-size:26px;font-weight:600;color:var(--ink-2);}
  .kpi.hero .num{font-size:48px;font-weight:650;letter-spacing:-.02em;color:var(--ink);}
  .kpi.hero .lab{color:var(--ink-2);}
  .kpi.st-critical .lab .icon{color:var(--critical);}
  .kpi.st-good .lab .icon{color:var(--good);}
  .kpi.st-unknown .lab .icon{color:var(--warning);}
  .ro{margin-left:auto;font-size:10px;letter-spacing:.08em;text-transform:uppercase;
    color:var(--muted);white-space:nowrap;}
  /* Destructive, so it is marked, not shouted: a red edge and a word, ink letters. */
  .forget{margin-left:auto;font:inherit;font-size:11px;font-weight:600;letter-spacing:.04em;
    color:var(--ink);background:transparent;border:1px solid var(--critical);
    border-radius:4px;padding:5px 10px;cursor:pointer;white-space:nowrap;}
  .forget:hover{background:rgba(208,59,59,.18);}
  .forget:disabled{opacity:.5;cursor:wait;}
  .offline{background:var(--warning);color:#2a1e00;text-align:center;font-size:12px;
    font-weight:600;padding:4px;display:none;}
  .offline.show{display:block;}
  /* The way to the other page. A neutral outlined button: it is navigation, not a state. */
  .navbtn{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:600;
    letter-spacing:.06em;text-transform:uppercase;color:var(--ink);text-decoration:none;
    border:1px solid rgba(255,255,255,.28);border-radius:6px;padding:5px 11px;
    white-space:nowrap;}
  .navbtn:hover{background:var(--surface-2);border-color:var(--ink-2);}
  .navbtn:focus-visible{outline:2px solid var(--ink-2);outline-offset:2px;}
  .navbtn[hidden]{display:none;}
  .hright{margin-left:auto;display:flex;align-items:center;gap:12px;}
  .hright .forget,.hright .ro{margin-left:0;}

  /* ---- the wall: one small tile per incident, built to be SCANNED ---- */
  main{padding:16px;display:grid;gap:12px;
    grid-template-columns:repeat(auto-fill,minmax(290px,1fr));align-content:start;}
  .empty{color:var(--muted);padding:60px 20px;text-align:center;font-size:14px;
    grid-column:1/-1;}
  .tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
    border-left:5px solid var(--muted);padding:11px 13px 9px;position:relative;
    cursor:pointer;display:flex;flex-direction:column;gap:7px;
    transition:border-color .15s,transform .12s;}
  .tile:hover{border-color:rgba(255,255,255,0.22);}
  .tile:hover .opencue{color:var(--ink);}
  .tile:focus-within{border-color:rgba(255,255,255,0.28);}
  .tile.st-critical{border-left-color:var(--critical);
    background:linear-gradient(180deg,rgba(208,59,59,.14),transparent 70%),var(--surface-1);}
  .tile.st-good{border-left-color:var(--good);
    background:linear-gradient(180deg,rgba(12,163,12,.12),transparent 70%),var(--surface-1);}
  .tile.st-unknown{border-left-color:var(--warning);
    background:linear-gradient(180deg,rgba(250,178,25,.10),transparent 70%),var(--surface-1);}
  .tile.sel{border-color:var(--ink-2);}
  .t-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
  .badge{display:inline-flex;align-items:center;gap:6px;font-weight:700;font-size:12px;
    padding:3px 9px;border-radius:7px;letter-spacing:.03em;white-space:nowrap;}
  .st-critical .badge{color:#fff;background:var(--critical);}
  .st-good .badge{color:#04270a;background:var(--good);}
  .st-unknown .badge{color:#2a1e00;background:var(--warning);}
  .badge .icon{font-size:12px;line-height:1;}
  /* Severity lives in the footer, not the badge row: it is one more short token there,
     but up in the badge row it wrapped onto its own line whenever a tile carried two
     chips, so no two tiles on the wall put it in the same place. */
  .sev{font-size:10px;color:var(--ink-2);text-transform:uppercase;
    letter-spacing:.06em;font-weight:700;white-space:nowrap;flex:none;
    max-width:11em;overflow:hidden;text-overflow:ellipsis;}
  .chip{font-size:10px;color:var(--muted);border:1px solid var(--border);
    padding:1px 6px;border-radius:6px;text-transform:uppercase;letter-spacing:.05em;
    white-space:nowrap;}
  /* Alarm-coloured chips carry the red on the BORDER, not the letters: #d03b3b as
     10px text is 3.2-3.6:1 on these surfaces, under the 4.5:1 floor for small text.
     As a rule/fill it only has to clear 3:1, which it does. */
  .chip.warnish{color:var(--ink-2);border-color:rgba(250,178,25,.55);}
  .chip.bad{color:var(--ink);border-color:var(--critical);background:rgba(208,59,59,.18);}
  /* Precedent is not a state, so its chip wears no status hue: a brighter neutral rule,
     enough to find on a tile and nothing a reader could mistake for an alarm. */
  .chip.kb{color:var(--ink-2);border-color:rgba(255,255,255,.32);}
  .t-ent{margin:0;font-size:14px;font-weight:600;color:var(--ink);line-height:1.25;
    word-break:break-word;}
  .t-ent .k{color:var(--muted);font-weight:400;font-size:11px;}
  /* the one line of prose a tile gets: clamped, because the drawer has the rest */
  .t-cause{margin:0;font-size:12px;line-height:1.4;color:var(--ink-2);
    display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;}
  .t-cause .k{font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;
    color:var(--muted);font-weight:700;margin-right:5px;}
  /* One row, never wrapping: with wrapping on, whether `report ▸` sat beside the counts
     or dropped to its own line depended on how many chips the tile happened to carry,
     so the affordance moved from tile to tile. Everything in here is a short token. */
  .t-foot{display:flex;align-items:center;gap:9px;flex-wrap:nowrap;margin-top:auto;
    padding-top:7px;border-top:1px solid var(--hair);font-size:10px;color:var(--muted);}
  .counts{display:flex;gap:7px;min-width:0;overflow:hidden;font-variant-numeric:tabular-nums;}
  .counts span{white-space:nowrap;}
  .counts b{color:var(--ink-2);font-weight:600;}
  .opencue{margin-left:auto;flex:none;font:inherit;font-weight:600;letter-spacing:.04em;
    text-transform:uppercase;background:transparent;border:0;padding:0;cursor:pointer;
    color:var(--muted);transition:color .15s;}
  .opencue:focus-visible{outline:2px solid var(--ink-2);outline-offset:3px;border-radius:4px;}
  .t-id{font-size:10px;color:var(--muted);font-variant-numeric:tabular-nums;
    word-break:break-all;}
  .station{color:var(--muted);}
  .station b{color:var(--ink-2);font-weight:600;}

  /* ---- drawer: the whole report, with room to actually read it ---- */
  .scrim{position:fixed;inset:0;background:rgba(0,0,0,.5);z-index:8;}
  .scrim[hidden]{display:none;}
  .drawer{position:fixed;top:0;right:0;bottom:0;width:min(760px,100vw);z-index:9;
    background:var(--surface-1);border-left:1px solid var(--border);
    box-shadow:-24px 0 48px rgba(0,0,0,.45);display:flex;flex-direction:column;}
  .drawer[hidden]{display:none;}
  .drawer:focus{outline:none;}
  .dw-head{display:flex;align-items:flex-start;gap:10px;padding:14px 16px 12px;
    border-bottom:1px solid var(--border);background:var(--surface-1);}
  .dw-head .badge{flex:none;}
  .dw-htxt{min-width:0;display:flex;flex-direction:column;gap:5px;}
  .dw-htxt .id{font-size:12px;color:var(--ink);font-weight:600;word-break:break-all;}
  .dw-htxt .meta{font-size:11px;color:var(--muted);display:flex;gap:8px;flex-wrap:wrap;
    align-items:center;}
  .dw-close{margin-left:auto;flex:none;background:transparent;border:1px solid var(--border);
    color:var(--ink-2);width:28px;height:28px;border-radius:8px;cursor:pointer;font-size:14px;
    line-height:1;padding:0;}
  .dw-close:hover{color:#fff;background:var(--surface-2);}
  .dw-close:focus-visible{outline:2px solid var(--ink-2);outline-offset:2px;}
  .dw-body{overflow-y:auto;padding:0 16px 28px;}
  .dsec{padding:14px 0 2px;border-bottom:1px solid var(--hair);}
  /* A folded section: its heading row is the summary, with a one-line brief beside it,
     so the drawer reads as a short list of what is there before anything is opened. */
  details.fold{padding:0;}
  details.fold>summary{list-style:none;display:flex;align-items:baseline;gap:10px;
    padding:11px 0 10px;cursor:pointer;}
  details.fold>summary::-webkit-details-marker{display:none;}
  details.fold>summary h3{margin:0;flex:none;}
  details.fold>summary .brief{font-size:11.5px;color:var(--ink-2);min-width:0;
    overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;}
  details.fold>summary .chev{flex:none;color:var(--muted);font-size:10px;
    transition:transform .12s;}
  details.fold[open]>summary .chev{transform:rotate(90deg);}
  details.fold>summary:hover h3,details.fold>summary:hover .chev{color:var(--ink-2);}
  details.fold[open]{padding-bottom:6px;}
  /* the glance: one row of small facts instead of a grid of nine tiles */
  .glance{display:flex;flex-wrap:wrap;gap:6px 14px;margin:10px 0 2px;font-size:11.5px;
    color:var(--muted);}
  .glance b{color:var(--ink);font-weight:600;}
  /* drivers: the builds that decide timing, as labelled values a reader can scan */
  .drv{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;}
  .drv-i{background:var(--wash);border:1px solid var(--border);border-radius:8px;
    padding:6px 9px;min-width:0;}
  .drv-i.wide{grid-column:span 2;}
  .drv-i .k{display:block;font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;
    color:var(--muted);font-weight:600;margin-bottom:2px;}
  .drv-i .v{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;
    color:var(--ink);font-weight:600;word-break:break-word;}
  /* a flash that differs from what runs: marked with the warning RULE, ink letters */
  .drv-i.warn{border-left:3px solid var(--warning);}
  /* a tool's card, folded to its verdict line */
  details.card>summary{list-style:none;cursor:pointer;}
  details.card>summary::-webkit-details-marker{display:none;}
  details.card>summary .card-h{margin-bottom:2px;}
  details.card>summary .head{font-size:12px;color:var(--ink-2);line-height:1.45;
    display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
  details.card[open]>summary .head{display:none;}
  details.card>summary .card-h::after{content:"▸";margin-left:auto;color:var(--muted);
    font-size:10px;}
  details.card[open]>summary .card-h::after{content:"▾";}
  details.sub{margin-top:4px;}
  details.sub>summary{cursor:pointer;color:var(--ink-2);font-size:11.5px;font-weight:600;
    margin:2px 0 8px;}
  .dsec:last-child{border-bottom:0;}
  .dsec h3{margin:0 0 8px;font-size:10px;font-weight:700;letter-spacing:.1em;
    text-transform:uppercase;color:var(--muted);}
  .dsec-h{display:flex;align-items:baseline;gap:12px;}
  /* section-level outbound link (the eRAG corpus panel). Quiet in the heading row until
     hovered: it is a side door, not the thing the reader came here to read. */
  .seclink{margin-left:auto;display:inline-block;padding:3px 0;
    font-size:10.5px;font-weight:600;letter-spacing:.06em;color:var(--ink-2);
    text-decoration:none;border-bottom:1px solid var(--border);white-space:nowrap;}
  .seclink:hover{color:var(--ink);border-bottom-color:var(--ink-2);}
  .seclink:focus-visible{outline:2px solid var(--ink-2);outline-offset:3px;border-radius:3px;}
  .seclink .ext{font-weight:400;}
  /* the answer: biggest prose in the view, primary ink, comfortable measure */
  .lede{margin:0;font-size:15px;line-height:1.5;color:var(--ink);max-width:62ch;}
  .prose{margin:0 0 8px;font-size:13px;line-height:1.62;color:var(--ink-2);max-width:74ch;}
  .facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;}
  .fact{background:var(--wash);border:1px solid var(--border);border-radius:9px;padding:8px 10px;}
  .fact .k{display:block;font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;
    color:var(--muted);font-weight:600;margin-bottom:3px;}
  .fact .v{font-size:13px;color:var(--ink);font-weight:600;word-break:break-word;}
  ul.log,ol.log{margin:0;padding-left:17px;}
  ul.log li,ol.log li{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;
    color:var(--ink-2);line-height:1.55;margin-bottom:4px;word-break:break-word;}
  /* sentences, not log lines: what to do next, and what does not fit. listSec sets
     these as a <ul>, which an `ol.steps` rule never matched. */
  ol.steps,ul.steps{margin:0;padding-left:19px;}
  ol.steps li,ul.steps li{font-size:13px;color:var(--ink-2);line-height:1.55;margin-bottom:6px;
    max-width:70ch;}
  .win{display:flex;flex-wrap:wrap;gap:6px;}
  .win span{font-size:11px;border:1px solid var(--border);border-radius:6px;padding:2px 7px;
    color:var(--ink-2);background:var(--wash);}
  .win span i{color:var(--muted);font-style:normal;}
  .dim{margin:0;font-size:12px;color:var(--muted);}
  /* Same rule as the chips: the ⚠ glyph and the rule wear the red (a graphic, 3:1),
     the sentence wears ink so it is actually legible at 12px. */
  .warn{margin:0 0 6px;font-size:12px;color:var(--ink);font-weight:600;
    border-left:2px solid var(--critical);padding-left:8px;}
  .warn .g{color:var(--critical);}
  .note{margin:0 0 6px;font-size:12px;color:var(--ink-2);
    border-left:2px solid var(--warning);padding-left:8px;}

  /* ---- one card per measured thing: a finding, or a tool call ---- */
  .card{background:var(--wash);border:1px solid var(--border);border-radius:10px;
    padding:9px 11px;margin-bottom:9px;}
  .card-h{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;margin-bottom:4px;}
  .card-h .name{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;
    font-weight:600;color:var(--ink);background:var(--surface-2);
    border:1px solid var(--border);border-radius:6px;padding:1px 7px;white-space:nowrap;}
  .card-h .who{font-size:10px;color:var(--muted);text-transform:uppercase;
    letter-spacing:.06em;}
  .card .txt{font-size:12.5px;line-height:1.55;color:var(--ink-2);max-width:74ch;
    white-space:pre-wrap;word-break:break-word;}
  /* A key-value line. Not scoped to .card: the scope section sets them bare, and
     scoped they fell back to the browser's paragraph and outshouted every heading. */
  .kv{margin:5px 0 0;font-size:10.5px;color:var(--muted);
    font-variant-numeric:tabular-nums;word-break:break-word;}
  .kv b{color:var(--ink-2);font-weight:600;}
  /* a tool that learned nothing: the status is the finding, so it is not recessive */
  .card.blind{border-color:rgba(250,178,25,.45);}
  .card.after{border-color:rgba(208,59,59,.45);}
  /* The most likely cause: the card a reader reads first, so the one set in full ink. */
  .card.top{background:var(--surface-2);border-color:rgba(255,255,255,.22);}
  .card.top .txt{font-size:14px;line-height:1.5;color:var(--ink);font-weight:600;}
  /* A note the analyst never read: listed so a reader knows it exists, drawn apart so
     nobody takes it for something the report was written from. */
  .card.unread{border-style:dashed;background:transparent;}
  .card .reading{margin:4px 0 2px;font-size:12px;line-height:1.5;color:var(--ink-2);max-width:74ch;}
  .card .reading b{color:var(--ink);font-weight:600;}
  .cite{font-size:11.5px;color:var(--ink-2);line-height:1.5;}
  .cite em{color:var(--muted);font-style:normal;text-transform:uppercase;
    letter-spacing:.06em;font-size:10px;}

  details.raw>summary{color:var(--muted);cursor:pointer;font-size:11px;}
  details.alarm{border-left:2px solid var(--critical);padding-left:10px;margin-top:4px;}
  details.alarm>summary{color:var(--ink-2);cursor:pointer;font-size:12px;font-weight:600;}
  details>summary:focus-visible{outline:2px solid var(--ink-2);outline-offset:2px;}
  pre.raw{font-size:10.5px;line-height:1.5;color:var(--ink-2);background:var(--surface-0);
    border:1px solid var(--hair);border-radius:8px;padding:10px;overflow:auto;max-height:22em;
    white-space:pre-wrap;word-break:break-word;margin:8px 0 0;}
  .kbmeta{font-size:10px;color:var(--muted);margin:4px 0 0;font-variant-numeric:tabular-nums;}
  .dsec h4{margin:12px 0 6px;font-size:9.5px;font-weight:600;letter-spacing:.08em;
    text-transform:uppercase;color:var(--muted);}
  /* one knowledge-base question: who was asked and what came back, then the words */
  .ask{margin:0 0 8px;font-size:12px;line-height:1.5;color:var(--ink-2);}
  .ask .q{display:block;margin-top:2px;font-size:11.5px;color:var(--muted);
    max-width:74ch;word-break:break-word;}

  /* Motion is opt-in: the live-alarm pulse and the drawer slide are both suppressed
     for readers who ask for reduced motion. */
  @media (prefers-reduced-motion: no-preference){
    @keyframes pulse{0%,100%{opacity:1}50%{opacity:.55}}
    .tile.active .badge .icon{animation:pulse 1.6s ease-in-out infinite;}
    @keyframes slidein{from{transform:translateX(24px);opacity:.4}to{transform:none;opacity:1}}
    .drawer{animation:slidein .16s ease-out;}
    .tile:hover{transform:translateY(-1px);}
  }
</style>
</head>
<body>
<div class="offline" id="offline">⚠ dashboard cannot reach the receiver API — showing last known state</div>
<header>
  <div>
    <h1>PTP Incident Wall</h1>
    <span id="stamp">—</span>
  </div>
  <div class="kpis">
    <div class="kpi hero st-critical">
      <span class="lab"><span class="icon">●</span>open</span>
      <span class="num" id="c-active">0</span>
    </div>
    <div class="kpi st-good">
      <span class="lab"><span class="icon">✔</span>recovered</span>
      <span class="num" id="c-recovered">0</span>
    </div>
    <div class="kpi st-unknown">
      <span class="lab"><span class="icon">▲</span>other</span>
      <span class="num" id="c-other">0</span>
    </div>
  </div>
  <div class="hright">
    <a class="navbtn" id="tolab" hidden title="Open the pipeline lab: the live flow, the tools and the fault trigger">Lab ↗</a>
    <span class="ro" id="ro">read-only</span>
    <button type="button" class="forget" id="forget" hidden
      title="Remove every incident and report in this store from disk">delete all reports</button>
  </div>
</header>
<main id="wall"><div class="empty">Waiting for incidents…</div></main>
<div class="scrim" id="scrim" hidden></div>
<aside class="drawer" id="drawer" hidden tabindex="-1" role="dialog" aria-modal="true"
       aria-labelledby="dw-id"></aside>
<script>
const POLL_MS = __POLL_MS__;
// The knowledge-base admin UI, or "" for none. Server-validated as http(s) before it is
// embedded, so it can never arrive here as a `javascript:` href.
const KB_PANEL_URL = __KB_PANEL_URL__;
// What the one mutating route must carry, or "" when this wall was started read-only.
const WALL_TOKEN = __WALL_TOKEN__;
// The lab, or "" for no button: an http(s) URL, or ":PORT" on the host this page came from.
const LAB_URL = __LAB_URL__;
// The apostrophe too: every attribute on this page is double-quoted today, and a report
// quoting `ptp4l's` inside a single-quoted one tomorrow would end the attribute there.
const esc = s => (s==null?"":String(s)).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const ICON = {"st-critical":"●","st-good":"✔","st-unknown":"▲"};
const plural = (n,w) => n+" "+w+(n==1?"":"s");
const num = (v,d) => (v==null||v==="") ? "" : Number(v).toFixed(d==null?1:d);
let SNAP = {incidents:[]};      // last wall snapshot, so the drawer can re-read its tile

// ---------------------------------------------------------------------------
// TILE. Deliberately thin: state, what broke, one line of why, and how much is
// behind it. Everything that needs reading lives in the drawer.
// ---------------------------------------------------------------------------
// Whether the newest report was written about the newest record. When it was not — the
// newest record's analysis is running, or failed — the two grades are about different
// records and are said apart, never joined as "detector → analyst".
function reportIsCurrent(t){
  return t.report_seq==null || t.report_seq===t.record_seq;
}
function sevHTML(t){
  // Joined only when both grades are about the same record; otherwise the chip above
  // says which record the report is about, and this is the newest record's grade alone.
  const joined = t.analyst_severity && reportIsCurrent(t) && t.analyst_severity!==t.severity;
  return `<span class="sev" title="${joined?"detector severity, then the analyst's"
    :"the detector's grade of the newest record"}">${esc(t.severity)}${
    joined?" → "+esc(t.analyst_severity):""}</span>`;
}
function tileHTML(t){
  const c = t.counts||{};
  const counts = [];
  if(c.findings) counts.push(`<span title="${plural(c.findings,"rule")} firing in the latest record"><b>${c.findings}</b> find</span>`);
  if(c.evidence) counts.push(`<span title="${plural(c.evidence,"tool call")} on the station"><b>${c.evidence}</b> ev</span>`);
  if(c.steps) counts.push(`<span title="${plural(c.steps,"check")} the report says to do next"><b>${c.steps}</b> next</span>`);
  const stamp = (t.updated_at||"").replace("T"," ").replace(/(\+|Z).*/,"");
  const chips = [];
  chips.push(`<span class="chip" title="the incident's state in the detector">${esc(t.state)}</span>`);
  if(!t.has_report) chips.push(`<span class="chip warnish" title="the record arrived; no report has been written for it yet">no report</span>`);
  if(t.has_report && !reportIsCurrent(t)) chips.push(`<span class="chip warnish" title="the newest report was written about seq ${esc(t.report_seq)} and graded it ${esc(t.analyst_severity)}; the newest record, seq ${esc(t.record_seq)}, ${t.newest_reported?"was reported on before it":"has no report of its own yet"}">report on seq ${esc(t.report_seq)}</span>`);
  if(t.disagrees) chips.push(`<span class="chip warnish" title="the analyst graded this differently from the detector">grades differ</span>`);
  if(t.abstained) chips.push(`<span class="chip warnish" title="${plural(c.abstentions||0,"check")} could not be graded at all">abstained</span>`);
  if(t.after_recovery) chips.push(`<span class="chip warnish" title="${plural(t.after_recovery,"tool")} ran after the incident had closed, so they describe a recovered station">late evidence</span>`);
  if((t.unsupported_citations||[]).length) chips.push(`<span class="chip bad" title="the report cites something no document in this incident accounts for">citation ✕</span>`);
  const k = t.knowledge;
  if(k && k.read) chips.push(`<span class="chip kb" title="PTP Knowledge: ${esc(k.line)}">PTP Knowledge · ${k.cited?"cited":esc(k.read)+" read"}</span>`);
  else if(k && k.unreachable) chips.push(`<span class="chip warnish" title="${esc(k.line)}">PTP Knowledge unreachable</span>`);
  return `<article class="tile ${t.state_class}${t.active?" active":""}" data-id="${esc(t.incident_id)}">
    <div class="t-row">
      <span class="badge"><span class="icon">${ICON[t.state_class]||"●"}</span>${esc(t.state_label)}</span>
      ${chips.join("")}
    </div>
    <h2 class="t-ent">${esc(t.headline)}</h2>
    ${t.top_cause?`<p class="t-cause" title="${esc(t.summary)}"><span class="k">${esc(t.top_cause.label)} · ${esc(t.top_cause.confidence)}</span>${esc(t.top_cause.statement)}</p>`
     :t.summary?`<p class="t-cause">${esc(t.summary)}</p>`
               :`<p class="t-cause dim">${t.has_report?"":"waiting for the analyst"}</p>`}
    <div class="t-foot">
      ${sevHTML(t)}
      <div class="counts">${counts.join("")}</div>
      <button type="button" class="opencue" data-open="${esc(t.incident_id)}"
        aria-label="Open the full report for incident ${esc(t.incident_id)}">report ▸</button>
    </div>
    <div class="t-id"><span class="station">station <b>${esc(t.station)}</b></span>
      ${t.simulated?`<span class="chip warnish" title="a simulated station (pipeline.sim): nothing in this incident was read off a real base station">SIMULATED</span>`:""}
      · ${esc(t.incident_id)} · seq ${esc(t.record_seq)} · onset ${esc(num(t.onset_mono_s))} s
      ${stamp?"· "+esc(stamp)+"Z":""}</div>
  </article>`;
}

// ---------------------------------------------------------------------------
// DRAWER. Every field of every document, in the order a reader needs them: the
// answer and the most likely cause, what does not fit it and what to do next, the
// precedent it leans on, then what was measured and what was NOT, and the raw JSON of
// exactly what the server sent at the bottom.
// ---------------------------------------------------------------------------
function sec(label, inner, aside){
  // `aside` rides in the heading ROW, right-aligned — for a section-level action (the
  // knowledge-base panel link) that must not look like part of the content. It is a
  // SIBLING of the h3, never inside it: nested, its text joins the heading's accessible
  // name, which then reads "Knowledge base eRAG corpus ↗".
  const head = aside ? `<div class="dsec-h"><h3>${esc(label)}</h3>${aside}</div>`
                     : `<h3>${esc(label)}</h3>`;
  return `<section class="dsec">${head}${inner}</section>`;
}
function listSec(label, items, cls){
  if(!items || !items.length) return "";
  return sec(label, `<ul class="${cls||"log"}">${items.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>`);
}
// A section folded to its heading and a one-line brief. Everything below the answer, the
// cause, the drivers and the next step is one of these: the drawer opens as a short list,
// and a reader opens what they came for.
function fold(label, inner, brief, open){
  return `<details class="dsec fold"${open?" open":""}><summary><h3>${esc(label)}</h3>
    <span class="brief">${brief||""}</span><span class="chev" aria-hidden="true">▸</span></summary>${inner}</details>`;
}
function listFold(label, items, cls, brief){
  if(!items || !items.length) return "";
  return fold(label, `<ul class="${cls||"log"}">${items.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>`,
              esc(brief!=null ? brief : items[0]));
}
function fact(k,v){
  return (v==null||v==="") ? "" : `<div class="fact"><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`;
}
function pairs(map){
  const keys = Object.keys(map||{});
  if(!keys.length) return "";
  return keys.sort().map(k=>`${esc(k)}=<b>${esc(map[k])}</b>`).join(" · ");
}
function kbLink(what){
  if(!KB_PANEL_URL) return "";
  return `<a class="seclink" href="${esc(KB_PANEL_URL)}" target="_blank" rel="noopener noreferrer"
    title="Open the eRAG data-ingestion panel — the corpus ${esc(what||"these notes")} come from"
    >eRAG corpus <span class="ext">↗</span></a>`;
}

function findingsHTML(o){
  const one = (f, live) => `<div class="card">
    <div class="card-h"><span class="name">${esc(f.rule)}</span>
      <span class="who">${esc(f.process||"station")} · ${esc(f.severity)}</span>
      ${live?"":`<span class="chip">cleared</span>`}</div>
    <p class="kv">since <b>${esc(num(f.since_mono_s))} s</b>${f.still_true?" · <b>still true</b>":""}
      ${pairs(f.fields)?" · "+pairs(f.fields):""}
      ${(f.evidence_refs||[]).length?" · cites "+f.evidence_refs.map(esc).join(", "):""}</p>
  </div>`;
  const live = (o.findings||[]).map(f=>one(f,true)).join("");
  const gone = (o.cleared||[]).map(f=>one(f,false)).join("");
  if(!live && !gone) return "";
  const n = (o.findings||[]).length, c = (o.cleared||[]).length;
  return fold("What the detector measured", live+gone,
    esc([n?plural(n,"finding")+" still true":"", c?c+" cleared":""].filter(Boolean).join(" · ")
        +" — "+[...(o.findings||[]),...(o.cleared||[])].map(f=>f.rule).join(", ")));
}

function abstentionsHTML(o){
  if(!(o.abstentions||[]).length) return "";
  const body = o.abstentions.map(a=>`<p class="note">
    <b>${esc(a.code)}</b> on ${esc(a.subject||"this station")}${a.detail?" — "+esc(a.detail):""}</p>`).join("");
  return fold("Could not be graded", body +
    `<p class="dim">An abstention is a measurement about what never reached the detector,
     not a fault. It is what puts a tool on the station.</p>`,
    esc(o.abstentions.map(a=>a.code).join(", ")));
}

function scopeHTML(o){
  const s = o.scope||{}, tb = o.timebase||{};
  const wins = [];
  wins.push(`<span>window <i>${esc(num(s.window_from_mono_s))} → ${esc(num(s.window_to_mono_s))} s</i></span>`);
  wins.push(`<span>newest evidence <i>${esc(num(tb.captured_mono_s))} s</i></span>`);
  if((s.processes||[]).length) wins.push(`<span>daemons <i>${s.processes.map(esc).join(", ")}</i></span>`);
  if((s.interfaces||[]).length) wins.push(`<span>ports <i>${s.interfaces.map(esc).join(", ")}</i></span>`);
  if((s.pci_addresses||[]).length) wins.push(`<span>pci <i>${s.pci_addresses.map(esc).join(", ")}</i></span>`);
  const cfg = pairs(s.reported_config), rates = pairs(s.expected_rates),
        limits = pairs(o.limits), counts = pairs(o.counts);
  return fold("Scope of the measurement", `<div class="win">${wins.join("")}</div>
    ${cfg?`<p class="kv">the daemons printed: ${cfg}</p>`:""}
    ${rates?`<p class="kv">the profile expects: ${rates}</p>`:""}
    ${limits?`<p class="kv">thresholds in force: ${limits}</p>`:""}
    ${counts?`<p class="kv">detector counts: ${counts}</p>`:""}
    <p class="dim">Times are seconds since boot <code>${esc((tb.boot_id||"").slice(0,12))}</code> —
      the same clock <code>dmesg</code> prints by default.</p>`,
    esc([(s.processes||[]).join(", "), (s.interfaces||[]).join(", ")].filter(Boolean).join(" · ")));
}

function quotedHTML(o){
  if(!(o.evidence||[]).length) return "";
  // Folded: every line here is cited by ref from a finding or a cause above, so a reader
  // arrives with a ref in hand and opens it, rather than reading the log top to bottom.
  return fold("Log lines the detector fired on, or asked about",
    `<ul class="log">${o.evidence.map(e=>`<li>${esc(e.ref)} ${e.mono_s!=null?esc(num(e.mono_s)):""} ${esc(e.line)}</li>`).join("")}</ul>`,
    esc(plural(o.evidence.length,"line")+", by ref"));
}

// Where a retrieved citation came from, by name: the same labels the knowledge panel
// uses, and for a note it never saw (a cause carried from an earlier report) the base
// its id alone names.
function kbSource(d, ref){
  const hit = (((d.knowledge||{}).notes)||[]).find(n=>n.doc_id===ref);
  if(hit) return hit.source;
  return String(ref||"").startsWith("erag:") ? "PTP Knowledge (eRAG)" : "team notes";
}
function citeHTML(d, x){
  const kind = x.kind==="retrieved" ? "retrieved · "+kbSource(d, x.ref) : x.kind;
  return `<p class="cite"><em>${esc(kind)}</em> ${esc(x.ref)}${x.note?" — "+esc(x.note):""}</p>`;
}
// Which end of the chain and which layer, when the analyst answered both — four words a
// reader can route on before reading the sentence.
function frame(c){
  const parts = [c.end, c.layer].filter(p=>p && p!=="unknown");
  return parts.length===2 ? " · "+parts.map(esc).join(" · ") : "";
}
function causesHTML(d){
  const r = d.report, prior = d.prior_causes||[];
  if(!r && !prior.length) return "";
  const card = (c,label,extra,top) => `<div class="card${top?" top":""}">
    <div class="card-h"><span class="name">${esc(label)}</span>
      <span class="who">confidence ${esc(c.confidence)}${frame(c)}</span></div>
    <p class="txt">${esc(c.statement)}</p>
    ${c.discriminator?`<p class="kv">tells it apart: <b>${esc(c.discriminator)}</b></p>`:""}
    ${(c.citations||[]).map(x=>citeHTML(d, x)).join("")}
    ${!(c.citations||[]).length?`<p class="warn"><span class="g">⚠</span> nothing in this incident supports it — the analyst thought it anyway</p>`:""}
    ${extra||""}
  </div>`;
  // The causes of the record in hand, then the ones this incident was given while the
  // fault was still live. A recovered incident's newest report is written about a station
  // that is well; without the second block the drawer shows the recovery and calls it the
  // analysis.
  const causes = (r&&r.causes)||[];
  const mine = causes.length
    ? card(causes[0], "1 · most likely", "", true)
    : `<p class="dim">${prior.length
        ? "None for this record — it was written after the station had recovered."
        : "None proposed. The measurements stand on their own."}</p>`;
  const others = causes.slice(1).map((c,i)=>card(c, i+2, "", false)).join("");
  const carried = prior.length ? `
    <p class="kv">Named earlier in this incident, while the fault was live — quoted from
      the analyst's own earlier report, not restated here as current:</p>
    ${prior.map(p=>card(p, "seq "+p.record_seq,
        `<p class="kv">from record seq ${esc(p.record_seq)} (${esc(p.severity)}${
          p.at_peak?", the worst record of this incident":""})</p>`)).join("")}` : "";
  const more = [causes.length>1 ? plural(causes.length-1,"other reading") : "",
                prior.length ? prior.length+" named while the fault was live" : ""].filter(Boolean);
  return sec("Probable causes", mine + (more.length
    ? `<details class="sub"><summary>${esc(more.join(" · "))}</summary>${others}${carried}</details>` : ""));
}

function evidenceHTML(d){
  const bundles = d.bundles||[];
  // The station's planned round first, then what the analyst asked the station for after
  // reading it: the second kind exists to settle what the first left open, and its
  // reason is the analyst's question — a reader needs to know which kind a card is.
  // An answer that came back unchanged is ONE card, its repeats listed on it by record and
  // time: the same answer at both ends of a fault is evidence of its own, and five
  // identical cards hid the one measurement that changed.
  const planned = [], asked = [], again = {};
  bundles.forEach((b,bi) => (b.items||[]).forEach((it,ii) => {
    if(it.tool === "ptp_driver_inventory") return;     // it has a section of its own
    const first = (b.same_as||[])[ii];
    if(first){ const k = first[0]+"/"+first[1]; (again[k] = again[k]||[]).push([b,it]); return; }
    (b.from_the_analyst?asked:planned).push([b,it,bi+"/"+ii]);
  }));
  if(!planned.length && !asked.length)
    return fold("Evidence gathered on the station", `<p class="dim">No tool has run for this record.</p>`, "none");
  const held = d.details_held||[];
  const onset = d.observation.onset_mono_s;
  const at = it => (it.started_mono_s!=null && onset!=null)
    ? `${num(it.started_mono_s)} s (${(it.started_mono_s-onset>=0?"+":"")}${num(it.started_mono_s-onset,0)} s from onset)` : "";
  const card = ([b,it,key])=>{
    const blind = ["not_run","denied","error","timeout"].indexOf(it.status)>=0;
    const late = it.incident_open_at_capture === false;
    const from = at(it);
    const rep = again[key]||[];
    const ref = held.find(h => h===it.tool || h.indexOf(it.tool)>=0);
    const lines = String(it.summary||"(no summary)").split("\n");
    return `<details class="card${blind?" blind":""}${late?" after":""}"><summary>
      <div class="card-h"><span class="name">${esc(it.tool)}</span>
        <span class="who">${esc(it.status)} · seq ${esc(b.observation_seq)} · asked by ${esc(it.requested_by)}</span>
        ${rep.length?`<span class="chip" title="the same tool gave this same answer ${rep.length+1} times in this incident">×${rep.length+1}</span>`:""}
        ${b.from_the_analyst?`<span class="chip" title="the analyst asked the station for this after reading the record">analyst's request</span>`:""}
        ${it.reused_from_seq!=null?`<span class="chip" title="not measured again for this record: nothing asking for it was new and the answer from seq ${esc(it.reused_from_seq)} was still fresh">from seq ${esc(it.reused_from_seq)}</span>`:""}
        ${late?`<span class="chip bad" title="it ran after the incident had closed, so it describes a recovered station">after recovery</span>`:""}
        ${it.incident_open_at_capture==null?`<span class="chip">open at capture unknown</span>`:""}</div>
      <div class="head">${esc(lines[0])}</div></summary>
      <p class="txt">${esc(it.summary||"(no summary)")}</p>
      <p class="kv">${b.from_the_analyst?"asked for because: <b>"+esc(it.reason||"(no reason given)")+"</b>":esc(it.reason||"")}${from?" · ran at <b>"+from+"</b>":""}
        ${it.duration_s!=null?" · took <b>"+esc(num(it.duration_s,2))+" s</b>":""}
        ${it.raw_bytes?" · kept <b>"+esc(it.raw_bytes)+" B</b> on the station":""}
        ${it.redactions?" · <b>"+esc(it.redactions)+"</b> redaction(s)":""}
        ${pairs(it.args)?" · "+pairs(it.args):""}
        · by ${esc(b.produced_by)}${b.agent?" ("+esc(b.agent)+")":""}</p>
      ${rep.length?`<p class="kv">the same answer again: ${rep.map(([b2,it2])=>`seq ${esc(b2.observation_seq)}${
          at(it2)?" at <b>"+at(it2)+"</b>":""}${it2.incident_open_at_capture===false?" (after recovery)":""}`).join(" · ")}</p>`:""}
      ${ref?`<p class="kv"><a class="seclink" style="margin:0" href="/api/detail?incident_id=${encodeURIComponent(d.tile.incident_id)}&ref=${encodeURIComponent(ref)}" target="_blank" rel="noopener">full output, held here ↗</a></p>`
           :`<p class="kv">full output stayed on the station: <code>pull ${esc(d.tile.incident_id)} ${esc(it.tool)} --station …</code></p>`}
    </details>`;
  };
  let body = planned.length ? planned.map(card).join("")
    : `<p class="dim">The station's own round gathered nothing for this record.</p>`;
  if(asked.length)
    body += `<h4>Asked for by the analyst</h4>
      <p class="dim">After reading the record the analyst asked the station for these itself, to settle what the round above left open. Measured on the station, on request, after that round.</p>`
      + asked.map(card).join("");
  const all = planned.concat(asked).map(x=>x[1]);
  const blindN = all.filter(it=>["not_run","denied","error","timeout"].indexOf(it.status)>=0).length;
  return fold("Evidence gathered on the station", body,
    esc(plural(all.length,"measurement")+(blindN?" · "+blindN+" learned nothing":"")
        +(asked.length?" · "+asked.length+" asked for by the analyst":"")
        +" — "+[...new Set(all.map(it=>it.tool))].join(", ")));
}

function blindHTML(d){
  const t = d.tile, holes = [];
  if(t.blind_tools) holes.push(plural(t.blind_tools,"tool call")+" produced nothing usable (denied, timed out, errored or never ran)");
  if(t.after_recovery) holes.push(plural(t.after_recovery,"tool call")+" ran after the incident closed and describes a recovered station");
  ((d.report||{}).unresolved||[]).forEach(u=>holes.push(u));
  if(!holes.length) return "";
  return fold("Not measured, not known",
    `<ul class="log">${holes.map(h=>`<li>${esc(h)}</li>`).join("")}</ul>`,
    esc(plural(holes.length,"gap")+" — "+holes[0]));
}

function contradictionsHTML(r){
  const items = (r&&r.contradictions)||[];
  if(!items.length) return "";
  return fold("What does not fit", `<ul class="steps">${items.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>
    <p class="dim">In the analyst's words: facts in this incident the causes above do not
     explain, or that argue against the first of them. The likeliest place a fault nobody
     has a rule for shows itself.</p>`, esc(plural(items.length,"fact")+" the causes do not explain — "+items[0]));
}

// PTP KNOWLEDGE. What each knowledge base was asked and answered, every note it
// returned, whether the analyst read it, what it made of it and which cause leans on it.
// Laid out from `d.knowledge`, the same view the markdown is written from.
function knowledgeHTML(d){
  const k = d.knowledge;
  const bad = (d.tile.unsupported_citations||[]);
  const warn = bad.length
    ? `<p class="warn"><span class="g">⚠</span> cited, but nothing in this incident accounts for it — treat as unsupported</p>
       <ul class="log">${bad.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>` : "";
  if(!k) return fold("PTP Knowledge", `<p class="dim">No report yet, so nothing has been
    asked of a knowledge base for this record.</p>`+warn, "nothing asked yet");
  const asked = (k.searches||[]).map(s=>`<p class="ask"><b>${esc(s.source)}</b> <code>${esc(s.kb)}</code> — ${
      s.error ? "did not answer: "+esc(s.error)
      : s.returned ? "returned <b>"+esc(s.returned)+"</b>"+(s.kept!=null && s.kept<s.returned
        ? ", "+esc(s.kept)+" of them kept for this record (it keeps "+esc(k.retrieved)
          +" in all, taken in turn from each knowledge base)" : "")
      : "was asked and matched nothing"}${
      s.query ? `<span class="q">asked “${esc(s.query)}”</span>` : ""}</p>`).join("");
  const FATE = {read:"read by the analyst",
                dropped:"dropped for the prompt budget — the analyst never read it",
                unread:"no model read it"};
  const VERDICT = {true:"applies", false:"does not apply"};
  const notes = (k.notes||[]).map(n=>`<div class="card${n.fate==="read"?"":" unread"}">
    <div class="card-h"><span class="name">${esc(n.doc_id)}</span>
      <span class="who">${esc(n.source)}${n.score!=null?" · score "+esc(n.score):""}</span>
      <span class="chip${n.fate==="read"?" kb":""}">${esc(FATE[n.fate]||n.fate)}</span>
      ${(n.cited_by||[]).length?`<span class="chip kb">cited by cause ${n.cited_by.map(esc).join(", ")}</span>`:""}</div>
    ${n.title?`<p class="txt"><b>${esc(n.title)}</b></p>`:""}
    ${n.fate==="read"?`<p class="reading">the analyst's reading: <b>${esc(VERDICT[n.applies]||"no verdict")}</b>${n.reading?" — "+esc(n.reading):""}</p>`:""}
    ${n.excerpt?`<details class="raw"><summary>what the analyst was shown (${esc(n.excerpt_bytes)} B)</summary>
      <pre class="raw">${esc(n.excerpt)}</pre></details>`:""}
  </div>`).join("");
  const none = (k.notes||[]).length ? ""
    : `<p class="dim">No knowledge-base note was retrieved for this incident.</p>`;
  return fold("PTP Knowledge", `${kbLink("these notes")}<p class="prose">${esc(k.line)}.</p>
    ${asked?`<h4>What was asked</h4>${asked}`:""}
    ${notes?`<h4>What came back</h4>${notes}`:""}${none}
    <p class="dim">Precedent from other stations — support cases in PTP Knowledge and the
     team's own notes. None of it is a measurement of this station: a cause may lean on a
     note only beside something measured here.</p>${warn}`, esc(k.line));
}

function historyHTML(d){
  const h = d.history||[];
  if(h.length < 2) return "";
  const rows = h.map(o=>`<li>seq ${esc(o.record_seq)} · ${esc(o.emitted_because)} · ${esc(o.severity)} · ${esc(o.state)} · ${esc(num(o.captured_mono_s))} s · ${esc(o.headline)}${analysedHTML(o)}</li>`).join("");
  const passed = h.filter(o=>o.analysed_instead!=null).length;
  return fold("Every record of this incident", `<ul class="log">${rows}</ul>
    <p class="dim">The detector emits when the finding set CHANGES, not on a timer, which
     is why this list is short and why each entry is a different fault shape.${passed
     ? ` ${passed} record(s) have no report of their own: a newer record of this incident
       was waiting when their turn came, and the analyst took that one instead.` : ""}</p>`,
    esc(plural(h.length,"record")+" · "+h.filter(o=>o.reported).length+" with a report"));
}
function analysedHTML(o){
  if(o.reported) return ` · <b>report</b>`;
  if(o.analysed_instead!=null)
    return ` · <span class="dim">not analysed — seq ${esc(o.analysed_instead)} was, being newer</span>`;
  return ` · <span class="dim">no report yet</span>`;
}

// DRIVERS. The builds that decide how this station keeps time, cut by the same function
// the markdown's table uses (`report.drivers_brief`); the tool's own text is folded under.
function driversHTML(d){
  const v = d.drivers;
  if(!v) return "";
  if(!v.read) return sec("Station drivers and firmware",
    `<p class="dim">Not read for this record: ${esc(v.why)}. Which builds the station runs is unknown here, not absent.</p>`);
  const items = (v.brief||[]).map(x=>`<div class="drv-i${x.kind==="warn"?" warn":""}${
      String(x.value).length>22?" wide":""}"><span class="k">${esc(x.label)}</span><span class="v">${esc(x.value)}</span></div>`).join("");
  const onset = (d.observation||{}).onset_mono_s;
  const when = v.started_mono_s!=null && onset!=null
    ? ` at ${esc(num(v.started_mono_s))} s (${v.started_mono_s-onset>=0?"+":""}${esc(num(v.started_mono_s-onset,0))} s from onset)` : "";
  return sec("Station drivers and firmware", `${items?`<div class="drv">${items}</div>`:""}
    <details class="raw" style="margin-top:8px"><summary>full inventory, as <code>ptp_driver_inventory</code> read it on record seq ${esc(v.record_seq)}${when}</summary>
      <pre class="raw">${esc(v.summary)}</pre></details>`);
}
function glanceHTML(t){
  const current = reportIsCurrent(t);
  const g = [
    `detector <b>${esc(t.severity)}</b>${current?"":" (seq "+esc(t.record_seq)+")"}`,
    t.analyst_severity ? `analyst <b>${esc(t.analyst_severity)}</b>${current?"":" (about seq "+esc(t.report_seq)+")"}` : "",
    `<b>${esc(t.state)}</b>${t.emitted_because && t.emitted_because!==t.state ? " · "+esc(t.emitted_because) : ""}`,
    `record <b>seq ${esc(t.record_seq)}</b>${current || t.newest_reported ? "" : " · no report of its own yet"}`,
    `<b>${esc((t.counts.records||0)+" / "+(t.counts.reports||0))}</b> records / reports`,
    `onset <b>${esc(num(t.onset_mono_s))} s</b> after boot`,
    t.knowledge ? `PTP Knowledge <b>${esc(t.knowledge.brief)}</b>` : "",
  ].filter(Boolean);
  return `<div class="glance">${g.map(x=>`<span>${x}</span>`).join("")}</div>`;
}

function drawerHTML(d){
  const t = d.tile, o = d.observation||{}, r = d.report;
  const current = reportIsCurrent(t);
  const att = o.attestation||{};
  const prov = [
    r?`analyst ${esc(r.analyst)}`:"no report yet",
    `station ${esc(t.station)}`, `signature ${esc(t.signature)}`,
    `detector ${esc(att.detector||"unknown")}`,
    `profile ${esc(att.profile_id||"none")}`,
    `schema ${esc(o.schema_version||"?")}${att.schema_hash?"/"+esc(att.schema_hash.slice(0,8)):""}`,
    att.guide_sha?`guide ${esc(att.guide_sha.slice(0,8))}`:"",
    (r&&r.evidence_requested||[]).length?`the analyst asked for ${r.evidence_requested.map(esc).join(", ")}`:"",
    t.updated_at?`written here ${esc(t.updated_at)}`:"",
  ].filter(Boolean).join(" · ");
  const disagree = (r && !r.agrees_with_detector)
    ? sec("The analyst disagrees with the detector",
        `<p class="warn"><span class="g">⚠</span> detector ${esc(r.detector_severity)} vs analyst ${esc(r.analyst_severity)}</p>
         <p class="prose">${esc(r.disagreement||"no reason given")}</p>`) : "";
  const opened = d.opened_with
    ? fold("The record that opened it", `
        <p class="prose">${esc(d.opened_with.severity)} · ${esc(d.opened_with.emitted_because)} ·
          onset ${esc(num(d.opened_with.onset_mono_s))} s</p>
        <pre class="raw">${esc(JSON.stringify(d.opened_with,null,1))}</pre>`,
        "⚠ seq "+esc(d.opened_with.record_seq)+" — "+esc(d.opened_with.headline)) : "";
  return `
  <div class="dw-head">
    <span class="badge"><span class="icon">${ICON[t.state_class]||"●"}</span>${esc(t.state_label)}</span>
    <span class="dw-htxt">
      <span class="id" id="dw-id">${esc(t.incident_id)}</span>
      <span class="meta">
        <span>${esc(t.headline)}</span>
        ${t.has_report?"":`<span class="chip warnish">no report</span>`}
        ${t.simulated?`<span class="chip warnish" title="a simulated station (pipeline.sim): nothing in this incident was read off a real base station">SIMULATED station</span>`:""}
        ${(t.unsupported_citations||[]).length?`<span class="chip bad">citation ✕</span>`:""}
      </span>
    </span>
    <button type="button" class="dw-close" id="dw-close" aria-label="Close report">✕</button>
  </div>
  <div class="dw-body" id="dw-body">
    ${sec("What the analyst says", (r?`${current?"":`<p class="warn"><span class="g">⚠</span>
         Written about record seq ${esc(t.report_seq)} (detector ${esc(r.detector_severity)}).
         The newest record, seq ${esc(t.record_seq)} (${esc(t.severity)} · ${esc(t.state)}),
         ${t.newest_reported
           ? "was reported on before this — this report is a later reading of an earlier record."
           : "has no report of its own yet: its measurements are below, an analysis of them is not."}</p>`}<p class="lede">${esc(r.summary)}</p>`
      :`<p class="dim">No report yet — the record and its evidence are stored and the
         analyst has not answered. Everything below is measured, not concluded.</p>`)
      + glanceHTML(t))}
    ${disagree}
    ${causesHTML(d)}
    ${contradictionsHTML(r)}
    ${driversHTML(d)}
    ${listSec("Do this next", (r&&r.checks_next&&r.checks_next.length?r.checks_next:o.questions)||[], "steps")}
    ${knowledgeHTML(d)}
    ${listFold("What happened", (r&&r.timeline)||[], "log", plural(((r&&r.timeline)||[]).length,"event"))}
    ${blindHTML(d)}
    ${findingsHTML(o)}
    ${abstentionsHTML(o)}
    ${evidenceHTML(d)}
    ${quotedHTML(o)}
    ${scopeHTML(o)}
    ${historyHTML(d)}
    ${opened}
    ${fold("Provenance", `<p class="kbmeta">${prov}</p>
      ${d.markdown?`<details class="raw"><summary>the report as markdown</summary>
        <pre class="raw">${esc(d.markdown)}</pre></details>`:""}
      <details class="raw"><summary>raw documents (JSON, exactly as served)</summary>
      <pre class="raw">${esc(JSON.stringify(d,null,1))}</pre></details>`,
      esc(r ? r.analyst : "no report yet"))}
  </div>`;
}

// ---------------------------------------------------------------------------
// Drawer plumbing. `openId` survives refreshes; the body is only re-rendered when
// that incident's documents actually changed, so a poll landing mid-read cannot
// scroll the reader back to the top.
// ---------------------------------------------------------------------------
const drawer = document.getElementById("drawer");
const scrim = document.getElementById("scrim");
let openId = null, openStamp = null, lastFocus = null, lastWall = null;

async function openDrawer(id){
  const t = (SNAP.incidents||[]).find(x=>x.incident_id===id);
  if(!t) return;
  if(openId !== id) lastFocus = document.activeElement;
  openId = id;
  await renderDrawer(t, true);
}
async function renderDrawer(t, force){
  if(!force && t.stamp === openStamp) return;   // unchanged: leave the DOM (and the scroll) alone
  let d;
  try{
    const r = await fetch("/api/incident/"+encodeURIComponent(t.incident_id),{cache:"no-store"});
    if(!r.ok) throw new Error("http "+r.status);
    d = await r.json();
  }catch(e){
    if(!force) return;                          // a failed refresh keeps what is on screen
    d = {tile:t, observation:{}, bundles:[], report:null, history:[], details_held:[]};
  }
  if(openId !== t.incident_id) return;          // the reader moved on while this was in flight
  openStamp = t.stamp;
  // The state class has to land on the drawer itself: the status badge takes its fill
  // from a `.st-*` ancestor, so without this the drawer's badge showed as bare text
  // while the same badge on the tile was filled.
  drawer.className = "drawer " + (t.state_class||"");
  drawer.innerHTML = drawerHTML(d);
  drawer.hidden = false; scrim.hidden = false;
  document.getElementById("dw-close").addEventListener("click", closeDrawer);
  if(force) drawer.focus();
  markSelected();
}
function closeDrawer(){
  drawer.hidden = true; scrim.hidden = true; drawer.innerHTML = "";
  openId = null; openStamp = null;
  markSelected();
  if(lastFocus && document.body.contains(lastFocus)){ lastFocus.focus(); }
  lastFocus = null;
}
function markSelected(){
  document.querySelectorAll("#wall .tile").forEach(el=>
    el.classList.toggle("sel", !!openId && el.dataset.id===openId));
}
scrim.addEventListener("click", closeDrawer);
document.addEventListener("keydown", ev=>{ if(ev.key==="Escape" && openId) closeDrawer(); });

async function refresh(){
  try{
    const r = await fetch("/api/incidents",{cache:"no-store"});
    if(!r.ok) throw new Error("http "+r.status);
    const data = await r.json();
    SNAP = data;
    document.getElementById("offline").classList.remove("show");
    document.getElementById("c-active").textContent = data.counts.active;
    document.getElementById("c-recovered").textContent = data.counts.recovered;
    document.getElementById("c-other").textContent = data.counts.other;
    document.getElementById("stamp").textContent =
      "updated " + (data.generated_at||"").replace("T"," ").replace(/(\+|Z).*/,"") + "Z · " + (data.store||"");
    const wall = document.getElementById("wall");
    const html = data.incidents.length
      ? data.incidents.map(tileHTML).join("")
      : `<div class="empty">No incidents yet — the wall is clear.</div>`;
    // Only touch the DOM when the render actually changed. Rewriting the wall on every
    // poll destroyed and rebuilt every tile, which killed any text the reader was
    // selecting and dropped keyboard focus back to the body.
    if(html !== lastWall){ lastWall = html; wall.innerHTML = html; }
    if(openId){
      const t = data.incidents.find(x=>x.incident_id===openId);
      if(t) renderDrawer(t, false); else closeDrawer();
    }
    markSelected();
  }catch(e){
    document.getElementById("offline").classList.add("show");
  }
}
// Event delegation: one listener serves every tile, including tiles added on later
// refreshes. A click anywhere on a tile opens its report — except when the reader is
// selecting text.
document.getElementById("wall").addEventListener("click", ev=>{
  const tile = ev.target.closest(".tile");
  if(!tile) return;
  const sel = window.getSelection();
  if(sel && !sel.isCollapsed && tile.contains(sel.anchorNode)) return;
  openDrawer(tile.dataset.id);
});
// Delete all: every incident in the store, from disk. Asked once, with the count and the
// store's path, because nothing brings it back.
const toLab = document.getElementById("tolab");
if(LAB_URL){
  toLab.href = LAB_URL.charAt(0)===":" ? location.protocol+"//"+location.hostname+LAB_URL+"/" : LAB_URL;
  toLab.hidden = false;
}
const forgetBtn = document.getElementById("forget");
if(WALL_TOKEN){ forgetBtn.hidden = false; document.getElementById("ro").hidden = true; }
forgetBtn.addEventListener("click", async ()=>{
  const n = (SNAP.incidents||[]).length;
  if(!confirm("Delete all "+plural(n,"incident")+" and every report in\n"
              +(SNAP.store||"this store")+"?\n\nThe files are removed from disk and "
              +"cannot be restored.")) return;
  forgetBtn.disabled = true;
  try{
    const r = await fetch("/api/forget-all",{method:"POST",cache:"no-store",
      headers:{"Content-Type":"application/json","X-Wall-Token":WALL_TOKEN},body:"{}"});
    const out = await r.json().catch(()=>({}));
    if(!r.ok) alert("Nothing was deleted: "+(out.error||("http "+r.status)));
    else if((out.left||[]).length) alert("Deleted "+plural(out.forgotten.length,"incident")
      +"; still being written, so not removed: "+out.left.join(", "));
    if(openId) closeDrawer();
  }catch(e){
    alert("Nothing was deleted: the wall did not answer ("+e+")");
  }finally{
    forgetBtn.disabled = false;
    refresh();
  }
});
refresh();
setInterval(refresh, POLL_MS);
</script>
</body>
</html>
"""
