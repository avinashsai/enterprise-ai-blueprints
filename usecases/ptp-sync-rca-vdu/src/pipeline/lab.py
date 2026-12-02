# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The lab: press a fault, and watch the pipeline deal with it.

The incident wall answers "what does this station's history say". This answers a different
question — "what is happening right now, and did what I just broke actually arrive" — and
it is a separate page on a separate port for a reason the operator chose: the wall stays
read-only. Every mutating route in this pipeline lives here, behind an explicit flag, and
the wall's module is untouched.

Three parts, and the seams between them are the point.

*A merge, not a source.* The station and the analyst each keep their own ``flow.FlowLog``;
this process owns neither. It polls them — the station over its node's read-only
``GET /flow``, the analyst in-process or over the same route — and absorbs both into one
ring so a browser needs one cursor. ``absorb`` restamps sequence numbers in ARRIVAL order
and keeps each beat's own ``mono_s`` and ``boot_id``, so the merged list claims only that
the lab learned of these in this order. The page draws the two sides as two strips on two
clocks for the same reason: the station and the analyst do not share one, and half the
faults below move CLOCK_REALTIME on purpose.

*A trigger that presses the operator's own menu.* Nothing here injects anything of its
own. ``pipeline.perturb`` drives ``ptp_perturb.sh`` keystroke by keystroke, which is the
same driver the sweeps use, under the same guards: one fault at a time via the script's
own marker, the operator's open menu never killed, and a station-side dead-man armed
before the one case that can starve sshd and take its own revert with it. The catalogue
the page shows IS ``perturb.cases()``, carrying each case's risk, so a button that can
wedge the box says so before it is pressed. A SIMULATED station (``--sim``) has no menu:
its trigger is ``sim.control.SimInjector``, which presses the simulator under the same
case names, and adds the two presses only a simulated station has, start and stop.

*Nothing here is evidence.* The ring is lossy and never persisted; a gap in it means
nobody was looking. No report cites it, no rule reads it, and deleting this file changes
nothing about what the pipeline concludes.

Bind loopback by default and keep it there. The mutating routes are not authenticated:
anybody who can load this page can press it, and what it presses is a live base station.
What they ARE guarded against is the browser on this box being used by some other page.
A lab on 127.0.0.1 is reachable from every tab the operator has open, and two cheap
attacks need nothing else: a forged cross-site POST, and a DNS name rebound to loopback
so that the attacker's page becomes "same origin". So a press must carry the token this
process put into its own page, name this lab in its ``Host``, come from this lab's
``Origin``, and be JSON — the one body type a cross-site page cannot send without asking
first, and nothing here answers the asking.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import re
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from . import flow, perturb
from .transport.store import Store

#: The lab's own port. Not the wall's, not the receiver's, not the tool server's: a
#: surface that can break a station gets its own socket, so closing it is one decision.
DEFAULT_PORT = 8084

#: How often the browser asks for new beats. Faster than the wall's four seconds because
#: what is being watched here is a stage that lasts one second.
DEFAULT_POLL_MS = 1500

#: How often this process asks the two halves for their new beats. One second: a beat that
#: arrives later than this reads as a stage that took longer than it did.
MERGE_POLL_S = 1.0

#: How often the station's fault marker is re-read over ssh, when the lab is driving the
#: menu at all. Every read is an ssh login on the box whose nanoseconds are the
#: measurement, so it is a background cadence and never one per browser poll.
FAULT_POLL_S = 5.0

#: How long the dead-man waits before undoing a fault that can take our ssh with it. Long
#: enough to watch the fault land and be graded, short enough that a lost session costs
#: minutes rather than a walk to the lab.
DEADMAN_S = 300.0

#: Beats kept in the merged ring. Larger than a single side's: it holds both.
CAPACITY = 4000

_INCIDENT_FLOW = re.compile(r"^/api/incident/(?P<id>[A-Za-z0-9._-]{1,120})/flow$")

#: Request bodies here are one short JSON object. Anything larger is a mistake.
MAX_BODY_BYTES = 8 * 1024


# ---------------------------------------------------------------------------
# Where the beats come from
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """One half of the pipeline, as something to be polled.

    A log OR a URL, never both: the same half is either in this process (the receiver
    running its own lab) or on another box (a station reached over its node's read-only
    flow route). The two are deliberately the same shape here, so the merge loop has one
    code path and the page cannot tell the difference.
    """

    side: str
    log: Optional[flow.FlowLog] = None
    url: str = ""
    #: Last outcome of a poll, shown on the page: a picture with a stale half must say so.
    state: str = "waiting"
    detail: str = ""
    last_ok_wall_s: Optional[float] = None
    pulse: Dict[str, Any] = field(default_factory=dict)
    counts: Dict[str, Any] = field(default_factory=dict)
    boot_id: str = ""
    absorbed: int = 0
    #: The process behind the URL, by its log's ``instance``, and how often it changed.
    instance: str = ""
    restarts: int = 0
    restarted_wall_s: Optional[float] = None

    @property
    def live(self) -> bool:
        return self.log is not None or bool(self.url)

    def as_json(self) -> Dict[str, Any]:
        return {"side": self.side, "where": self.url or ("in this process"
                                                         if self.log else "not attached"),
                "state": self.state, "detail": self.detail,
                "last_ok_wall_s": self.last_ok_wall_s, "boot_id": self.boot_id,
                "absorbed": self.absorbed, "counts": dict(self.counts),
                "restarts": self.restarts, "restarted_wall_s": self.restarted_wall_s}


def _get_json(url: str, timeout: float = 10.0) -> Dict[str, Any]:
    """One read of a flow route, with the environment's proxy explicitly refused.

    A corporate proxy answers an internal address with a 403 and an HTML body, which
    arrives here looking exactly like a station that has stopped publishing. The rest of
    this pipeline pins ``no_proxy`` for the same reason; a viewer cannot rely on the
    operator having exported it.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# The trigger
# ---------------------------------------------------------------------------

@dataclass
class Run:
    """One press of the menu, as the page needs to see it."""

    what: str
    case: str = ""
    started_wall_s: float = 0.0
    ended_wall_s: Optional[float] = None
    rc: Optional[int] = None
    accepted: Optional[bool] = None
    #: What ``accepted`` was read from. The menu exits 0 whatever the option did, so its
    #: rc says nothing; the marker says whether a fault is up, except for the two options
    #: that clear their own, where only the menu's words are left to go on.
    judged_by: str = ""
    lines: List[str] = field(default_factory=list)
    deadman_s: Optional[float] = None
    error: str = ""
    #: Set by a revert pressed while this press is still driving the menu.
    cancel: threading.Event = field(default_factory=threading.Event, repr=False,
                                    compare=False)

    def as_json(self) -> Dict[str, Any]:
        return {"what": self.what, "case": self.case,
                "started_wall_s": self.started_wall_s,
                "ended_wall_s": self.ended_wall_s, "rc": self.rc,
                "accepted": self.accepted, "judged_by": self.judged_by,
                "lines": self.lines[-12:],
                "deadman_s": self.deadman_s, "error": self.error,
                "busy": self.ended_wall_s is None,
                "stopping": self.cancel.is_set() and self.ended_wall_s is None}


class Injector:
    """The station's own fault menu, pressed from a browser.

    Disabled unless the operator asked for it. Everything it can do, it does through
    ``pipeline.perturb``: this class is policy — one run at a time, the dead-man armed
    first where a case needs it, strays cleaned up afterwards, and a beat on the lab's lane
    for each — and no keystrokes of its own.
    """

    def __init__(self, log: flow.FlowLog, enabled: bool = False,
                 deadman_s: float = DEADMAN_S, remote_iface: str = "",
                 say: Callable[[str], None] = print) -> None:
        self.log = log
        self.enabled = enabled
        self.deadman_s = deadman_s
        self.remote_iface = remote_iface
        self.say = say
        self._lock = threading.Lock()
        self._run: Optional[Run] = None
        self._last: Optional[Run] = None
        #: A revert waiting for the press it stopped to let go of the menu.
        self._then: Optional[Run] = None
        self._fault: Dict[str, Any] = {"watching": enabled, "known": False}
        self._fault_at = 0.0
        #: Whatever menu the operator has open right now is theirs, and this process never
        #: kills it. The cleanup kills only menus carrying this process's own mark
        #: (``perturb.DRIVER``), so one opened by hand later is safe too; this snapshot is
        #: the second guard.
        self.protected: set = set()
        if enabled:
            try:
                self.protected = perturb.perturb_pids()
            except Exception as exc:              # noqa: BLE001 - never block startup
                self.say(f"[lab] could not list the station's menus: {exc}")

    # -- what a browser may ask for ----------------------------------------
    def catalogue(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "why_disabled": ("" if self.enabled else
                             "start the lab with --inject to allow it to press the "
                             "station's fault menu; without it this page only watches"),
            "station": perturb.GNRD,
            "script": perturb.PERTURB,
            "marker": perturb.ACTIVE,
            "deadman_s": self.deadman_s,
            "wire_note": perturb.WIRE_UNREACHABLE,
            "families": [
                {"code": perturb.STATION, "title": "on this station",
                 "what": "reconfigures or starves the daemons the pipeline reads"},
                {"code": perturb.WIRE, "title": "on the wire",
                 "what": "corrupts PTP frames at a grandmaster, leaving this station's "
                         "own configuration correct"},
            ],
            "cases": [case.as_json() for case in perturb.cases()],
            "risks": {perturb.RISK_WEDGES_SSH:
                      "can starve sshd: a dead-man is armed on the station first, because "
                      "nothing off-box can reach it to press revert",
                      perturb.RISK_STOPS_DAEMONS:
                      "the daemons exit and the logs stop; recovery needs a restart"},
        }

    def status(self) -> Dict[str, Any]:
        out = dict(self._fault)
        out["enabled"] = self.enabled
        out["busy"] = self._run is not None
        out["run"] = (self._run or self._last).as_json() if (self._run or
                                                             self._last) else None
        return out

    def refresh(self) -> Dict[str, Any]:
        """Re-read the marker over ssh. Called on a cadence, never per browser poll."""
        if not self.enabled:
            return self._fault
        try:
            active = perturb.fault_active()
            marker = perturb.active_fault() if active else ""
            self._fault = {"watching": True, "known": True, "active": active,
                           "marker": marker, "read_wall_s": round(time.time(), 3)}
        except Exception as exc:                  # noqa: BLE001 - fail open, say so
            self._fault = {"watching": True, "known": False,
                           "why": f"{type(exc).__name__}: {exc}"[:200],
                           "read_wall_s": round(time.time(), 3)}
        self._fault_at = time.monotonic()
        return self._fault

    def due(self) -> bool:
        return self.enabled and (time.monotonic() - self._fault_at) >= FAULT_POLL_S

    # -- pressing it -------------------------------------------------------
    def inject(self, slug: str) -> Tuple[int, Dict[str, Any]]:
        if not self.enabled:
            return 403, {"error": self.catalogue()["why_disabled"]}
        case = perturb.find(slug, perturb.STATION)
        if case is None or case.slug != slug:
            # By slug only. The two families reuse the same digits for entirely different
            # faults, and a browser sending a bare key would be an ambiguity resolved
            # silently — on a live station, in favour of whichever family matched first.
            return 404, {"error": f"no case named {slug!r}",
                         "cases": [c.slug for c in perturb.cases()]}
        with self._lock:
            if self._run is not None:
                return 409, {"error": f"already driving the menu: {self._run.what}",
                             "run": self._run.as_json()}
            if self._fault.get("active"):
                return 409, {"error": "a fault is already active on the station",
                             "marker": self._fault.get("marker", ""),
                             "hint": "revert first; two overlapping faults make a run "
                                     "unreadable afterwards"}
            run = Run(what=f"inject {case.slug}", case=case.slug,
                      started_wall_s=round(time.time(), 3))
            self._run = run
        threading.Thread(target=self._drive_inject, args=(case, run),
                         name="lab-inject", daemon=True).start()
        return 202, {"accepted": True, "run": run.as_json(), "case": case.as_json()}

    def revert(self) -> Tuple[int, Dict[str, Any]]:
        """``r``, now; or, while a press is still driving the menu, stop it and then ``r``.

        A press holds the menu until its last prompt or its 420 s timeout, and a menu that
        stopped answering after the case key held it, with the fault possibly already up,
        for all of that: the one button that undoes a fault was the one refused. Stopping
        it leaves the menu between prompts; the revert that follows is the script's own
        ``r``, and it presses nothing when no marker was written.
        """
        if not self.enabled:
            return 403, {"error": self.catalogue()["why_disabled"]}
        with self._lock:
            if self._run is not None:
                if self._run.case and self._then is None:
                    self._run.cancel.set()
                    self._then = Run(what="revert", started_wall_s=round(time.time(), 3))
                    return 202, {"accepted": True, "stopping": self._run.what,
                                 "run": self._then.as_json()}
                return 409, {"error": f"already driving the menu: {self._run.what}"
                                      + (", and a revert is queued behind it"
                                         if self._then is not None else ""),
                             "run": self._run.as_json()}
            run = Run(what="revert", started_wall_s=round(time.time(), 3))
            self._run = run
        threading.Thread(target=self._drive_revert, args=(run,),
                         name="lab-revert", daemon=True).start()
        return 202, {"accepted": True, "run": run.as_json()}

    # -- the two menu drives ----------------------------------------------
    # Both drives below press the menu inside a span and finish the run OUTSIDE it, because
    # `busy` going false is a promise that the beat for this press is already in the ring.
    # With `_finish` inside the span it was the other way round, and anyone who waited for
    # the run to end could read a fault that had begun and never ended.
    def _drive_inject(self, case: perturb.Case, run: Run) -> None:
        try:
            self._press_inject(case, run)
        finally:
            self._finish(run)

    def _press_inject(self, case: perturb.Case, run: Run) -> None:
        with flow.span(self.log, flow.FAULT, case.slug,
                       detail={"key": case.key, "family": case.family,
                               "what": case.what, "risk": case.risk,
                               "station": perturb.GNRD}) as beat:
            try:
                # Read before anything is armed. A dead-man armed for a press that is then
                # refused stays armed, and when it wakes it undoes whatever CPU contention
                # it finds — somebody else's, if that is what the refusal was about.
                if perturb.fault_active():
                    run.error = (f"refused: a fault is already active on the station "
                                 f"({perturb.active_fault() or 'marker present'})")
                    if beat is not None:
                        beat.done(flow.ERROR, error=run.error)
                    return
                if case.needs_deadman:
                    # Before, not after. Option 10 puts FIFO-priority stress on the core
                    # both daemons are pinned to; within about seventy seconds an ssh login
                    # no longer completes, so the revert this page offers cannot be reached
                    # and the respawn loop means the box does not recover on its own.
                    armed = perturb.arm_deadman(self.deadman_s, log=self._note)
                    if armed != 0:
                        run.error = (f"refused: the dead-man could not be armed "
                                     f"(rc={armed}), and {case.slug} can take this lab's "
                                     f"ssh with it — nothing would be left to undo it")
                        if beat is not None:
                            beat.done(flow.ERROR, error=run.error)
                        return
                    run.deadman_s = self.deadman_s
                    if beat is not None:
                        beat.note(deadman_s=self.deadman_s)
                rc, text = perturb.inject(
                    case, shim=case.family == perturb.STATION,
                    remote_iface=self.remote_iface if case.family == perturb.WIRE else "",
                    cancel=run.cancel)
                run.rc = rc
                run.lines = _menu_lines(text)
                run.accepted, run.judged_by = _landed(case, text)
                if beat is not None:
                    beat.done(flow.OK if run.accepted else flow.ERROR,
                              rc=rc, lines=run.lines[-6:], judged_by=run.judged_by,
                              confirmed=run.accepted is not None)
            except perturb.Cancelled as exc:
                run.error = f"stopped by a revert: {exc}"
                if beat is not None:
                    beat.done(flow.ERROR, error=run.error)
            except Exception as exc:              # noqa: BLE001 - reported, not raised
                run.error = f"{type(exc).__name__}: {exc}"[:300]
                if beat is not None:
                    beat.done(flow.ERROR, error=run.error)

    def _drive_revert(self, run: Run) -> None:
        try:
            self._press_revert(run)
        finally:
            self._finish(run)

    def _press_revert(self, run: Run) -> None:
        with flow.span(self.log, flow.FAULT, "revert",
                       detail={"station": perturb.GNRD}) as beat:
            try:
                rc, text = perturb.revert(shim=True,
                                          remote_iface=self.remote_iface)
                run.rc = rc
                run.lines = _menu_lines(text)
                left = perturb.fault_active() if rc == 0 else None
                run.accepted = rc == 0 and left is False
                run.judged_by = ("the marker is gone" if run.accepted else
                                 "the marker is still there" if left else
                                 f"the revert itself failed (rc={rc})")
                if run.accepted:
                    # Nothing is up for a dead-man to undo, and one left asleep would cut
                    # the next press of the same case short at a moment nobody chose.
                    try:
                        perturb.disarm_deadman(self._note)
                    except Exception as exc:      # noqa: BLE001 - the revert stands
                        self._note(f"could not stand the dead-man down: {exc}")
                if beat is not None:
                    beat.done(flow.OK if run.accepted else flow.ERROR,
                              rc=rc, lines=run.lines[-6:], judged_by=run.judged_by)
            except Exception as exc:              # noqa: BLE001 - reported, not raised
                run.error = f"{type(exc).__name__}: {exc}"[:300]
                if beat is not None:
                    beat.done(flow.ERROR, error=run.error)

    def _finish(self, run: Run) -> None:
        """Clean up after a drive, whatever it did, and let the next one through."""
        try:
            perturb.kill_strays(self.protected, self._note)
        except Exception as exc:                  # noqa: BLE001
            self._note(f"could not check for stray menus: {exc}")
        run.ended_wall_s = round(time.time(), 3)
        self.refresh()
        with self._lock:
            # Handed over under the lock, so no press can take the menu in between.
            self._last = run
            self._run, self._then = self._then, None
            queued = self._run
        self.say(f"[lab] {run.what}: rc={run.rc} accepted={run.accepted}"
                 + (f" error={run.error}" if run.error else ""))
        if queued is not None:
            queued.started_wall_s = round(time.time(), 3)
            threading.Thread(target=self._drive_revert, args=(queued,),
                             name="lab-revert", daemon=True).start()

    def _note(self, line: str) -> None:
        self.say(f"[lab] {line}")
        flow.note(self.log, flow.FAULT, label="menu", detail={"note": line[:200]})


def _landed(case: perturb.Case, text: str) -> Tuple[Optional[bool], str]:
    """Did the press put a fault on the station, and what says so. None: nobody can tell.

    The menu's own rc is 0 whatever the option did, and its ``[OK]`` is printed by the
    menu about the menu. The marker is the script's own record that a fault is up, so it is
    what counts — except for the options that clear their own, where its absence proves
    nothing and the menu's words are all there is.
    """
    if text.startswith("refused:"):
        return False, text.split("\n", 1)[0][:160]
    if case.clears_own_marker:
        said = "[OK]" in text or "active on" in text
        return said, ("the menu's own words; this option clears its marker, so there is "
                      "nothing on the station to check")
    try:
        up = perturb.fault_active()
    except perturb.StationUnreachable as exc:
        # Pressed, and possibly landed: saying "failed" would invite a second press.
        return None, f"pressed, but not confirmed: {exc}"
    if up:
        return True, "the marker is set"
    return False, "the marker is not set: the menu ran and no fault is up"


def _menu_lines(text: str) -> List[str]:
    """The script's own result lines, which are the ones an operator reads."""
    keep = [line.strip() for line in text.splitlines()
            if line.strip().startswith("[") or "ACTIVE FAULT" in line]
    return keep or [line.strip() for line in text.splitlines() if line.strip()][-6:]


# ---------------------------------------------------------------------------
# The merge
# ---------------------------------------------------------------------------

def _restarted(source: Source, raw: Dict[str, Any], cursor: int) -> bool:
    """Is the process behind this answer a different one from the cursor's?

    A cursor is a number in one process's count. A restarted station counts from one
    again, so every poll asked for beats after a number it would not reach for hours, got
    none, and was an ``ok`` poll of a lane that had stopped. Its ``instance`` says so where
    it has one. A station on older code has none, and there the tell is its numbering
    going backwards: a ring's last seq only grows for as long as one process holds it.
    """
    instance = str(raw.get("instance") or "")
    if instance and source.instance and instance != source.instance:
        return True
    last = (raw.get("counts") or {}).get("last_seq")
    return cursor > 0 and isinstance(last, int) and last < cursor


class Lab:
    """One merged ring, two sources, and an optional trigger."""

    def __init__(self, station: Source, analyst: Source,
                 store: Optional[Store] = None,
                 injector: Optional[Injector] = None,
                 poll_s: float = MERGE_POLL_S,
                 capacity: int = CAPACITY,
                 say: Callable[[str], None] = print) -> None:
        self.log = flow.FlowLog(flow.LAB, capacity=capacity)
        self.sources = {flow.STATION: station, flow.ANALYST: analyst}
        self.store = store
        self.injector = injector or Injector(self.log, enabled=False, say=say)
        self.poll_s = poll_s
        self.say = say
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._missed: Dict[str, int] = {flow.STATION: 0, flow.ANALYST: 0}

    # -- the loop ----------------------------------------------------------
    def start(self) -> "Lab":
        self._thread = threading.Thread(target=self._loop, name="lab-merge",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            self.merge_once()
            if self.injector.due():
                self.injector.refresh()

    def merge_once(self) -> int:
        """One pass over both sources. Never raises: a picture is not worth a crash."""
        taken = 0
        for side, source in self.sources.items():
            try:
                taken += self._take(side, source)
            except Exception as exc:              # noqa: BLE001 - reported on the page
                source.state = "error"
                source.detail = f"{type(exc).__name__}: {exc}"[:200]
        return taken

    def _take(self, side: str, source: Source) -> int:
        if source.log is not None:
            return self._take_local(side, source)
        if source.url:
            return self._take_remote(side, source)
        source.state = "not attached"
        return 0

    def _take_local(self, side: str, source: Source) -> int:
        cursor = self.log.cursor_for(side)
        piece = source.log.since(cursor)
        taken = self.log.absorb(piece.events, side)
        source.pulse = source.log.pulse()
        source.counts = source.log.counts()
        source.boot_id = source.log.boot_id
        source.absorbed += taken
        self._missed[side] += piece.missed
        source.state = "ok"
        source.detail = ""
        source.last_ok_wall_s = round(time.time(), 3)
        return taken

    def _take_remote(self, side: str, source: Source) -> int:
        cursor = self.log.cursor_for(side)
        raw = _get_json(f"{source.url.rstrip('/')}/flow?since={cursor}")
        if _restarted(source, raw, cursor):
            self._lost(side, source)
            self.log.forget_cursor(side)
            raw = _get_json(f"{source.url.rstrip('/')}/flow?since=0")
        source.instance = str(raw.get("instance") or "")
        events = [flow.FlowEvent.from_json(e) for e in raw.get("events") or ()]
        taken = self.log.absorb(events, side)
        source.pulse = dict(raw.get("pulse") or {})
        source.counts = dict(raw.get("counts") or {})
        source.boot_id = str(raw.get("boot_id") or "")
        source.absorbed += taken
        self._missed[side] += int(raw.get("missed") or 0)
        source.state = "ok"
        source.detail = ""
        source.last_ok_wall_s = round(time.time(), 3)
        return taken

    def _lost(self, side: str, source: Source) -> None:
        """Close what the process that went away left open, and count that it went.

        Its spans never end on their own: the new process numbers its spans from one
        again, so a BEGIN of the old one stayed busy on the page for as long as the lab
        ran, or was closed by an unrelated END that happened to reuse its token. Each is
        closed here, by the lab and saying so, with no ``mono_s``: the station never said
        when it stopped, and a time on its clock would be the lab's invention.
        """
        now = round(time.time(), 3)
        lost = self.log.open_spans(side)
        self.log.absorb([flow.FlowEvent(
            seq=0, side=side, stage=begin.stage, phase=flow.END, label=begin.label,
            status=flow.ERROR, incident_id=begin.incident_id, span=begin.span,
            boot_id=begin.boot_id, wall_s=now,
            detail={"error": f"the {side} process restarted before this ended",
                    "closed_by": flow.LAB}) for begin in lost], side)
        source.restarts += 1
        source.restarted_wall_s = now
        self.say(f"[lab] the {side}'s process restarted: reading it from its first beat, "
                 f"{len(lost)} open span(s) of the old one closed")

    # -- what a browser reads ----------------------------------------------
    def state(self, since: int = 0) -> Dict[str, Any]:
        piece = self.log.since(since)
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "events": [e.as_json() for e in piece.events],
            "last_seq": piece.last_seq,
            # Two different holes, never added up. ``missed`` is what THIS ring dropped
            # before the browser's cursor; ``missed_upstream`` is what a side's own ring
            # had already dropped before the lab got there. A viewer that summed them
            # would report the same lost beat twice.
            "missed": piece.missed,
            "missed_upstream": dict(self._missed),
            "counts": self.log.counts(),
            "pulses": {side: source.pulse for side, source in self.sources.items()},
            "sources": {side: source.as_json()
                        for side, source in self.sources.items()},
            "fault": self.injector.status(),
        }

    def topology(self) -> Dict[str, Any]:
        out = flow.topology()
        out["faults"] = self.injector.catalogue()
        out["poll_ms"] = DEFAULT_POLL_MS
        out["store"] = self.store.root if self.store else ""
        return out

    def incident_flow(self, incident_id: str) -> Optional[Dict[str, Any]]:
        """One finished incident, rebuilt from its documents rather than from the ring.

        The ring is short and was not running when an older incident happened. These beats
        carry no ``seq`` a browser cursor could use and are never absorbed, because they
        are a second account of the same events: mixing them into the live timeline would
        draw every stage twice.
        """
        if self.store is None:
            return None
        envelope = self.store.load(incident_id)
        if not envelope.observations:
            return None
        events = flow.from_envelope(envelope, incident_id)
        return {"incident_id": incident_id,
                "from": "documents",
                "events": [e.as_json() for e in events]}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

#: The header a press carries the page's token in. Custom on purpose: a cross-site page
#: cannot set it without a preflight, and the preflight is never answered.
TOKEN_HEADER = "X-Lab-Token"  # nosec B105 - a header name, not a credential

_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{16,}")


def own_names(extra: Iterable[str] = ()) -> frozenset:
    """The names this lab answers to, besides any IP literal.

    A rebinding attack needs a NAME — the attacker's, pointed at 127.0.0.1 — so a numeric
    ``Host`` is always this box, and a name is accepted only when it is one this box calls
    itself or one the operator added with ``--allow-host``.
    """
    names = {"localhost"}
    for name in (socket.gethostname(), socket.getfqdn(), *extra):
        if name:
            names.add(name.lower().rstrip("."))
    return frozenset(names)


def host_name(header: str) -> str:
    """The name in a ``Host`` header, without its port."""
    value = (header or "").strip()
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else ""
    name, sep, port = value.rpartition(":")
    return name if sep and port.isdigit() else value


def foreign_host(header: Optional[str], names: frozenset) -> str:
    """Why a request's ``Host`` is not this lab, or "" when it is."""
    name = host_name(header or "")
    if not name:
        return "a request that names no Host is not one a browser sends"
    try:
        ipaddress.ip_address(name)
        return ""
    except ValueError:
        pass
    if name.lower().rstrip(".") in names:
        return ""
    return (f"this lab does not answer to {name!r}: a name that resolves here and is not "
            f"one this box calls itself is how a page elsewhere reaches a lab on loopback. "
            f"Start it with --allow-host {name} if that name is yours")


def not_this_page(headers, names: frozenset) -> str:
    """Why a mutating request did not come from the page this server wrote, or "".

    Shared with the incident wall, whose one mutating route deletes a store: the same
    two attacks reach it from the same browser.
    """
    host = headers.get("Host") or ""
    why = foreign_host(host, names)
    if why:
        return why
    # Sent by every current browser, and the plainest statement of the attack.
    site = (headers.get("Sec-Fetch-Site") or "").lower()
    if site and site not in ("same-origin", "none"):
        return f"a {site} press is not this page's own"
    origin = headers.get("Origin")
    if origin is not None and origin.rstrip("/").lower() not in (
            f"http://{host}".lower(), f"https://{host}".lower()):
        return f"a press from {origin} is not this page's own"
    return ""


def nav_link(url: str, log=print, what: str = "link") -> str:
    """A link to the other page (wall <-> lab), or "" when there is none or it is unsafe.

    A plain http(s) URL, or ``:PORT`` — the other page on whatever host the browser used to
    reach this one, which is the only form that works through a port-forward: the wall and
    the lab are two pods, and the address a pod knows itself by is not the one the browser
    typed. It reaches the page as an ``href``, so any other scheme is dropped.
    """
    url = (url or "").strip()
    if not url:
        return ""
    if re.fullmatch(r":\d{2,5}", url) or re.fullmatch(r"https?://[^\s\"'<>]+", url):
        return url
    log(f"[nav] ignoring {what} {url!r} (only http(s):// or :PORT)")
    return ""


def make_handler(lab: Lab, poll_ms: int = DEFAULT_POLL_MS, token: Optional[str] = None,
                 hosts: Iterable[str] = (), wall_url: str = ""):
    """The lab's HTTP surface. ``token`` is minted per process unless a test pins one."""
    token = token or secrets.token_urlsafe(24)
    if not _TOKEN_SHAPE.fullmatch(token):
        raise ValueError("a lab token is at least 16 URL-safe characters: it is written "
                         "into the page's script as it is")
    names = own_names(hosts)
    html = page(poll_ms, token, wall_url).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "np-lab/1"
        protocol_version = "HTTP/1.1"
        lab_token = token

        def log_message(self, *args) -> None:
            pass                      # one line per poll per browser is not observability

        def do_GET(self) -> None:                              # noqa: N802
            path = urlparse(self.path)
            # Every read, and not only the presses: the page carries the token, and a
            # rebound name that could read the page could press with it.
            why = foreign_host(self.headers.get("Host"), names)
            if why:
                return self._refuse(403, why)
            if path.path in ("/", "/index.html"):
                return self._send(200, html, "text/html; charset=utf-8")
            if path.path == "/api/topology":
                return self._json(200, lab.topology())
            if path.path == "/api/flow":
                return self._json(200, lab.state(_since(path.query)))
            if path.path == "/api/faults":
                return self._json(200, lab.injector.catalogue())
            if path.path == "/api/fault":
                return self._json(200, lab.injector.status())
            found = _INCIDENT_FLOW.match(path.path)
            if found:
                one = lab.incident_flow(found.group("id"))
                if one is None:
                    return self._json(404, {"error": "nothing stored for it here",
                                            "incident_id": found.group("id")})
                return self._json(200, one)
            self._send(404, b"not found\n", "text/plain; charset=utf-8")

        do_HEAD = do_GET

        def do_POST(self) -> None:                             # noqa: N802
            path = urlparse(self.path).path
            if path not in ("/api/inject", "/api/revert", "/api/sim/start", "/api/sim/stop"):
                self.close_connection = True           # its body was never read
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            why = self._not_this_page()
            if why:
                return self._refuse(403, why)
            if self.headers.get_content_type() != "application/json":
                return self._refuse(415, "a press is JSON: the page sends it that way, and "
                                         "a form on another site cannot")
            given = self.headers.get(TOKEN_HEADER, "")
            if not hmac.compare_digest(given.encode("utf-8", "replace"),
                                       token.encode("utf-8")):
                return self._refuse(403, f"a press carries the {TOKEN_HEADER} this "
                                         f"process wrote into its own page; reload it")
            body = self._body()
            if body is None:
                return
            if path == "/api/revert":
                status, payload = lab.injector.revert()
                return self._json(status, payload)
            if path in ("/api/sim/start", "/api/sim/stop"):
                # Only a simulated station has these presses (``sim.control``); a real
                # one's daemons are the operator's, and nothing here starts or stops them.
                press = getattr(lab.injector, "start_station" if path.endswith("start")
                                else "stop_station", None)
                if press is None:
                    return self._json(404, {"error": "the station is not simulated: its "
                                                     "daemons are not this lab's to start "
                                                     "or stop"})
                status, payload = press()
                return self._json(status, payload)
            try:
                case = str((json.loads(body or "{}") or {}).get("case") or "")
            except json.JSONDecodeError as exc:
                return self._json(400, {"error": f"bad JSON: {exc}"})
            if not case:
                return self._json(400, {"error": "inject needs a case slug"})
            status, payload = lab.injector.inject(case)
            self._json(status, payload)

        def _not_this_page(self) -> str:
            """Why a press did not come from this lab's own page, or ""."""
            return not_this_page(self.headers, names)

        def _refuse(self, status: int, why: str) -> None:
            # The connection goes with the answer: a body left unread in a keep-alive
            # socket is parsed as the next request.
            self.close_connection = True
            self._json(status, {"error": why})

        def _body(self) -> Optional[str]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._refuse(400, "Content-Length is not a number")
                return None
            if length > MAX_BODY_BYTES:
                self._refuse(413, f"body over {MAX_BODY_BYTES} B")
                return None
            if length <= 0:
                return ""
            return self.rfile.read(length).decode("utf-8", "replace")

        def _json(self, status: int, payload: Dict[str, Any]) -> None:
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


def _since(query: str) -> int:
    for part in (query or "").split("&"):
        name, _, value = part.partition("=")
        if name == "since":
            try:
                return int(value)
            except ValueError:
                return 0
    return 0


def start(lab: Lab, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          poll_ms: int = DEFAULT_POLL_MS, log=print,
          hosts: Iterable[str] = (), wall_url: str = "") -> ThreadingHTTPServer:
    """Serve the lab on a daemon thread and return the server."""
    server = ThreadingHTTPServer((host, port), make_handler(
        lab, poll_ms, hosts=hosts, wall_url=nav_link(wall_url, log, "wall URL")))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="lab", daemon=True).start()
    lab.start()
    log(f"[lab] flow visualiser on http://{host}:{port} — "
        f"station {lab.sources[flow.STATION].as_json()['where']}, "
        f"analyst {lab.sources[flow.ANALYST].as_json()['where']}, "
        + ("drives a SIMULATED station" if getattr(lab.injector, "simulated", False)
           else "CAN press the station's fault menu" if lab.injector.enabled
           else "read-only (no --inject)"))
    return server


def serve(lab: Lab, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          poll_ms: int = DEFAULT_POLL_MS, log=print, hosts: Iterable[str] = (),
          wall_url: str = "") -> None:
    server = start(lab, host, port, poll_ms, log, hosts, wall_url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        log("\n[lab] stopped")
    finally:
        lab.stop()
        server.shutdown()
        server.server_close()


def page(poll_ms: int = DEFAULT_POLL_MS, token: str = "", wall_url: str = "") -> str:  # nosec B107 - an empty default: no token = a read-only page
    return (_PAGE_HTML.replace("__POLL_MS__", str(int(poll_ms)))
            .replace("__LAB_TOKEN__", json.dumps(token))
            .replace("__WALL_URL__", json.dumps(nav_link(wall_url))))


# ---------------------------------------------------------------------------
# The page. Plain HTML/CSS/SVG/JS, no build step, no dependency — the same choice as
# every other process here, for the same reason: it has to be readable by whoever is
# debugging it at two in the morning on a box with nothing installed.
#
# What the picture is allowed to say with colour: STATE, and nothing else. The status
# palette is the wall's, unchanged, and every state carries an icon and a word as well as
# a hue. There is exactly one non-status colour on the page — accent blue, for structure
# and for the one chart's line — so nothing on it can be mistaken for a grade. The chart
# is per process (small multiples) rather than two series on one pair of axes: the two
# daemons are graded against budgets an order of magnitude apart, and one shared axis
# would either hide the tighter one or need a second scale.
# ---------------------------------------------------------------------------
_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PTP Pipeline Lab</title>
<style>
  :root{
    --surface-0:#0d0d0d; --surface-1:#1a1a19; --surface-2:#222220;
    --ink:#ffffff; --ink-2:#c3c2b7; --muted:#95938b;
    --border:rgba(255,255,255,0.10); --hair:#2c2c2a;
    --wash:rgba(255,255,255,0.04);
    /* status palette (fixed, dark-surface) — reserved for state, never decorative */
    --good:#0ca30c; --warning:#fab219; --serious:#ec835a; --critical:#d03b3b;
    /* the one structural hue: categorical slot 1, dark step. Never a grade. */
    --accent:#3987e5;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--surface-0);color:var(--ink);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:13px;}
  code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}
  .dim{color:var(--muted);}

  /* ---- header ---- */
  header{position:sticky;top:0;z-index:5;display:flex;align-items:flex-start;gap:26px;
    padding:10px 18px;background:var(--surface-1);border-bottom:1px solid var(--border);}
  header h1{font-size:15px;margin:0;letter-spacing:.02em;font-weight:600;white-space:nowrap;}
  #stamp{display:block;color:var(--muted);font-size:11px;margin-top:2px;
    font-variant-numeric:tabular-nums;font-weight:400;}
  .kpis{display:flex;align-items:flex-start;gap:22px;}
  .kpi{display:flex;flex-direction:column;gap:2px;line-height:1.1;min-width:0;}
  .kpi .lab{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:600;
    letter-spacing:.08em;text-transform:uppercase;color:var(--muted);}
  .kpi .num{font-size:15px;font-weight:600;color:var(--ink-2);white-space:nowrap;
    overflow:hidden;text-overflow:ellipsis;max-width:32ch;}
  .kpi.hero .num{font-size:24px;font-weight:650;letter-spacing:-.01em;color:var(--ink);}
  .kpi.hero .lab{color:var(--ink-2);}
  .hright{margin-left:auto;display:flex;align-items:center;gap:14px;}
  .links{display:flex;flex-direction:column;align-items:flex-end;gap:3px;
    font-size:10px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);
    white-space:nowrap;}
  /* The way to the other page: navigation, so a neutral outline and never a status hue. */
  .navbtn{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:600;
    letter-spacing:.06em;text-transform:uppercase;color:var(--ink);text-decoration:none;
    border:1px solid rgba(255,255,255,.28);border-radius:6px;padding:5px 11px;
    white-space:nowrap;}
  .navbtn:hover{background:var(--surface-2);border-color:var(--ink-2);}
  .navbtn:focus-visible{outline:2px solid var(--ink-2);outline-offset:2px;}
  .navbtn[hidden]{display:none;}
  .offline{background:var(--warning);color:#2a1e00;text-align:center;font-size:12px;
    font-weight:600;padding:4px;display:none;}
  .offline.show{display:block;}

  /* ---- panels ---- */
  main{padding:14px 18px 40px;display:flex;flex-direction:column;gap:14px;}
  .panel{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
    padding:12px 14px 14px;}
  .panel>h2{margin:0 0 10px;font-size:10px;font-weight:700;letter-spacing:.1em;
    text-transform:uppercase;color:var(--muted);display:flex;align-items:baseline;gap:10px;}
  .panel>h2 .sub{font-weight:400;letter-spacing:.02em;text-transform:none;font-size:11px;}
  /* A panel folded to one line: its title, and what state it is in, beside it. */
  details.panel>summary{list-style:none;cursor:pointer;display:flex;align-items:center;
    gap:10px;font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
    color:var(--muted);margin:0;}
  details.panel>summary::-webkit-details-marker{display:none;}
  details.panel>summary .sub{font-weight:400;letter-spacing:.02em;text-transform:none;
    font-size:11.5px;color:var(--ink-2);min-width:0;overflow:hidden;text-overflow:ellipsis;
    white-space:nowrap;flex:1;}
  details.panel>summary .chev{margin-left:auto;color:var(--muted);transition:transform .12s;}
  details.panel[open]>summary .chev{transform:rotate(90deg);}
  details.panel[open]>summary{margin-bottom:10px;}
  details.panel>summary:hover{color:var(--ink-2);}
  /* the graph's legend: the vocabulary the boxes use, once, as glyph + word */
  .legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:11px;color:var(--muted);
    font-weight:400;letter-spacing:.02em;text-transform:none;}
  .legend b{font-weight:700;margin-right:3px;}
  .legend .l-feed b{color:var(--warning);} .legend .l-busy b{color:var(--accent);}
  .legend .l-ok b{color:var(--good);} .legend .l-bad b{color:var(--serious);}
  .legend .l-ask b{color:var(--ink-2);} .legend .l-hold b{color:var(--serious);}
  .two{display:grid;gap:14px;grid-template-columns:minmax(0,1fr) minmax(0,1fr);}
  @media (max-width:1100px){ .two{grid-template-columns:minmax(0,1fr);} }

  /* ---- state, everywhere: an icon, a word, then a hue ---- */
  .badge{display:inline-flex;align-items:center;gap:6px;font-weight:700;font-size:11px;
    padding:2px 8px;border-radius:7px;letter-spacing:.03em;white-space:nowrap;
    border:1px solid var(--border);color:var(--ink-2);}
  .badge .icon{font-size:11px;line-height:1;}
  .badge.s-ok{color:#04270a;background:var(--good);}
  .badge.s-busy{color:#03182c;background:var(--accent);}
  .badge.s-error{color:#fff;background:var(--critical);}
  .badge.s-not_run,.badge.s-warn{color:#2a1e00;background:var(--warning);}
  .badge.s-denied,.badge.s-timeout{color:#2a1200;background:var(--serious);}
  .badge.s-empty{color:var(--ink-2);background:var(--surface-2);}
  .badge.s-idle{color:var(--muted);background:transparent;}
  .chip{display:inline-flex;align-items:center;gap:4px;font-size:10px;color:var(--muted);
    border:1px solid var(--border);padding:1px 6px;border-radius:6px;
    text-transform:uppercase;letter-spacing:.05em;white-space:nowrap;}
  /* red as a rule, never as letters: #d03b3b at 10px is under the 4.5:1 floor */
  .chip.bad{color:var(--ink);border-color:var(--critical);background:rgba(208,59,59,.18);}
  .chip.warnish{color:var(--ink-2);border-color:rgba(250,178,25,.55);}
  .chip.okish{color:var(--ink-2);border-color:rgba(12,163,12,.55);}

  /* ---- the trigger ---- */
  .fault-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;
    padding:8px 10px;border:1px solid var(--border);border-radius:9px;
    background:var(--surface-2);margin-bottom:10px;}
  .fault-bar[hidden]{display:none;}
  .fault-bar .mk{font-size:12px;color:var(--ink-2);min-width:0;overflow:hidden;
    text-overflow:ellipsis;white-space:nowrap;flex:1;}
  button{font-family:inherit;font-size:12px;color:var(--ink-2);cursor:pointer;
    background:var(--surface-2);border:1px solid var(--border);border-radius:8px;
    padding:5px 10px;}
  button:hover:not(:disabled){color:var(--ink);border-color:rgba(255,255,255,.28);}
  button:disabled{opacity:.42;cursor:not-allowed;}
  button:focus-visible{outline:2px solid var(--ink-2);outline-offset:2px;}
  #revert{border-color:rgba(12,163,12,.5);}
  .fams{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));}
  .fam h3{margin:0 0 3px;font-size:10px;font-weight:700;letter-spacing:.1em;
    text-transform:uppercase;color:var(--ink-2);}
  .fam .note{margin:0 0 7px;font-size:11px;color:var(--muted);line-height:1.4;}
  .cases{display:flex;flex-wrap:wrap;gap:7px;}
  button.case{display:flex;flex-direction:column;align-items:flex-start;gap:3px;
    text-align:left;max-width:270px;padding:6px 9px;}
  button.case b{font-size:11px;color:var(--ink);font-weight:600;letter-spacing:.01em;}
  button.case .what{font-size:10px;color:var(--muted);line-height:1.35;}
  button.case.armed{border-color:var(--warning);background:rgba(250,178,25,.14);}
  button.case.armed b{color:var(--ink);}
  button.case.armed .what{color:var(--ink-2);}

  /* ---- the graph ---- */
  svg{display:block;width:100%;height:auto;}
  svg text{fill:var(--ink-2);font-family:system-ui,sans-serif;}
  .lane{fill:var(--muted);font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;}
  .nbox{fill:var(--surface-2);stroke:var(--hair);stroke-width:1;}
  .node.lab .nbox{stroke-dasharray:3 3;stroke:var(--muted);}
  .n-title{fill:var(--ink);font-size:13.5px;font-weight:600;}
  .n-state{font-size:11px;font-weight:600;letter-spacing:.03em;}
  .n-meta{fill:var(--muted);font-size:10.5px;font-variant-numeric:tabular-nums;}
  .node{cursor:pointer;}
  .node .hit{fill:transparent;}
  .node.sel .nbox{stroke:var(--ink-2);}
  .node:hover .nbox{stroke:rgba(255,255,255,.3);}
  .ring{fill:none;stroke:var(--accent);stroke-width:1;opacity:0;}
  .node.s-busy .ring{opacity:.9;}
  .node.s-busy .nbox{stroke:var(--accent);}
  .node.s-ok .bar{fill:var(--good);} .node.s-empty .bar{fill:var(--ink-2);}
  .node.s-denied .bar,.node.s-timeout .bar{fill:var(--serious);}
  .node.s-error .bar{fill:var(--critical);} .node.s-not_run .bar{fill:var(--warning);}
  .node.s-busy .bar{fill:var(--accent);} .node.s-idle .bar{fill:var(--hair);}
  .node.s-ok .n-state{fill:var(--good);} .node.s-empty .n-state{fill:var(--ink-2);}
  .node.s-denied .n-state,.node.s-timeout .n-state{fill:var(--serious);}
  /* the word stays in ink on red: the hue is on the bar and the border */
  .node.s-error .n-state{fill:var(--ink);} .node.s-not_run .n-state{fill:var(--warning);}
  .node.s-busy .n-state{fill:var(--accent);} .node.s-idle .n-state{fill:var(--muted);}
  /* Three states no beat ever carries, for the two boxes whose work is not a step:
     `feeding`/`quiet` for the log lines, `watching` for the analyzer between decisions.
     Yellow on the logs is the one place on this page where the warning hue does not mean
     "something is wrong" — it means "this is moving" — so that tile always says which,
     in a word, right next to it. */
  .node.s-feeding .bar,.node.s-feeding .n-state{fill:var(--warning);}
  .node.s-feeding .nbox{stroke:rgba(250,178,25,.55);}
  .node.s-feeding .ring{stroke:var(--warning);opacity:.55;}
  .node.s-quiet .bar{fill:var(--hair);} .node.s-quiet .n-state{fill:var(--muted);}
  .node.s-watching .bar,.node.s-watching .n-state{fill:var(--good);}
  /* an incident is open: the status hue on the dot and the border, the words stay ink */
  .node.s-holding .bar{fill:var(--serious);} .node.s-holding .n-state{fill:var(--ink);}
  .node.s-holding .nbox{stroke:rgba(236,131,90,.6);}

  /* a wire. Three of them are stages of their own (the table says which) and wear their
     own last outcome; the rest are the chain, and grey until something crosses them. */
  .edge{stroke:#3a3a37;stroke-width:1.5;fill:none;}
  .edge.back{stroke-dasharray:4 4;stroke:#3a3a37;stroke-width:1;}
  .wire .hitline{stroke:transparent;stroke-width:12;fill:none;}
  .wire.pick{cursor:pointer;}
  .wire.s-ok .edge{stroke:#2f6b2f;} .wire.s-empty .edge{stroke:#4a4a46;}
  .wire.s-denied .edge,.wire.s-timeout .edge{stroke:var(--serious);}
  .wire.s-error .edge{stroke:var(--critical);}
  .wire.s-not_run .edge{stroke:var(--warning);}
  .wire.s-busy .edge{stroke:var(--accent);}
  .wire.flow .edge{stroke:var(--warning);}      /* lines are arriving right now */
  /* a loopback in flight. Thicker without the motion too, because the round trip is the one
     step here that crosses back over the machine boundary and it lasts three seconds. */
  .wire.going .edge{stroke-width:2;}
  .wire.sel .edge{stroke:var(--ink-2);}
  .wire.pick:hover .edge{stroke:rgba(255,255,255,.35);}
  /* last, and on the path rather than the group, because a paint rewrites the group's
     class every two seconds and would take the flash away mid-flight. */
  .edge.lit{stroke:var(--accent);stroke-width:2;}
  .bound{stroke:var(--hair);stroke-width:1;stroke-dasharray:2 5;}
  .elab{fill:var(--muted);font-size:10.5px;}
  .pip{fill:var(--accent);opacity:0;r:3px;}
  .wire.flow .pip{fill:var(--warning);}
  /* the tool fan. A chip is a name with a status glyph in front of it, and by default that
     glyph is the only colour on it: a border per chip made seven green outlines shout as
     loudly as the pipeline. Only the states a reader has to do something about — running
     now, refused, timed out, failed — are allowed to outline themselves. */
  .fanchip rect{fill:var(--surface-1);stroke:var(--hair);}
  .fanchip text{font-size:11px;fill:var(--ink-2);}
  .fanchip .fs{font-size:10.5px;font-weight:700;}
  .fanchip.s-ok .fs{fill:var(--good);}
  .fanchip.s-empty .fs{fill:var(--ink-2);}
  .fanchip.s-not_run .fs{fill:var(--warning);}
  .fanchip.s-idle .fs{fill:var(--muted);}
  .fanchip.s-denied rect,.fanchip.s-timeout rect{stroke:var(--serious);}
  .fanchip.s-denied .fs,.fanchip.s-timeout .fs{fill:var(--serious);}
  .fanchip.s-error rect{stroke:var(--critical);} .fanchip.s-error .fs{fill:var(--ink);}
  .fanchip.s-busy rect{stroke:var(--accent);} .fanchip.s-busy .fs{fill:var(--accent);}
  .fanchip:hover rect{stroke:rgba(255,255,255,.3);}
  /* the bus is a bracket, not a wire: dotted, hairline, and it never takes a status */
  .fanbus{stroke:var(--hair);stroke-width:1;stroke-dasharray:1 3;fill:none;opacity:.75;}
  .fanstub{stroke:var(--hair);stroke-width:1;fill:none;}
  .fanchip.s-busy .fanstub{stroke:var(--accent);}   /* trace the one that is running */
  /* a tool the RCA agent asked for: the tick is dashed like the loopback wire that asked */
  .fanchip.asked .fanstub{stroke-dasharray:3 2;}

  /* motion is an enhancement: with it off, an edge still lights and a node still
     says "busy" in a word. Nothing here is the only carrier of anything. */
  @media (prefers-reduced-motion: no-preference){
    @keyframes pipgo{from{transform:translate(0,0);opacity:1}
                     to{transform:translate(var(--dx),var(--dy));opacity:.15}}
    .pip.go{animation:pipgo .85s linear 1;}
    /* the loopback, while it is open: the dashes march the way the request travels and the
       pip keeps going round instead of flashing once. A single 900 ms flash is what made it
       unnoticeable — by the time a reader looks up, it has already happened. */
    @keyframes march{to{stroke-dashoffset:-9}}
    .wire.going .edge{animation:march .5s linear infinite;}
    .wire.going .pip{animation:pipgo 1.4s linear infinite;}
    @keyframes ringpulse{0%{opacity:.25}50%{opacity:.95}100%{opacity:.25}}
    .node.s-busy .ring{animation:ringpulse 1.4s ease-in-out infinite;}
    .node.s-feeding .ring{animation:ringpulse 2.6s ease-in-out infinite;}
  }

  /* ---- charts ---- */
  /* never wider than the chart was drawn for: stretched, its 9 px axis text became 20 px */
  #charts{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));}
  figure.ch{margin:0;border:1px solid var(--hair);border-radius:9px;padding:8px 10px 4px;}
  figure.ch figcaption{display:flex;align-items:baseline;gap:9px;flex-wrap:wrap;
    margin-bottom:2px;}
  .ch-t{font-size:12px;font-weight:600;color:var(--ink);}
  .ch-v{font-size:12px;color:var(--ink-2);font-variant-numeric:tabular-nums;}
  .grid{stroke:var(--hair);stroke-width:1;}
  .axis{fill:var(--muted);font-size:9px;font-variant-numeric:tabular-nums;}
  .breach{fill:var(--critical);}
  .bline{stroke:var(--critical);stroke-width:1;stroke-dasharray:4 3;}
  .blab{fill:var(--ink-2);font-size:9px;}
  .line{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round;}
  .last{fill:var(--accent);}
  .dlab{fill:var(--ink);font-size:10px;font-weight:600;}
  .cross{stroke:var(--ink-2);stroke-width:1;opacity:0;}
  table{border-collapse:collapse;font-size:11px;margin-top:6px;}
  th,td{border-bottom:1px solid var(--hair);padding:2px 10px 2px 0;text-align:left;
    font-variant-numeric:tabular-nums;}
  th{color:var(--muted);font-weight:600;}
  details>summary{cursor:pointer;color:var(--muted);font-size:11px;margin-top:8px;}

  /* ---- strips ---- */
  .strip{margin-bottom:10px;}
  .strip h3{margin:0 0 2px;font-size:10px;font-weight:700;letter-spacing:.09em;
    text-transform:uppercase;color:var(--ink-2);}
  .strip .clock{font-size:10px;color:var(--muted);font-weight:400;letter-spacing:.02em;
    text-transform:none;}
  .rowlab{fill:var(--muted);font-size:9px;}
  .rowline{stroke:var(--hair);stroke-width:1;}
  .nowline{stroke:var(--ink-2);stroke-width:1;opacity:.45;}
  .mk{stroke:none;}
  .mk.s-ok{fill:var(--good);} .mk.s-empty{fill:var(--ink-2);}
  .mk.s-denied,.mk.s-timeout{fill:var(--serious);}
  .mk.s-error{fill:var(--critical);} .mk.s-not_run{fill:var(--warning);}
  .mk.s-busy{fill:var(--accent);} .mk.s-idle,.mk.s-{fill:var(--muted);}
  /* a moment the DETECTOR decided something: its grade, the same hue the wall's tile
     would take for it. Grades and statuses are different facts and share no class. */
  .mk.g-critical{fill:var(--critical);} .mk.g-major{fill:var(--serious);}
  .mk.g-warning{fill:var(--warning);} .mk.g-info{fill:var(--good);}

  /* ---- inspect ---- */
  .facts{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:11px;}
  .facts .k{color:var(--muted);white-space:nowrap;}
  .facts .v{color:var(--ink-2);word-break:break-word;}
  .beats{list-style:none;margin:8px 0 0;padding:0;font-size:11px;
    font-family:ui-monospace,Menlo,monospace;}
  .beats li{padding:2px 0;border-bottom:1px solid var(--hair);color:var(--ink-2);
    display:flex;gap:8px;}
  .beats li .t{color:var(--muted);font-variant-numeric:tabular-nums;flex:none;}
  .beats li .w{flex:none;font-weight:700;}
  .tip{position:fixed;z-index:20;pointer-events:none;display:none;max-width:420px;
    background:#000;border:1px solid var(--border);border-radius:8px;padding:7px 9px;
    font-size:11px;line-height:1.45;color:var(--ink-2);white-space:pre-line;
    box-shadow:0 8px 24px rgba(0,0,0,.6);}
  .tip b{color:var(--ink);}
</style>
</head>
<body>
<div class="offline" id="offline">the lab is not answering — what is on screen is the last good read</div>
<header>
  <h1>PTP Pipeline Lab<span id="stamp">connecting…</span></h1>
  <div class="kpis">
    <div class="kpi hero"><span class="lab"><span class="icon" id="now-ic">·</span>happening now</span><span class="num" id="now-v">—</span></div>
    <div class="kpi"><span class="lab">incident</span><span class="num" id="inc-v">—</span></div>
    <div class="kpi"><span class="lab">station says</span><span class="num" id="dec-v">—</span></div>
    <div class="kpi"><span class="lab">fault on the station</span><span class="num" id="flt-v">—</span></div>
  </div>
  <div class="hright">
    <div class="links" id="links"></div>
    <a class="navbtn" id="towall" hidden title="Open the incident wall: every incident and its report">Wall ↗</a>
  </div>
</header>
<main>
  <section class="panel">
    <h2>the pipeline, right now
      <span class="legend"><span class="l-feed"><b>≡</b>log lines arriving</span>
        <span class="l-busy"><b>◌</b>working</span><span class="l-hold"><b>●</b>incident open</span>
        <span class="l-ok"><b>✓</b>last step ok</span>
        <span class="l-bad"><b>⊘</b>denied / timed out</span>
        <span class="l-ask"><b>↩</b>a tool the RCA agent asked for</span></span></h2>
    <svg id="graph" viewBox="0 0 1092 212" role="img"
      aria-label="the pipeline as a graph of stages, live"></svg>
  </section>

  <div class="two">
    <section class="panel">
      <h2>offset vs budget <span class="sub">per daemon, log scale — the line it is graded against in red</span></h2>
      <div id="charts"><p class="dim" id="charts-empty">no measurement has arrived yet.</p></div>
      <details id="chart-table"><summary>the same numbers, as a table</summary><div id="ctab"></div></details>
    </section>

    <section class="panel">
      <h2>what happened <span class="sub">each box on its own clock</span></h2>
      <div id="strips"><p class="dim">nothing yet.</p></div>
    </section>
  </div>

  <details class="panel" id="trigger">
    <summary>break something
      <span class="badge s-idle" id="fb-badge"><span class="icon">·</span>unknown</span>
      <span class="sub" id="trig-sub"></span><span class="chev">▸</span></summary>
    <div class="fault-bar sim-bar" id="sim-bar" hidden>
      <span class="chip warnish">SIMULATED station</span>
      <span class="mk" id="sim-phase">—</span>
      <span id="sim-run" class="dim"></span>
      <button id="sim-start" type="button">start the simulated daemons</button>
      <button id="sim-stop" type="button">stop them</button>
    </div>
    <div class="fault-bar">
      <span class="mk" id="fb-mk">—</span>
      <span id="fb-run" class="dim"></span>
      <button id="revert" disabled>revert the active fault</button>
    </div>
    <div class="fams" id="fams"></div>
  </details>

  <details class="panel" id="inspect">
    <summary>the last beat, in words <span class="sub" id="ins-sub">click a box or a wire</span><span class="chev">▸</span></summary>
    <div class="facts" id="ins-facts"></div>
    <ul class="beats" id="ins-beats"></ul>
  </details>
</main>
<div class="tip" id="tip"></div>
<script>
"use strict";
const POLL_MS = __POLL_MS__;
const LAB_TOKEN = __LAB_TOKEN__;     // this process's, written into its own page
// The incident wall, or "" for no button: an http(s) URL, or ":PORT" on this page's host.
const WALL_URL = __WALL_URL__;
const SVGNS = "http://www.w3.org/2000/svg";

// Status vocabulary. The word is not decoration: it is the carrier, and the hue agrees
// with it. `busy` is never emitted by anything — it is what a BEGIN with no END means, and
// the last three are not statuses at all: they are what the two boxes whose work is a
// stream rather than a step are doing (see `stateOf`).
const WORD = {ok:"ok", empty:"empty", denied:"denied", timeout:"timeout", error:"error",
              not_run:"not run", busy:"busy", idle:"idle", "":"done",
              feeding:"lines arriving", quiet:"nothing new", watching:"watching",
              holding:"incident open"};
const ICON = {ok:"✓", empty:"∅", denied:"⊘", timeout:"⧖", error:"✕", not_run:"–",
              busy:"◌", idle:"·", "":"•", feeding:"≡", quiet:"·", watching:"◦", holding:"●"};
const GRADE_CLASS = {critical:"s-error", major:"s-error", warning:"s-warn",
                     info:"s-ok"};

const S = {topo:null, since:0, stages:{}, tools:{}, events:[], pulses:{},
           sources:{}, fault:null, counts:{}, missed:0, sel:"", armed:"", armedAt:0,
           byCode:{}, feed:{lines:null, at:0},
           // the run the tool fan is scoped to, and which of its tools the RCA agent
           // asked for over the loopback rather than the station's own agent choosing
           run:"", asked:{}};

function esc(s){ return String(s==null?"":s).replace(/[&<>"']/g,
  c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
// What a tooltip may contain: text, and <b>. Its text comes from beats a remote process
// wrote, and one writer that forgot esc() would otherwise be a script on a page that can
// press a fault — so the sink allows the one tag the writers use and nothing else.
function tipHtml(s){ return String(s==null?"":s).replace(/<(?!\/?b>)/g, "&lt;"); }
function num(v,d){ return (v==null||v==="") ? "—" : Number(v).toFixed(d==null?1:d); }
function ago(wall){ return wall==null ? "" : Math.max(0, Math.round(Date.now()/1000-wall))+" s ago"; }
function fmtTick(v){          // exact powers of ten only: no decimals to trim
  if(v < 1000) return v+" ns";
  if(v < 1e6) return (v/1e3)+" µs";
  if(v < 1e9) return (v/1e6)+" ms";
  return (v/1e9)+" s";
}
function fmtNs(v){
  const a = Math.abs(v);
  if(a < 1000) return Math.round(v)+" ns";
  if(a < 1e6) return (v/1e3).toFixed(a<1e4?1:0)+" µs";
  if(a < 1e9) return (v/1e6).toFixed(a<1e7?1:0)+" ms";
  return (v/1e9).toFixed(2)+" s";
}
function fmtVal(v){           // a detail value as a person would write it, not as JSON
  if(v == null) return "";
  if(typeof v === "string") return v;
  if(Array.isArray(v)) return v.join(", ");
  if(typeof v === "object") return JSON.stringify(v);
  return String(v);
}
function el(tag, attrs, text){
  const node = document.createElementNS(SVGNS, tag);
  for(const k in (attrs||{})) node.setAttribute(k, attrs[k]);
  if(text!=null) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------------------
// TOOLTIP. One node, moved around: a tooltip per mark would be a thousand of them.
// ---------------------------------------------------------------------------
const tip = document.getElementById("tip");
document.addEventListener("mousemove", ev=>{
  const owner = ev.target.closest ? ev.target.closest("[data-tip]") : null;
  if(!owner){ tip.style.display="none"; return; }
  tip.innerHTML = tipHtml(owner.getAttribute("data-tip"));
  tip.style.display = "block";
  const box = tip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if(x + box.width > window.innerWidth - 8) x = ev.clientX - box.width - 14;
  if(y + box.height > window.innerHeight - 8) y = ev.clientY - box.height - 14;
  tip.style.left = x+"px"; tip.style.top = Math.max(4,y)+"px";
});

// ---------------------------------------------------------------------------
// GRAPH GEOMETRY. Built once from /api/topology, then only its classes and its text
// change — the wall's lesson: rebuilding the DOM every poll destroys selections and
// drops focus, and here it would also restart every animation.
// ---------------------------------------------------------------------------
// One line of boxes, left to right, with `report` hanging under the receiver that writes
// it. Eight boxes instead of twelve: the three stages the table marks as wires are drawn
// as wires, because shipping a document, retrieving precedent and asking for one more
// measurement all happen BETWEEN two named places rather than at one.
// Measured, not fixed: the picture is laid out at the width it is shown at (see
// `layout`), so a box is never scaled up into a slab on a wide screen. NH is small on
// purpose — a box holds a name and one line of state, nothing a reader has to study.
let NW=128, GW=1092, GH=212;
const NH=56, GAP=20, X0=14, ROWA=50, ROWB=ROWA+NH+38;
// The tool fan, under the station's half: FANY is the first row of chips, FDY the pitch
// between rows, FTICK the stub that joins a chip to the rail above it and FSPINE how far
// left of the chips the bus turns down. Small numbers on purpose — this is a list of names,
// not a second pipeline, and it should read as one block.
// The pitch has to clear a chip AND the tick under the next rail (FDY > FCH + FTICK), or a
// rail runs along the bottom edge of the row above it — which is exactly the kind of crossing
// this layout exists to avoid. A headless render of the page checks it.
const FANY=ROWA+NH+24, FDY=28, FCH=20, FGAP=6, FTICK=6, FSPINE=10;
const OVER=ROWA-12;                   // the loopback's channel, above the row
const SPLIT=30, FIRST_REMOTE=5;       // extra air where the picture changes box
// Seven columns across whatever the panel is wide, within limits a name still fits in.
function layout(width){
  GW = Math.max(760, Math.round(width || 1092));
  NW = Math.max(100, Math.min(210, Math.floor((GW - 2*X0 - 6*GAP - SPLIT)/7)));
}
function colX(c){ return X0 + c*(NW+GAP) + (c >= FIRST_REMOTE ? SPLIT : 0); }
const COL = {fault:0, log:1, detect:2, agent:3, tool:4, ingest:5, analyst:6, report:5};
const ROW = {report:ROWB};            // everything else sits on the one row
// Where this box ends and the other one begins. Widening that one gap is the whole
// mechanism: the only wire that crosses it is `ship`, and it is the only step in the
// picture that can be spooling because the link is down.
function bound(){ return colX(FIRST_REMOTE) - (GAP+SPLIT)/2; }
function nodeXY(code){ return {x: colX(COL[code]), y: ROW[code] || ROWA}; }

// Every wire, and the stage whose beats light it. A chain wire is lit by the stage it
// leads INTO, because "something arrived here" is what a wire has to say; the three that
// are stages themselves are lit by their own beats instead. Two rows share an id — the
// RCA agent's answer going back to the receiver and the receiver writing it down are one
// beat on two hops, and both should move. Nothing is lit by `log` (it never beats) or by
// `ingest` (what arrives there crossed the `ship` wire, which says so itself).
const WIRES = [
  {id:"fault",    from:"fault",   to:"log",     dash:1},
  {id:"detect",   from:"log",     to:"detect"},
  {id:"agent",    from:"detect",  to:"agent"},
  {id:"tool",     from:"agent",   to:"tool"},
  {id:"ship",     from:"tool",    to:"ingest",  label:"ship", mid:1},
  {id:"analyst",  from:"ingest",  to:"analyst", lane:-11},
  {id:"report",   from:"analyst", to:"ingest",  lane:13},
  {id:"report",   from:"ingest",  to:"report"},
  {id:"kb",       from:"",        to:"analyst", dash:1, label:"precedent"},
  {id:"loopback", from:"analyst", to:"tool",    dash:1, over:1, label:"loopback"},
];
const STUB = 26;                      // how far below a box something from outside starts

function wireGeom(w){
  const b = nodeXY(w.to);
  if(!w.from){                        // from outside the pipeline, arriving from below
    const x = b.x+NW/2;
    return {d:"M"+x+","+(b.y+NH+STUB)+" V"+(b.y+NH), x:x+8, y:b.y+NH+STUB-4,
            x1:x, y1:b.y+NH+STUB, dx:0, dy:-STUB};
  }
  const a = nodeXY(w.from);
  if(w.over){                         // back over the top of the row, to the left
    const x1 = a.x+NW/2, x2 = b.x+NW/2;
    return {d:"M"+x1+","+a.y+" V"+OVER+" H"+x2+" V"+b.y,
            x:x2+8, y:OVER-6, x1:x1, y1:a.y, dx:0, dy:OVER-a.y};
  }
  if(a.y !== b.y){                    // straight down into the box under it
    const x = a.x+NW/2;
    return {d:"M"+x+","+(a.y+NH)+" V"+b.y, x:x+8, y:a.y+NH+14,
            x1:x, y1:a.y+NH, dx:0, dy:b.y-(a.y+NH)};
  }
  const y = a.y+NH/2+(w.lane||0);
  const right = b.x > a.x;
  const x1 = right ? a.x+NW : a.x, x2 = right ? b.x : b.x+NW;
  // Above the wire, not below it: the only labelled horizontal wire is `ship`, and below
  // it is where the report box and the tool fan are.
  // Just above the wire, in the gap it crosses: higher up is the loopback's channel.
  return {d:"M"+x1+","+y+" H"+x2, x:(x1+x2)/2, y:y-4, mid:1,
          x1:x1, y1:y, dx:x2-x1, dy:0};
}

function buildGraph(){
  const g = document.getElementById("graph");
  layout(g.parentNode && g.parentNode.clientWidth ? g.parentNode.clientWidth - 28 : 0);
  GH = ROWB + NH + 12;
  g.setAttribute("viewBox", "0 0 "+GW+" "+GH);
  g.innerHTML = "";
  S.topo.stages.forEach(s=>{ S.byCode[s.code] = s; });
  const boxes = S.topo.stages.filter(s => !(s.wire||[]).length);
  const defs = el("defs");
  const marker = el("marker", {id:"arrow", viewBox:"0 0 8 8", refX:"7", refY:"4",
    markerWidth:"4", markerHeight:"4", orient:"auto-start-reverse"});
  marker.appendChild(el("path", {d:"M0,0 L8,4 L0,8 z", fill:"#2c2c2a"}));
  defs.appendChild(marker);
  g.appendChild(defs);

  // The two boxes, said once each and then drawn as a boundary the `ship` wire crosses.
  // They are not two rows any more, and they are still two clocks.
  g.appendChild(el("text", {class:"lane", x:X0, y:14},
    "lab · station — one box, its own clock"));
  g.appendChild(el("text", {class:"lane", x:bound()+10, y:14},
    "analyst / smo — another box, another clock"));
  g.appendChild(el("line", {class:"bound", id:"bound", x1:bound(), x2:bound(), y1:20, y2:GH-4}));

  // wires first, so a box always paints over the ones that reach it
  const edges = el("g", {id:"edges"});
  WIRES.forEach((w,i)=>{
    const at = wireGeom(w);
    const stage = S.byCode[w.id];
    const wrap = el("g", {class:"wire s-idle", id:"w-"+w.id+"-"+i});
    wrap.setAttribute("data-lit", w.id);
    wrap.appendChild(el("path", {class:"edge"+(w.dash?" back":""), d:at.d,
                                 "marker-end":"url(#arrow)"}));
    const pip = el("circle", {class:"pip", cx:at.x1, cy:at.y1, r:4});
    pip.style.setProperty("--dx", at.dx+"px");
    pip.style.setProperty("--dy", at.dy+"px");
    wrap.appendChild(pip);
    if(w.label)
      wrap.appendChild(el("text", {class:"elab", x:at.x, y:at.y,
                                   "text-anchor":at.mid?"middle":"start"}, w.label));
    // A wire that is a stage of its own is worth clicking: `ship` spooling and the
    // loopback going unanswered are both things a reader arrives here to read.
    if(stage){
      wrap.setAttribute("class", "wire pick s-idle");
      wrap.appendChild(el("path", {class:"hitline", d:at.d}));
      wrap.addEventListener("click", ()=>select(w.id));
    }
    edges.appendChild(wrap);
  });
  g.appendChild(edges);

  // the tool fan: the names of the tools that have run, under the box that ran them
  const fan = el("g", {id:"fan"});
  g.appendChild(fan);

  boxes.forEach((st,index)=>{
    const at = nodeXY(st.code);
    const node = el("g", {class:"node s-idle "+st.side, id:"n-"+st.code,
                          tabindex:"0", role:"button"});
    node.setAttribute("data-code", st.code);
    node.appendChild(el("rect", {class:"ring", x:at.x-2.5, y:at.y-2.5, width:NW+5,
                                 height:NH+5, rx:9}));
    node.appendChild(el("rect", {class:"nbox", x:at.x, y:at.y, width:NW, height:NH, rx:7}));
    // The state is a dot beside the name and a word under it — a hue alone says nothing.
    node.appendChild(el("circle", {class:"bar", cx:at.x+14, cy:at.y+19.5, r:4.5}));
    node.appendChild(el("text", {class:"n-title", x:at.x+25, y:at.y+24},
                       shorten(st.title, Math.floor((NW-30)/7.4))));
    node.appendChild(el("text", {class:"n-state", x:at.x+10, y:at.y+44, id:"s-"+st.code},
                       "· idle"));
    node.appendChild(el("text", {class:"n-meta", x:at.x+NW-10, y:at.y+44,
                                 "text-anchor":"end", id:"m-"+st.code},
                       st.beats ? "" : "never beats"));
    node.appendChild(el("rect", {class:"hit", x:at.x, y:at.y, width:NW, height:NH}));
    node.setAttribute("data-tip", "<b>"+esc(st.title)+"</b>\n"+esc(st.what));
    node.addEventListener("click", ()=>select(st.code));
    node.addEventListener("keydown", ev=>{ if(ev.key==="Enter"||ev.key===" ") select(st.code); });
    g.appendChild(node);
  });
}

// Which tools have run, named, under the box that ran them.
//
// Drawn as a bus, not a spray: one dotted trunk leaves the `tools` box, turns along a rail
// above the first row, drops once down a spine to the left of every chip, and each chip is
// joined by an 8 px tick. The first version curved a bezier from the box to every chip
// individually, so seven tools crossed each other six times over — a cat's cradle that said
// nothing the straight tick does not. Dotted and hairline throughout, because this is a list
// of names and must not compete with the pipeline above it.
//
// It lists THIS run's tools and nothing else. Everything the station has ever run is on the
// wrong question: a reader here is asking what was measured about the fault in front of them,
// and a fan carrying the last hour's names answers a question nobody asked while burying the
// three that matter. `newRun` empties it; see the run cursor in `fold`.
//
// The rows are rebuilt only when the SET of names changes, keyed on the names themselves:
// counting the children was wrong the moment the bus became a child too, and it could never
// see one tool replaced by another.
function fanChips(){
  const fan = document.getElementById("fan");
  const names = Object.keys(S.tools).sort();
  const key = names.join("|") + "/" + Object.keys(S.asked).sort().join("|");
  if(fan.getAttribute("data-key") === key) return;
  fan.innerHTML = "";
  fan.setAttribute("data-key", key);
  // An empty fan is a real answer — a run that has called nothing yet, or one just reverted —
  // and it has to say so, or the space where the chips were reads as a broken paint.
  // Right-aligned against the bus, in the empty column under `fault`: written along the
  // top of the chips it ran into the fault box above them.
  const lx = colX(1) - FSPINE - 8;
  fan.appendChild(el("text", {class:"lane", x:lx, y:FANY+9, "text-anchor":"end"},
                     names.length ? "tools called" : "no tools called"));
  fan.appendChild(el("text", {class:"lane", x:lx, y:FANY+23, "text-anchor":"end"},
                     names.length ? "on this run" : "on this run yet"));
  if(!names.length){ fitHeight(FANY+12); return; }
  const left = colX(1), right = colX(4)+NW;
  // Wide chips read; truncated ones do not. Take a second and third row rather than shave
  // `clock_source_state` down to `clock_s…`.
  const rows = names.length <= 4 ? 1 : (names.length <= 8 ? 2 : 3);
  const per = Math.ceil(names.length/rows);
  const w = Math.min(200, Math.max(60, (right-left)/per - FGAP));
  const tl = nodeXY("tool"), trunk = tl.x+NW/2, spine = left-FSPINE;
  const railY = r => FANY + r*FDY - FTICK;
  const centre = i => left + (i%per)*(w+FGAP) + w/2;
  const bus = ["M"+trunk+","+(tl.y+NH)+" V"+railY(0)];
  for(let r=0; r<rows; r++){
    const last = Math.min(names.length, (r+1)*per) - 1;
    bus.push("M"+spine+","+railY(r)+" H"+(r ? centre(last) : Math.max(centre(last), trunk)));
  }
  if(rows > 1) bus.push("M"+spine+","+railY(0)+" V"+railY(rows-1));
  fan.appendChild(el("path", {class:"fanbus", d:bus.join(" ")}));
  names.forEach((name,i)=>{
    const row = FANY + Math.floor(i/per)*FDY, x = centre(i)-w/2;
    // A tool the RCA agent asked for over the loopback is marked as its own: the tick is
    // dashed like the loopback wire, and `↩` goes in front of the name. That is the one place
    // where the round trip leaves something a reader can still see a minute later.
    const asked = !!S.asked[name];
    const chip = el("g", {class:"fanchip s-idle"+(asked?" asked":""), id:"t-"+cssid(name)});
    chip.appendChild(el("path", {class:"fanstub", d:"M"+(x+w/2)+","+(row-FTICK)+" V"+row}));
    chip.appendChild(el("rect", {x:x, y:row, width:w, height:FCH, rx:4}));
    chip.appendChild(el("text", {class:"fs", x:x+7, y:row+14, id:"ts-"+cssid(name)}, "·"));
    chip.appendChild(el("text", {x:x+19, y:row+14},
                        (asked ? "↩ " : "") + shorten(name,
                          Math.floor((w-24)/6.2) - (asked ? 2 : 0))));
    chip.setAttribute("data-tip", "<b>"+esc(name)+"</b>\nidle");
    fan.appendChild(chip);
  });
  fitHeight(FANY + (rows-1)*FDY + FCH + 10);
}
// The picture is as tall as what is in it: the boxes, or the fan under them when it is longer.
function fitHeight(bottom){
  const h = Math.max(ROWB + NH + 12, Math.ceil(bottom));
  if(h === GH) return;
  GH = h;
  const g = document.getElementById("graph");
  g.setAttribute("viewBox", "0 0 "+GW+" "+GH);
  const b = document.getElementById("bound");
  if(b) b.setAttribute("y2", GH-4);
}
function cssid(s){ return s.replace(/[^A-Za-z0-9_-]/g,"_"); }
function shorten(s,n){ return s.length<=n ? s : s.slice(0,Math.max(3,n-1))+"…"; }

// ---------------------------------------------------------------------------
// FOLDING THE BEATS. Every stage's current state is derived here and nowhere else:
// a BEGIN with no END is busy, an END or a MARK is its status, and nothing is ever
// re-decided from a pulse. The ring is lossy, so an unmatched BEGIN is left busy and
// its age is shown — "still working, or we lost the end of it" is the honest reading.
// ---------------------------------------------------------------------------
// What the tool fan is scoped to. A tool beat carries no incident of its own — the station
// runs a tool, the incident is the agent's business — so "which tools did THIS run call" has
// to be a cursor that the beats which DO carry an incident move:
//
//   the detector opening a different incident starts a run, and clears the fan;
//   a revert ends one, and clears the fan.
//
// Only the detector's beats may open a run: they are the station's own order. The analyst's
// report for the previous incident can land after the next one has opened, and taking the
// incident off any beat that has one would let that late report reopen a finished run.
//
// A revert is also where the operator's expectation resets: the fault is gone, so a fan
// still listing what was measured under it would be answering last question. The station's
// own dead-man revert emits no beat here, so that one shows up as the next run instead.
function newRun(key){
  S.run = key;
  S.tools = {};
  S.asked = {};
}
function runCursor(e){
  if(e.stage === "detect" && e.incident_id && e.incident_id !== S.run) newRun(e.incident_id);
  // The revert empties the fan and keeps the run's key: the incident is still open while
  // the station recovers, and the next decision about it is not a new run — keyed on "",
  // that decision emptied the fan a second time, taking the recovery's own measurements.
  if(e.stage === "fault" && e.label === "revert" && e.phase === "end") newRun(S.run);
}

function fold(events){
  events.forEach(e=>{
    S.events.push(e);
    runCursor(e);
    const st = S.stages[e.stage] || (S.stages[e.stage] =
      {open:{}, runs:0, status:"", grade:"", last:null, beats:[], since:null});
    st.last = e;
    st.beats.push(e);
    if(st.beats.length > 12) st.beats.shift();
    if(e.phase === "begin"){ st.open[e.span||("x"+e.seq)] = e; st.since = e.wall_s; }
    else if(e.phase === "end"){
      delete st.open[e.span||""];
      st.runs++; st.status = e.status || "ok";
    } else { st.runs++; if(e.status) st.status = e.status; }
    if(e.grade) st.grade = e.grade;
    if(e.stage === "tool" && e.label){
      const t = S.tools[e.label] || (S.tools[e.label] = {open:0, runs:0, status:"", last:null});
      t.last = e;
      if(e.phase === "begin") t.open++;
      else { if(e.phase === "end") t.open = Math.max(0, t.open-1); t.runs++; t.status = e.status || "ok"; }
    }
    // Which of those tools the RCA agent asked for itself. The loopback beat names them in
    // `asked` on both of its phases, and they are the whole reason the loopback exists, so
    // the chips for them are marked as the agent's and not the station's own idea.
    if(e.stage === "loopback"){
      const asked = (e.detail||{}).asked;      // a list; a lone string is taken as one name
      (Array.isArray(asked) ? asked : (asked ? [String(asked)] : [])).forEach(name=>{
        const a = S.asked[name] || (S.asked[name] = {runs:0, at:null});
        if(e.phase !== "begin"){ a.runs++; a.at = e.wall_s; }
      });
    }
  });
  if(S.events.length > 1200) S.events.splice(0, S.events.length-1200);
}
function stageState(code){
  const st = S.stages[code];
  if(!st || (!st.runs && !Object.keys(st.open).length)) return "idle";
  return Object.keys(st.open).length ? "busy" : (st.status || "ok");
}

// Two boxes have a state no beat carries. `log` counts lines instead of beating, and the
// analyzer beats only when its decision CHANGES — so folding alone leaves both on "ok"
// for the rest of the session, and a dead `tail -F` looks exactly like a live one. Both
// are derived from the pulse, here and nowhere else.
const FEED_STALE_MS = 15000;     // three detector ticks (one every ~5 s)
function feedState(){
  const lines = (S.pulses.station||{}).lines;
  if(lines == null) return "idle";
  // The first poll only LEARNS the count — a station that has read a million lines and
  // stopped reports the same number as one still reading — so it is not a change, and the
  // second poll is the first one that can say anything. Until then "nothing new".
  const first = S.feed.lines == null;
  if(lines !== S.feed.lines){ S.feed.lines = lines; if(!first) S.feed.at = Date.now(); }
  if(!S.feed.at) return "quiet";
  // The count is the detector's, published per tick, and the station does not tick while
  // it is measuring an incident — ten to twenty seconds per record. The lines did not stop;
  // the reader did. So a feed that was live when the measuring began stays live through it.
  const measuring = ["agent", "tool"].some(code => stageState(code) === "busy");
  if(measuring && (Date.now() - S.feed.at) < FEED_STALE_MS) S.feed.at = Date.now();
  return (Date.now() - S.feed.at) < FEED_STALE_MS ? "feeding" : "quiet";
}
function stateOf(st){
  if(st.code === "log") return feedState();
  // The press is over when the lab lets go of the menu, not when its first span closes.
  if(st.code === "fault" && (S.fault||{}).busy) return "busy";
  const beat = stageState(st.code);
  if(st.code !== "detect" || beat === "busy") return beat;
  // `held` and every emitted decision mean it is working on something an operator
  // pressed a fault to watch; `quiet` and `residue` mean it is reading and finding
  // nothing worth a document, which is a state and not an absence of one.
  const decision = (S.pulses.station||{}).decision;
  if(!decision) return beat;
  if(decision === "quiet" || decision === "residue") return "watching";
  // Holding an incident is not work in progress: it lasts as long as the fault does, and
  // "busy" for six minutes read as a stuck analyzer. It is its own state, said in words.
  return (S.pulses.station||{}).incident_id ? "holding" : "busy";
}

// What the loopback wire calls itself. Its own beats name the tools in `asked`, so the label
// can be the question the RCA agent asked rather than the word "loopback" nine times out of
// ten — and once it is over it keeps saying so, with an age, because three seconds of blue on
// a dashed line above the row is not something a reader can be asked to be looking at.
// Once it is over it reads off THIS RUN's asks, not the stage's last beat, so the wire and the
// chips under the tools box never tell different stories: a reverted run empties both.
function loopbackWord(open){
  if(open){
    const asked = (((S.stages.loopback||{}).last||{}).detail||{}).asked;
    return "loopback · asking for "
           + (askList(Array.isArray(asked) ? asked : (asked ? [String(asked)] : [])) || "more");
  }
  const names = Object.keys(S.asked).sort();
  if(!names.length) return "loopback";
  const at = names.reduce((t,n)=>Math.max(t, S.asked[n].at||0), 0);
  return "loopback · "+askList(names)+(at?" "+ago(at):"");
}
function askList(names){
  return (names.length > 2 ? names.slice(0,2).concat(["+"+(names.length-2)]) : names).join(", ");
}

// ---------------------------------------------------------------------------
// PAINTING THE GRAPH
// ---------------------------------------------------------------------------
function paintGraph(fresh){
  const feeding = feedState() === "feeding";
  S.topo.stages.forEach(st=>{
    const node = document.getElementById("n-"+st.code);
    if(!node) return;                        // a wire, painted below
    const state = stateOf(st);
    node.setAttribute("class", "node "+st.side+" s-"+state+(S.sel===st.code?" sel":""));
    const info = S.stages[st.code];
    document.getElementById("s-"+st.code).textContent =
      ICON[state]+" "+(WORD[state]||state);
    let meta = st.beats ? "" : "counted, never beats";
    if(info){
      meta = info.runs+"×";
      if(state === "busy" && info.since) meta += " · "+ago(info.since);
      else if(info.last && info.last.duration_s!=null) meta += " · "+num(info.last.duration_s,1)+" s";
      if(info.grade) meta += " · "+info.grade;
    }
    if(st.code === "log" && (S.pulses.station||{}).lines!=null)
      meta = compact(S.pulses.station.lines);
    // Which tools were called is the question this box is on the page to answer, so the
    // count is on the box and the names are in the fan under it. Both are this run's — the
    // stage's own `runs` beside it is every span since the page loaded, and saying "this run"
    // is what keeps the two from reading as the same number disagreeing with itself.
    if(st.code === "tool"){
      const called = Object.keys(S.tools).length;
      if(called) meta = (meta?meta+" · ":"")+called+" this run";
    }
    fitMeta(st.code, meta);
    node.setAttribute("data-tip", tipFor(st, state, info));
  });
  // The wires. Three of them are stages of their own and wear their own last outcome;
  // the rest are the chain and stay grey until a beat flashes something across them.
  document.querySelectorAll("#edges .wire").forEach(wire=>{
    const code = wire.getAttribute("data-lit");
    const stage = S.byCode[code];
    const own = stage && (stage.wire||[]).length;
    let cls = "wire";
    if(own){
      const state = stageState(code);
      cls += " pick s-"+state+(S.sel===code?" sel":"");
      wire.setAttribute("data-tip", tipFor(stage, state, S.stages[code]));
    }
    if(code === "detect" && feeding) cls += " flow";
    // The loopback is the hardest thing on this page to catch: it is one stage, it lasts about
    // three seconds, and it happens above the row where nothing else moves. So while it is
    // open the wire marches its dashes and keeps sending the pip round instead of flashing
    // once, and either way its label says what it asked for and how long ago — a reader who
    // looked away still finds it.
    if(code === "loopback"){
      const open = stageState(code) === "busy";
      if(open) cls += " going";
      const label = wire.querySelector(".elab");
      if(label) label.textContent = loopbackWord(open);
    }
    wire.setAttribute("class", cls);
  });
  fanChips();
  Object.keys(S.tools).forEach(name=>{
    const chip = document.getElementById("t-"+cssid(name));
    if(!chip) return;
    const t = S.tools[name];
    const state = t.open ? "busy" : (t.status || "idle");
    const asked = S.asked[name];
    chip.setAttribute("class", "fanchip s-"+state+(asked?" asked":""));
    document.getElementById("ts-"+cssid(name)).textContent = ICON[state];
    const last = t.last || {};
    chip.setAttribute("data-tip", "<b>"+esc(name)+"</b>\n"+esc(WORD[state]||state)
      + (t.runs?" · "+t.runs+"× this run":"")
      + (last.duration_s!=null?" · took "+num(last.duration_s,1)+" s":"")
      + (asked ? "\n↩ the RCA agent asked for this over the loopback"
                 + (asked.runs>1?" ("+asked.runs+"×)":"")
                 + (asked.at?", "+ago(asked.at):"") : "")
      + (last.detail && last.detail.reason ? "\n"+esc(last.detail.reason) : "")
      + (last.detail && last.detail.summary ? "\n"+esc(last.detail.summary) : ""));
  });
  // one pip per stage that just moved, on the wire that leads INTO it
  const seen = {};
  fresh.forEach(e=>{ if(!seen[e.stage]){ seen[e.stage]=1; flash(e.stage); } });
}
// 31992 → "32.0k": the count is there to show the feed moving, not to be read digit by digit.
function compact(n){
  return n >= 1e6 ? (n/1e6).toFixed(1)+"M" : n >= 1e4 ? (n/1e3).toFixed(1)+"k" : String(n);
}
// The state word and the meta share one line of a box. When they would touch, the meta loses
// its tail clauses one by one, and goes altogether before it may run into the word.
function fitMeta(code, meta){
  const m = document.getElementById("m-"+code), sw = document.getElementById("s-"+code);
  m.textContent = meta;
  if(!m.getComputedTextLength || !sw.getComputedTextLength) return;   // no layout (jsdom)
  const room = () => NW - 22 - sw.getComputedTextLength();
  let parts = meta.split(" · ");
  while(parts.length && m.getComputedTextLength() > room()){
    parts.pop(); m.textContent = parts.join(" · ");
  }
}
function tipFor(st, state, info){
  const last = (info||{}).last;
  let out = "<b>"+esc(st.title)+"</b> · "+esc(WORD[state]||state)+"\n"+esc(st.what);
  if(st.code === "tool"){
    const names = Object.keys(S.tools).sort();
    out += names.length ? "\n\nthis run: "+esc(names.join(", "))
                        : "\n\nnothing called on this run yet";
  }
  if(last){
    out += "\n\n" + esc((last.label||"")+" " + (last.phase==="end"?"finished":last.phase));
    if(last.mono_s!=null) out += " at "+num(last.mono_s)+" s on "+esc(last.side);
    if(last.incident_id) out += "\nincident "+esc(last.incident_id);
    Object.keys(last.detail||{}).slice(0,6).forEach(k=>{
      out += "\n"+esc(k)+": "+esc(fmtVal(last.detail[k]).slice(0,110));
    });
  }
  return out;
}
// A beat lights every wire that carries its stage: the RCA agent's answer is one beat on
// two hops (back to the receiver, then down into the report), and both should move.
function flash(stage){
  document.querySelectorAll('#edges [data-lit="'+stage+'"]').forEach(wire=>{
    const edge = wire.querySelector(".edge"), pip = wire.querySelector(".pip");
    if(edge){ edge.classList.add("lit"); setTimeout(()=>edge.classList.remove("lit"), 900); }
    if(pip){ pip.classList.remove("go"); void pip.getBBox(); pip.classList.add("go"); }
  });
}

// ---------------------------------------------------------------------------
// THE ONE CHART. Offset against the budget the detector grades it on, per daemon.
// Log y, because a healthy station sits at a few nanoseconds and a clock jump is ten
// billion: on a linear axis the healthy part of every trace is the x axis itself.
// ---------------------------------------------------------------------------
let CW=560;           // re-measured from the figure on every paint, see drawChart
const CH=168, CL=54, CR=64, CT=12, CB=24;
function paintCharts(){
  const pulse = S.pulses.station || {};
  const series = pulse.series || {};
  const procs = Object.keys(series).sort();
  document.getElementById("charts-empty").style.display = procs.length ? "none" : "";
  const budget = {};
  (pulse.processes||[]).forEach(p=>{ budget[p.name] = p.budget_ns; });
  procs.forEach(name=>{
    const pts = series[name] || [];
    let fig = document.getElementById("ch-"+cssid(name));
    if(!fig){
      fig = document.createElement("figure");
      fig.className = "ch"; fig.id = "ch-"+cssid(name);
      fig.innerHTML = '<figcaption><span class="ch-t">'+esc(name)+'</span>'
        + '<span class="ch-v"></span><span class="chip" data-tip="the detector grades the '
        + 'median of this daemon&#39;s window against this number">budget</span></figcaption>'
        + '<svg viewBox="0 0 '+CW+' '+CH+'" role="img"></svg>';
      document.getElementById("charts").appendChild(fig);
    }
    drawChart(fig, name, pts, budget[name]);
  });
  paintTable(series, budget);
}
function drawChart(fig, name, pts, budgetNs){
  const svg = fig.querySelector("svg");
  // Drawn at the width it is shown at. A fixed viewBox scaled to its column made the 9 px
  // axis text 20 px across a full-width panel and 6 px in half of one.
  CW = Math.max(300, Math.round((fig.clientWidth || 582) - 22));
  svg.setAttribute("viewBox", "0 0 "+CW+" "+CH);
  const b = budgetNs || 1000;
  let maxV = b*4, minT = null, maxT = null;
  pts.forEach(p=>{ maxV = Math.max(maxV, p[1]);
    minT = minT==null?p[0]:Math.min(minT,p[0]); maxT = maxT==null?p[0]:Math.max(maxT,p[0]); });
  const decTop = Math.ceil(Math.log10(Math.max(10, maxV*1.6)));
  const y = v => CT + (CH-CT-CB) * (1 - Math.log10(Math.max(1,v))/decTop);
  const span = (maxT-minT) || 1;
  const x = t => CL + (CW-CL-CR) * ((t-minT)/span);
  svg.innerHTML = "";
  // Decade gridlines. Labelled every other decade once the axis is tall, because a
  // 37-second step next to a 40-nanosecond offset is eleven decades and eleven labels
  // in 140 px is a grey stripe.
  const every = decTop > 6 ? 2 : 1;
  for(let d=0; d<=decTop; d++){
    const v = Math.pow(10,d);
    svg.appendChild(el("line", {class:"grid", x1:CL, x2:CW-CR, y1:y(v), y2:y(v)}));
    if(d % every === 0 || d === decTop)
      svg.appendChild(el("text", {class:"axis", x:CL-6, y:y(v)+3,
                                  "text-anchor":"end"}, fmtTick(v)));
  }
  svg.appendChild(el("line", {class:"bline", x1:CL, x2:CW-CR, y1:y(b), y2:y(b)}));
  svg.appendChild(el("text", {class:"blab", x:CL+5, y:y(b)-5}, "budget "+fmtNs(b)));
  // WHEN it was over, as a rule along the top — not a wash over everything above the
  // line. Over a budget of 1 µs a 37-second step puts the breach band across eight of
  // eleven decades, and a chart that is mostly red says only that the axis is tall.
  let runs = 0, from = null;
  pts.forEach((p,i)=>{
    const over = p[1] > b;
    if(over && from === null) from = p[0];
    if((!over || i === pts.length-1) && from !== null){
      const x1 = x(from), x2 = Math.max(x(p[0]), x1+2);
      const bar = el("rect", {class:"breach", x:x1, y:CT, width:x2-x1, height:4});
      bar.setAttribute("data-tip", "<b>over budget</b>\nfrom "+num(from,0)+" s to "
        + num(p[0],0)+" s since boot");
      svg.appendChild(bar);
      runs++; from = null;
    }
  });
  if(pts.length > 1){
    let d = "";
    pts.forEach((p,i)=>{ d += (i?"L":"M")+x(p[0]).toFixed(1)+","+y(p[1]).toFixed(1); });
    svg.appendChild(el("path", {class:"line", d:d}));
  }
  const last = pts[pts.length-1];
  if(last){
    svg.appendChild(el("circle", {class:"last", cx:x(last[0]), cy:y(last[1]), r:4}));
    svg.appendChild(el("text", {class:"dlab", x:Math.min(CW-CR+4, x(last[0])+8),
                                y:Math.max(CT+9, y(last[1])-7)}, fmtNs(last[1])));
    const overs = pts.filter(p => p[1] > b).length;
    fig.querySelector(".ch-v").textContent = fmtNs(last[1])
      + (last[1] > b ? "  ✕ over budget" : "  ✓ inside budget")
      + (overs ? "  ·  " + overs + " of " + pts.length + " samples were over" : "");
    fig.querySelector(".chip").className = "chip " + (last[1] > b ? "bad" : "okish");
    fig.querySelector(".chip").textContent = last[1] > b ? "over budget" : "inside budget";
  }
  svg.appendChild(el("text", {class:"axis", x:CL, y:CH-6}, "t "+num(minT,0)+" s"));
  svg.appendChild(el("text", {class:"axis", x:CW-CR, y:CH-6, "text-anchor":"end"},
                    num(maxT,0)+" s since boot"));
  const cross = el("line", {class:"cross", y1:CT, y2:CH-CB, x1:0, x2:0});
  svg.appendChild(cross);
  const hit = el("rect", {x:CL, y:CT, width:CW-CL-CR, height:CH-CT-CB, fill:"transparent"});
  svg.appendChild(hit);
  hit.addEventListener("mousemove", ev=>{
    const box = svg.getBoundingClientRect();
    const t = minT + span * ((ev.clientX-box.left)/box.width*CW - CL)/(CW-CL-CR);
    let near = null;
    pts.forEach(p=>{ if(near==null || Math.abs(p[0]-t) < Math.abs(near[0]-t)) near = p; });
    if(!near) return;
    cross.setAttribute("x1", x(near[0])); cross.setAttribute("x2", x(near[0]));
    cross.style.opacity = .5;
    hit.setAttribute("data-tip", "<b>"+esc(name)+"</b>\n"+fmtNs(near[1])
      + " median |offset| over the window\nat " + num(near[0]) + " s since boot\nbudget "
      + fmtNs(b) + " — " + (near[1]>b ? "over" : "inside"));
  });
  hit.addEventListener("mouseleave", ()=>{ cross.style.opacity = 0; });
}
function paintTable(series, budget){
  const rows = [];
  Object.keys(series).sort().forEach(name=>{
    (series[name]||[]).slice(-10).reverse().forEach(p=>{
      rows.push("<tr><td>"+esc(name)+"</td><td>"+num(p[0])+"</td><td>"+esc(fmtNs(p[1]))
        +"</td><td>"+esc(fmtNs(budget[name]||0))+"</td><td>"
        +(p[1]>(budget[name]||Infinity)?"over":"inside")+"</td></tr>");
    });
  });
  document.getElementById("ctab").innerHTML = rows.length
    ? "<table><thead><tr><th>daemon</th><th>t (s since boot)</th><th>median |offset|</th>"
      + "<th>budget</th><th>grade</th></tr></thead><tbody>"+rows.join("")+"</tbody></table>"
    : '<p class="dim">no samples yet.</p>';
}

// ---------------------------------------------------------------------------
// THE STRIPS. One per side that has beats, each on that side's own clock. A span with a
// duration is a bar; a moment is a tick. Never one axis for two boxes.
// ---------------------------------------------------------------------------
const WINDOW_S = 180, LABW = 118, ROWH = 16;
let SW = 1040;        // the strips' width, measured like the chart's
function paintStrips(){
  const sides = S.topo.sides.filter(s => S.events.some(e => e.side === s.code));
  const host = document.getElementById("strips");
  if(!sides.length){ host.innerHTML = '<p class="dim">nothing yet.</p>'; return; }
  SW = Math.max(420, Math.round(host.clientWidth || 1040));
  host.innerHTML = "";
  sides.forEach(side=>{
    const stages = S.topo.stages.filter(s => s.side === side.code);
    const mine = S.events.filter(e => e.side === side.code && e.mono_s != null);
    let now = 0, boot = "";
    mine.forEach(e=>{ now = Math.max(now, e.mono_s); boot = boot || e.boot_id; });
    const pulse = S.pulses[side.code] || {};
    if(pulse.now_mono_s) now = Math.max(now, pulse.now_mono_s);
    const t0 = now - WINDOW_S;
    const x = t => LABW + (SW-LABW-8) * Math.min(1, Math.max(0, (t-t0)/WINDOW_S));
    const h = stages.length*ROWH + 22;
    const wrap = document.createElement("div");
    wrap.className = "strip";
    wrap.innerHTML = "<h3>"+esc(side.title)+' <span class="clock">'
      + esc(num(t0,0))+" → "+esc(num(now,0))+" s since boot"
      + (boot?" · boot "+esc(boot.slice(0,8)):"")+"</span></h3>";
    const svg = el("svg", {viewBox:"0 0 "+SW+" "+h, role:"img",
      "aria-label":"what happened on the "+side.code+", last "+WINDOW_S+" seconds"});
    // the time axis first, so every mark sits on top of it
    [0.25, 0.5, 0.75].forEach(f=>{
      const gx = LABW + (SW-LABW-8)*f;
      svg.appendChild(el("line", {class:"grid", x1:gx, x2:gx, y1:4, y2:h-14}));
      svg.appendChild(el("text", {class:"axis", x:gx+3, y:h-4},
                        "−"+Math.round(WINDOW_S*(1-f))+" s"));
    });
    svg.appendChild(el("line", {class:"nowline", x1:SW-8, x2:SW-8, y1:4, y2:h-14}));
    svg.appendChild(el("text", {class:"axis", x:SW-10, y:h-4, "text-anchor":"end"},
                      "now, on this box"));
    // A BEGIN whose END arrived is that END's bar, not a second open one. Both are in
    // the ring, and drawing both is how every finished span became a bar running to the
    // right edge — which is exactly what "still going" is supposed to look like.
    const closed = new Set(mine.filter(e => e.phase === "end" && e.span).map(e => e.span));
    stages.forEach((st,i)=>{
      const y = i*ROWH + 10;
      svg.appendChild(el("text", {class:"rowlab", x:0, y:y+8}, st.title));
      svg.appendChild(el("line", {class:"rowline", x1:LABW, x2:SW-8, y1:y+ROWH-3,
                                  y2:y+ROWH-3}));
      mine.filter(e => e.stage === st.code
                       && !(e.phase === "begin" && closed.has(e.span))).forEach(e=>{
        const end = e.mono_s, dur = e.duration_s || 0;
        const state = e.phase === "begin" ? "busy" : (e.status || "");
        // A detector beat has no status — it is not a step that came out some way, it is
        // a verdict — so on this strip it wears its grade. That is the wall's rule: tile
        // colour from the detector, and the colour of a moment here means the same thing.
        const cls = state ? "s-"+state : (e.grade ? "g-"+e.grade : "s-");
        const left = x(dur ? end-dur : end), right = x(e.phase==="begin" ? now : end);
        const mark = el("rect", {class:"mk "+cls, x:left, y:y+1,
          width:Math.max(3, right-left), height:ROWH-6, rx:2});
        mark.setAttribute("data-tip", "<b>"+esc(st.title)+" · "+esc(e.label||"")+"</b>\n"
          + esc(state ? (WORD[state]||state) : (e.grade || "a decision"))
          + (dur?" · took "+num(dur,1)+" s":"")
          + "\nat "+num(end)+" s since boot"
          + (e.detail && e.detail.why ? "\n"+esc(e.detail.why) : "")
          + (e.incident_id?"\nincident "+esc(e.incident_id):""));
        svg.appendChild(mark);
      });
    });
    wrap.appendChild(svg);
    host.appendChild(wrap);
  });
}

// ---------------------------------------------------------------------------
// INSPECT. The words behind the picture, for the one node a reader picked.
// ---------------------------------------------------------------------------
function select(code){
  S.sel = code; paintInspect(); paintGraph([]);
  document.getElementById("inspect").open = true;     // a click is a question: answer it
}
function paintInspect(){
  const code = S.sel || (S.events.length ? S.events[S.events.length-1].stage : "");
  const st = S.topo ? S.topo.stages.find(s=>s.code===code) : null;
  document.getElementById("ins-sub").textContent = st
    ? st.title + " — " + st.what : "click a box or a wire";
  const info = S.stages[code];
  const facts = [];
  const add = (k,v)=>{ if(v!=null && v!=="") facts.push(
    '<span class="k">'+esc(k)+'</span><span class="v">'+esc(v)+"</span>"); };
  if(info && info.last){
    const e = info.last;
    add("state", (WORD[stageState(code)]||"") );
    add("beats seen", info.runs + (Object.keys(info.open).length?" · one still open":""));
    add("last label", e.label);
    add("phase", e.phase);
    if(e.status) add("status", WORD[e.status]||e.status);
    if(e.grade) add("detector grade", e.grade);
    if(e.duration_s!=null) add("took", num(e.duration_s,2)+" s");
    add("on", e.side + " at " + num(e.mono_s) + " s since boot"
        + (e.boot_id?" (boot "+e.boot_id.slice(0,8)+")":""));
    add("incident", e.incident_id);
    add("lab learned of it", "#"+e.seq + (e.origin_seq?" (its own #"+e.origin_seq+")":""));
    Object.keys(e.detail||{}).forEach(k=>add(k, fmtVal(e.detail[k])));
  } else {
    add("state", "nothing has happened here yet");
  }
  document.getElementById("ins-facts").innerHTML = facts.join("");
  const beats = (info ? info.beats : []).slice().reverse();
  document.getElementById("ins-beats").innerHTML = beats.map(e=>{
    const state = e.phase === "begin" ? "busy" : (e.status||"");
    return '<li><span class="t">'+esc(num(e.mono_s,1))+' s</span><span class="w">'
      + esc(ICON[state]||"•")+" "+esc(WORD[state]||state)+'</span><span>'
      + esc(e.label||e.phase)+"</span></li>";
  }).join("");
}

// ---------------------------------------------------------------------------
// THE TRIGGER. Two presses, always: everything in this list breaks a real base
// station, and the second press is the confirmation.
// ---------------------------------------------------------------------------
function buildFaults(f){
  document.getElementById("trig-sub").textContent = f.simulated
    ? f.station + " · one fault at a time · nothing here reaches a real station"
    : f.enabled
    ? f.station + " · " + f.script + " · one fault at a time, the script's own marker"
    : f.why_disabled;
  const host = document.getElementById("fams");
  host.innerHTML = "";
  f.families.forEach(fam=>{
    const div = document.createElement("div");
    div.className = "fam";
    const cases = f.cases.filter(c => c.family === fam.code);
    div.innerHTML = "<h3>"+esc(fam.title)+'</h3><p class="note">'+esc(fam.what)
      + (fam.code==="wire" ? " — " + esc(f.wire_note) : "") + "</p>";
    const row = document.createElement("div");
    row.className = "cases";
    cases.forEach(c=>{
      const b = document.createElement("button");
      b.className = "case"; b.type = "button"; b.dataset.slug = c.slug;
      b.disabled = !f.enabled;
      b.innerHTML = "<b>"+esc(c.slug)+'</b><span class="what">'+esc(c.what)+"</span>"
        + (c.risk ? '<span class="chip bad">'+esc(f.risks[c.risk]?c.risk:c.risk)+"</span>" : "")
        + (c.needs_deadman ? '<span class="chip warnish">dead-man armed first</span>' : "");
      b.setAttribute("data-tip", "<b>menu option "+esc(c.key)+"</b>\n"+esc(c.what)
        + (c.risk ? "\n\n⚠ "+esc(f.risks[c.risk]||c.risk) : "")
        + (c.needs_deadman ? "\n\na station-side self-revert is armed for +"
            + esc(f.deadman_s) + " s before this is pressed" : "")
        + (c.reverts_by_restart ? "\n\nits revert restarts the daemons" : "")
        + (c.clears_own_marker ? "\n\nit clears its own marker: nothing to revert" : ""));
      b.addEventListener("click", ()=>press(b, c));
      row.appendChild(b);
    });
    div.appendChild(row);
    host.appendChild(div);
  });
  document.getElementById("revert").addEventListener("click", ()=>{
    post("/api/revert", {});
  });
  // A simulated station has two presses a real one does not: its daemons are the
  // simulator's, so this page may start and stop them.
  if(f.simulated){
    document.getElementById("sim-bar").hidden = false;
    document.getElementById("sim-start").addEventListener("click", ()=>post("/api/sim/start", {}));
    document.getElementById("sim-stop").addEventListener("click", ()=>{
      if(S.simStopArmed){ S.simStopArmed = false; post("/api/sim/stop", {}); return; }
      S.simStopArmed = true;
      note("press stop again: the daemons go quiet, and the detector reports a station that stopped writing");
      setTimeout(()=>{ S.simStopArmed = false; }, 6000);
    });
  }
}
function press(button, c){
  if(S.armed !== c.slug){
    disarm();
    S.armed = c.slug; S.armedAt = Date.now();
    button.classList.add("armed");
    button.querySelector(".what").textContent = "press again to inject it on "
      + (S.faults ? S.faults.station : "the station");
    setTimeout(()=>{ if(S.armed === c.slug) disarm(); }, 6000);
    return;
  }
  disarm();
  post("/api/inject", {case: c.slug});
}
function disarm(){
  S.armed = "";
  document.querySelectorAll("button.case.armed").forEach(b=>{
    b.classList.remove("armed");
    const c = (S.faults.cases||[]).find(x=>x.slug===b.dataset.slug) || {};
    b.querySelector(".what").textContent = c.what || "";
  });
}
async function post(path, body){
  try{
    const r = await fetch(path, {method:"POST", cache:"no-store",
      headers:{"Content-Type":"application/json", "X-Lab-Token":LAB_TOKEN},
      body: JSON.stringify(body)});
    const data = await r.json().catch(()=>({}));
    if(!r.ok) note(data.error || ("http "+r.status));
    else note(data.stopping ? "stopping "+data.stopping+"; the revert follows"
              : data.run ? data.run.what+" — driving the menu" : "accepted");
  }catch(e){ note(String(e)); }
  refresh();
}
function note(text){ document.getElementById("fb-run").textContent = text; }

function paintFault(){
  const f = S.fault || {};
  const badge = document.getElementById("fb-badge");
  let cls = "s-idle", icon = "·", word = "unknown";
  // While a drive is in flight the marker on the station is whatever it was a moment ago,
  // and saying "clean" then would be the one lie this bar can tell: the answer is "we are
  // pressing, and do not know yet".
  if(f.busy){ cls = "s-busy"; icon = "◌"; word = "pressing the menu"; }
  else if(!f.watching){ word = "not watched"; }
  else if(!f.known){ cls = "s-not_run"; icon = "–"; word = "cannot read it"; }
  else if(f.active){ cls = "s-error"; icon = "✕"; word = "fault active"; }
  else { cls = "s-ok"; icon = "✓"; word = "clean"; }
  badge.className = "badge "+cls;
  badge.innerHTML = '<span class="icon">'+icon+"</span>"+word;
  // Folded to that badge unless this lab can press: a catalogue of greyed-out buttons is
  // the one part of the page a watch-only reader never needs. Opened once, then left to
  // the reader — a poll must not fold a panel somebody just opened.
  if(f.enabled && !S.trigOpened){ document.getElementById("trigger").open = true; S.trigOpened = true; }
  document.getElementById("fb-mk").textContent = f.marker || f.why
    || (f.watching ? "the script's marker file is absent" : "start the lab with --inject to watch and press it");
  document.getElementById("flt-v").textContent = f.active
    ? (f.marker||"active").slice(0,46) : (f.known ? "none" : "—");
  const run = f.run;
  // During a press the revert button is how the press is stopped: a menu that stops
  // answering holds it for up to 420 s, and the fault may already be up.
  const pressing = !!(f.busy && run && run.case);
  const rv = document.getElementById("revert");
  rv.disabled = !f.enabled || (pressing ? !!run.stopping : (f.busy || !f.active));
  rv.textContent = !pressing ? "revert the active fault"
    : run.stopping ? "stopping the press…" : "stop the press and revert";
  const sim = f.simulated ? (f.sim || {}) : null;
  document.querySelectorAll("button.case").forEach(b=>{
    b.disabled = !f.enabled || f.busy || !!f.active
      || (sim !== null && sim.phase !== "synchronised");
  });
  if(sim !== null){
    document.getElementById("sim-phase").textContent = !f.known ? (f.why || "the simulator does not answer")
      : sim.running ? "daemons running " + (sim.started_s_ago != null ? num(sim.started_s_ago, 0) + " s" : "")
        + " · " + (sim.phase || "") : "daemons stopped — press start";
    document.getElementById("sim-run").textContent = (sim.history || []).slice(-1)[0] || "";
    document.getElementById("sim-start").disabled = f.busy || !f.known || !!sim.running;
    document.getElementById("sim-stop").disabled = f.busy || !f.known || !sim.running;
  }
  if(run){
    // The parentheses are the fix for a real bug: `a + b || ""` is `(a + b) || ""`, so a
    // run with no output lines printed the whole sentence ending in "undefined".
    const tail = (run.lines||[]).slice(-1)[0] || "";
    // Three answers, not two. The menu exits 0 whatever the option did, so "accepted" is
    // what the marker said afterwards — and a marker nobody could read is neither: a
    // press reported as failed while its fault is up is an invitation to press again.
    const verdict = run.accepted === true ? "accepted"
      : run.accepted === false ? "NOT accepted" : "pressed, not confirmed";
    document.getElementById("fb-run").textContent = run.busy
      ? run.what + (run.stopping ? " — stopping the press; the revert follows, "
                                 : " — driving the menu, ") + ago(run.started_wall_s)
      : run.what + " — " + (run.error ? (/^refused: /.test(run.error) ? run.error
                                                   : "failed: "+run.error)
          : verdict + (run.judged_by ? " (" + run.judged_by + ")" : "")
            + (run.accepted === true ? "" : ", rc="+run.rc))
        + (tail ? " · " + tail : "");
  }
}

// ---------------------------------------------------------------------------
// POLLING
// ---------------------------------------------------------------------------
function paintHeader(data){
  // `stateOf`, not `stageState`, so the analyzer holding an incident counts as working
  // here too. A station with nothing wrong is not idle — it is reading — and saying so is
  // the difference between "nothing is happening" and "nothing is wrong".
  const busy = S.topo.stages.filter(s => stateOf(s) === "busy");
  const feeding = feedState() === "feeding";
  const now = busy.length ? busy.map(s=>s.title).join(" + ")
                          : (feeding ? "reading logs" : "idle");
  document.getElementById("now-v").textContent = now;
  document.getElementById("now-ic").textContent = busy.length ? "◌" : (feeding ? "≡" : "·");
  const p = S.pulses.station || {};
  document.getElementById("inc-v").textContent = p.incident_id || "none open";
  document.getElementById("dec-v").textContent = p.decision
    ? p.decision + (p.grade ? " · "+p.grade : "") : "—";
  document.getElementById("stamp").textContent =
    (data.generated_at||"").replace("T"," ").replace("+00:00","")+"Z · "
    + (data.counts ? data.counts.held+" beats held" : "");
  const s = data.sources || {};
  const one = (side)=>{
    const src = s[side] || {};
    const ok = src.state === "ok";
    // Twice: once for the attribute this string is parsed into, once for the tooltip
    // that attribute is later parsed into.
    return '<span class="chip '+(ok?"okish":"warnish")+'" data-tip="'+esc(esc(src.where||""))
      + (src.detail?" — "+esc(esc(src.detail)):"")
      + (src.restarts ? esc(esc("\nits process restarted "+src.restarts+"×, last "
                                + ago(src.restarted_wall_s)+"; read again from its first beat"))
                      : "")
      +'">'+(ok?"✓":"⚠")+" "+side+(src.restarts ? " ↻" : "")
      + (src.last_ok_wall_s?" "+ago(src.last_ok_wall_s):"")+"</span>";
  };
  const drops = (data.counts||{}).dropped || 0;
  const up = data.missed_upstream || {};
  const lost = drops + (up.station||0) + (up.analyst||0);
  document.getElementById("links").innerHTML = one("station") + one("analyst")
    + (lost ? '<span class="chip warnish" data-tip="the ring is bounded and is not '
        + 'evidence: a gap means nobody was looking, not that nothing happened">'
        + "⚠ "+lost+" beats lost</span>" : "");
}

async function refresh(){
  try{
    if(!S.topo){
      S.topo = await (await fetch("/api/topology", {cache:"no-store"})).json();
      S.faults = S.topo.faults;
      buildGraph();
      buildFaults(S.faults);
    }
    const r = await fetch("/api/flow?since="+S.since, {cache:"no-store"});
    if(!r.ok) throw new Error("http "+r.status);
    const data = await r.json();
    document.getElementById("offline").classList.remove("show");
    S.since = data.last_seq;
    S.pulses = data.pulses || {};
    S.counts = data.counts || {};
    S.fault = data.fault || {};
    const fresh = data.events || [];
    fold(fresh);
    paintHeader(data);
    paintGraph(fresh);
    paintCharts();
    paintStrips();
    paintInspect();
    paintFault();
  }catch(e){
    document.getElementById("offline").classList.add("show");
  }
}
// Laid out again at the new width, so the picture stays drawn 1:1 rather than stretched.
window.addEventListener("resize", ()=>{
  clearTimeout(S.resize);
  S.resize = setTimeout(()=>{ if(S.topo){ buildGraph(); paintGraph([]); } }, 250);
});
if(WALL_URL){
  const w = document.getElementById("towall");
  w.href = WALL_URL.charAt(0)===":" ? location.protocol+"//"+location.hostname+WALL_URL+"/" : WALL_URL;
  w.hidden = false;
}
refresh();
setInterval(refresh, POLL_MS);
</script>
</body>
</html>
"""
