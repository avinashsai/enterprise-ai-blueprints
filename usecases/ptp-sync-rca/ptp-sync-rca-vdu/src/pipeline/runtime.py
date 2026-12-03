# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The two long-running processes, assembled from the stages.

Everything below this module is a stage that does one thing and knows nothing about the
others. This is where they are wired, and it is deliberately the only file that knows
the whole shape of the pipeline — so a change of topology (analyst on the station, two
receivers, no evidence agent) is a change here and nowhere else.

STATION. Tail a log, detect, enrich, spool, send. The order is load-bearing: an
observation is stored locally BEFORE its bundle is shipped, because the loopback
resolves an incident's scope from the station's own copy of the record, and it is
shipped before the bundle so the receiver never has to buffer evidence for a record it
has not seen.

ANALYST. Accept documents, and analyse when the evidence for a record arrives. A record
whose station shipped no evidence would otherwise sit there forever, so a sweep also
picks up any incident whose newest record has no report — which is the same code path
that recovers work lost to a restart, rather than a second mechanism for it. The same
sweep asks again, less and less often, for a record whose report is only the placeholder
written while the model was unreachable.

A live analyst analyses on ONE worker thread of its own (``start()``), never inside the
request that delivered the evidence: a station waiting on a CPU-served model's ninety
seconds times out, re-sends, and used to buy a second analysis of the same record. Work
is taken in arrival order and each record is queued once. Without ``start()`` — a replay,
a demo, a test — the analysis runs on the caller's thread, which is what makes those
deterministic.

Neither loop is allowed to die of one record. A failure in detection, evidence,
shipping or analysis is logged — the first one with its traceback, then thinning out —
and the loop carries on with the next.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from . import clock, flow, watch
from .contracts import (Envelope, EvidenceBundle, EvidenceItem, EvidenceStatus,
                        Observation, Report, Scope)
from .detect.detector import Detector
from .evidence.collect import PRODUCER, Collected, IncidentMemory, collect
from .evidence.host import Host
from .evidence.plan import DEFAULT_LIMIT
from .evidence.toolserver import LocalTools, ToolAccess
from .llm import Chat
from .rca import report as markdown
from .rca.analyst import UNANSWERED, Analyst
from .sim import sim_marker
from .transport.receiver import Receiver
from .transport.shipper import Shipper
from .transport.store import Store

#: How long a live station waits between reads of its log. Small enough that a report is
#: current, large enough that following a file is not a busy loop.
POLL_S = 1.0

#: How much of a log is scanned for the daemons' printed configuration. Both ends are
#: read: the head is where linuxptp printed it when it started, and the tail covers a
#: daemon restarted while the log kept growing. The middle of a multi-gigabyte capture is
#: not worth the startup seconds, and a configuration this scan misses is a tool asking
#: in the wrong domain, not a wrong answer.
CONFIG_SCAN_BYTES = 256 * 1024

#: The longest a record left without a real report waits between attempts, in sweeps.
#: It is tried at the next sweep, then after 2, 4, 8, and every 16 from there: a model
#: that is back is noticed within minutes, and one gone for the night costs a request
#: every quarter of an hour instead of one a minute.
RETRY_MAX_SWEEPS = 16


class Complaints:
    """One line per failing stage, thinning out while the same stage keeps failing.

    The first failure prints its traceback; after that a line at the 2nd, 4th, 8th...
    so a stage that fails on every tick for a day costs a screen of log, not a disk.
    """

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.counts: Dict[str, int] = {}

    def __call__(self, stage: str, exc: BaseException) -> None:
        count = self.counts.get(stage, 0) + 1
        self.counts[stage] = count
        if count == 1:
            print(f"[{self.prefix}] {stage} failed, carrying on: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        elif count & (count - 1) == 0:
            print(f"[{self.prefix}] {stage} has failed {count} times, latest: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


@dataclass
class StationRuntime:
    """Detect, enrich and ship, on the box that has the fault."""

    detector: Detector
    host: Host
    store: Store
    shipper: Optional[Shipper] = None
    chat: Optional[Chat] = None
    limit: int = DEFAULT_LIMIT
    #: Where the tools are. ``None`` means this process; an MCP client means they live in
    #: their own process on this same box. The station is otherwise identical, which is
    #: why this is one field here and not a second code path.
    tools: Optional[ToolAccess] = None
    on_record: Optional[Callable[[Observation, Collected], None]] = None
    #: A visualiser watching this station, or ``None``. Set it through ``watching()``,
    #: which is where the wrapping lives; assigning it alone changes nothing, because the
    #: stages that beat are reached through objects that have to be decorated first.
    flow: Optional["flow.FlowLog"] = None
    shipped: int = 0
    complain: Complaints = field(default_factory=lambda: Complaints("station"),
                                 repr=False)
    #: How often, while the station is clean, to capture its wire as the healthy baseline
    #: every later capture is compared with (``wire_ptp_capture``); 0 never does.
    baseline_every_s: float = 3600.0
    #: How long no incident must have been open before a capture counts as healthy.
    baseline_quiet_s: float = 300.0
    _quiet_since: Optional[float] = field(default=None, repr=False)
    _last_baseline: Optional[float] = field(default=None, repr=False)
    _baseline_thread: Optional[threading.Thread] = field(default=None, repr=False)
    #: What has been measured for each open incident, so a record does not ask the station
    #: what the previous one already asked. See ``IncidentMemory``.
    memory: IncidentMemory = field(default_factory=IncidentMemory, repr=False)
    #: A SIMULATED station only (``--sim-control``): how to build the detector a fresh run
    #: of the simulated daemons is graded by. ``None`` on a real station, where the
    #: simulator's start and stop lines are never looked for.
    sim_detector: Optional[Callable[[], Detector]] = None
    #: Between a simulator's stop and its next start: no line is graded, no tick runs, no
    #: baseline is taken, so switching the simulation off opens no incident.
    paused: bool = False

    def watching(self, log: Optional["flow.FlowLog"]) -> "StationRuntime":
        """Attach a flow log to every station-side seam, and return self.

        One place rather than five call sites: the detector is teed onto whatever the
        ``-v`` trace already attached, the evidence model and the tools are decorated, and
        the shipper's TRANSPORT is decorated rather than the shipper, so a document that is
        spooled and sent later beats when it actually leaves.
        """
        if log is None:
            return self
        self.flow = log
        watch.detector(self.detector, log)
        self.chat = watch.chat(self.chat, log, flow.AGENT)
        # Only an access that was given to us. A runtime without one lets ``collect`` make
        # its own per record, and that one is wrapped there — where the host is whatever
        # ``handle`` is pointed at now, rather than whatever it was when this was attached.
        self.tools = watch.tools(self.tools, log)
        if self.shipper is not None:
            self.shipper.transport = watch.transport(self.shipper.transport, log)
        return self

    def handle(self, observation: Observation) -> Collected:
        """One record: gather evidence for it, keep both, send both.

        Evidence that could not be gathered at all is a bundle saying so, not a lost
        record: the observation is the measurement, and it ships whether or not the
        tools behaved.
        """
        try:
            collected = collect(observation, self.host, chat=self.chat, limit=self.limit,
                                tools=self.tools, flow=self.flow, memory=self.memory)
        except Exception as exc:                 # noqa: BLE001 - see the docstring
            self.complain("evidence", exc)
            collected = _no_evidence(observation, exc)
        self.store.put_observation(observation, replace=True)
        self.store.put_bundle(collected.bundle)
        # Full tool output stays here. It is the reason a payload can be small, and
        # shipping it would defeat that; the analyst asks for a ref when it needs one.
        self.store.put_details(observation.incident_id, collected.details)
        if self.shipper is not None:
            self.shipper.ship_observation(observation)
            self.shipper.ship_bundle(collected.bundle)
            self.shipped += 1
        if self.on_record is not None:
            self.on_record(observation, collected)
        return collected

    def maybe_baseline(self, now: float) -> bool:
        """Capture the wire as this station's healthy baseline, when it is due.

        Due means: no incident open for ``baseline_quiet_s``, and none taken for
        ``baseline_every_s``. The capture runs in a thread of its own, because it listens
        for seconds and the watch must not stop for it; it is asked with
        ``incident_open=False``, which is the only kind of call the tool lets update the
        baseline — and the tool still refuses one that does not look healthy by its own
        measures. Nothing is stored or shipped: a healthy station has no incident to file
        it under. Returns whether a capture was started.
        """
        if self.baseline_every_s <= 0:
            return False
        if self.detector.incident_open:
            self._quiet_since = None
            return False
        if self._quiet_since is None:
            self._quiet_since = now
            return False
        if now - self._quiet_since < self.baseline_quiet_s:
            return False
        if self._last_baseline is not None and now - self._last_baseline < self.baseline_every_s:
            return False
        if self._baseline_thread is not None and self._baseline_thread.is_alive():
            return False
        profile = self.detector.profile
        if not profile.interfaces:
            return False
        self._last_baseline = now
        access = self.tools or LocalTools(self.host)
        scope = Scope(boot_id=self.detector.boot_id,
                      window_from_mono_s=max(0.0, now - 60.0), window_to_mono_s=now,
                      interfaces=tuple(profile.interfaces),
                      pci_addresses=tuple(profile.pci_addresses),
                      expected_rates=dict(profile.expected_rates),
                      dpll_clock_ids=tuple(getattr(profile, "dpll_clock_ids", ())),
                      dpll_inputs_from_phc=dict(getattr(profile, "dpll_inputs_from_phc", {})),
                      dpll_normal=dict(getattr(profile, "dpll_normal", {})))

        def capture() -> None:
            for iface in profile.interfaces:
                try:
                    measured = access.call(
                        scope, "wire_ptp_capture", {"iface": iface},
                        "healthy-state baseline: what this port carries while the "
                        "station is clean", "baseline", incident_open=False)
                except Exception as exc:     # noqa: BLE001 - a baseline is never worth a crash
                    self.complain("baseline", exc)
                    continue
                lines = measured.item.summary.splitlines()
                kept = next((line for line in lines if "baseline" in line and
                             ("recorded" in line or "NOT" in line)), "baseline not recorded: "
                            "the capture did not look healthy by its own measures")
                print(f"[station] wire baseline on {iface}: {measured.item.status.value} — "
                      f"{kept}", flush=True)
            # The DPLLs too: on a station whose board DPLL sits in holdover by design, the
            # lock state means something only against what it looked like when clean.
            for name in ("dpll_lock_state", "dpll_pin_config"):
                try:
                    if name not in access.specs():
                        continue
                    measured = access.call(
                        scope, name, {}, "healthy-state baseline: what this station's "
                        "DPLLs follow and how they are configured while it is clean",
                        "baseline", incident_open=False)
                except Exception as exc:     # noqa: BLE001
                    self.complain("baseline", exc)
                    continue
                print(f"[station] {name} baseline: {measured.item.status.value} — "
                      f"{measured.item.summary.splitlines()[0][:120]}", flush=True)

        self._baseline_thread = threading.Thread(target=capture, name="np-wire-baseline",
                                                 daemon=True)
        self._baseline_thread.start()
        return True

    def _simulation(self, what: str) -> None:
        """The simulator's daemons started or stopped (``pipeline.sim``).

        A stop pauses the watch: the daemons' silence after it is the simulator being
        switched off, not a station that stopped writing. A start grades the new run from
        a fresh detector, so it is not read as a restart of the previous one, and asks
        nothing of the previous run's incidents. A record already being worked on when
        the stop arrives is finished, and ships as the measurement it was.
        """
        if what == "stop":
            if not self.paused:
                print("[station] the simulated daemons stopped: nothing is graded until "
                      "they start again", flush=True)
            self.paused = True
        else:
            self.detector = self.sim_detector()
            if self.flow is not None:
                watch.detector(self.detector, self.flow)
            self.memory = IncidentMemory()
            self._quiet_since = self._last_baseline = None
            self.paused = False
            print("[station] the simulated daemons started: graded from a fresh detector",
                  flush=True)
        flow.note(self.flow, flow.DETECT, label=f"simulation {what}",
                  detail={"simulated": True})

    def seed_config(self, paths: Iterable[str]) -> int:
        """This runtime's detector, seeded from logs it will not replay."""
        return seed_from(self.detector, paths)

    def replay(self, lines: List[str]) -> List[Tuple[Observation, Collected]]:
        """A finished log, through the same path a live tail uses."""
        out = [(record, self.handle(record))
               for record in self.detector.feed_all(lines)]
        last = self.detector.finish()
        if last is not None:
            out.append((last, self.handle(last)))
        return out

    def tail(self, path: str, poll_s: float = POLL_S,
             from_start: bool = False,
             stop: Optional[Callable[[], bool]] = None) -> None:
        """Follow a log until told to stop, ticking on the station's own clock.

        A live detector ticks on the wall of monotonic time and not on log arrivals,
        because the fault worth catching here is a log that stopped arriving.

        Each stage is fenced off from the others: a line the detector chokes on, a
        record whose evidence or shipping fails, a flush that raises — each is logged
        and the watch goes on, because a station that stopped watching over one bad
        line reports nothing, which reads exactly like a healthy one.
        """
        tick_s = self.detector.profile.detector.tick_s
        next_tick = (clock.uptime_s() or 0.0) + tick_s
        with Follower(path, from_start=from_start) as follower:
            while stop is None or not stop():
                try:
                    for line in follower.lines():
                        if self.sim_detector is not None:
                            what = sim_marker(line)
                            if what is not None:
                                self._simulation(what)
                                continue
                            if self.paused:
                                continue
                        try:
                            self.detector.feed(line)
                        except Exception as exc:     # noqa: BLE001 - one line, not the watch
                            self.complain("detect", exc)
                except Exception as exc:             # noqa: BLE001
                    self.complain("read", exc)
                now = clock.uptime_s() or 0.0
                if now >= next_tick and not self.paused:
                    next_tick = now + tick_s
                    try:
                        record = self.detector.tick(now)
                    except Exception as exc:         # noqa: BLE001
                        self.complain("detect", exc)
                        record = None
                    if record is not None:
                        try:
                            self.handle(record)
                        except Exception as exc:     # noqa: BLE001
                            self.complain("record", exc)
                    try:
                        self.maybe_baseline(now)
                    except Exception as exc:         # noqa: BLE001
                        self.complain("baseline", exc)
                if self.shipper is not None and self.shipper.queued() \
                        and self.shipper.due():
                    try:
                        self.shipper.flush()
                    except Exception as exc:         # noqa: BLE001
                        self.complain("ship", exc)
                time.sleep(poll_s)


@dataclass
class AnalystRuntime:
    """Accept documents, form an opinion, keep the markdown beside the record."""

    store: Store
    analyst: Analyst
    on_report: Optional[Callable[[Report, str], None]] = None
    flow: Optional["flow.FlowLog"] = None
    analysed: List[str] = field(default_factory=list)
    #: Records the worker passed over because a newer record of the same incident was
    #: waiting behind them: ``incident#seq>newer``. See ``AnalysisQueue``.
    superseded: List[str] = field(default_factory=list)
    #: Whether a Report arriving over the wire may replace one this analyst wrote. Off:
    #: the only reports here should be this analyst's own.
    accept_reports: bool = False
    #: The worker, once ``start()`` ran. Until then analysis runs on the caller's thread.
    worker: Optional["AnalysisQueue"] = None
    complain: Complaints = field(default_factory=lambda: Complaints("analyst"),
                                 repr=False)
    _sweeps: int = field(default=0, repr=False)
    #: The store's forget counter as the last sweep saw it.
    _generation: int = field(default=0, repr=False)
    #: (incident, seq) -> (attempts, the sweep it may be tried again at).
    _retry: Dict[Tuple[str, int], Tuple[int, int]] = field(default_factory=dict,
                                                            repr=False)

    def watching(self, log: Optional["flow.FlowLog"]) -> "AnalystRuntime":
        """Attach a flow log to every analyst-side seam, and return self.

        The analyst's own dependencies are decorated in place rather than the analyst
        being wrapped, so one ``analyse()`` shows as precedent retrieved, then a model
        thinking, then a loopback going out — three waits with different causes, which one
        span around the whole call would have hidden as a single minute of silence.
        """
        if log is None:
            return self
        self.flow = log
        watch.analyst(self.analyst, log)
        self.on_report = watch.report_hook(log, self.on_report)
        return self

    def receiver(self) -> Receiver:
        on_observation, on_bundle = watch.receiver_hooks(self.flow,
                                                        None, self.on_bundle)
        return Receiver(self.store, on_observation=on_observation, on_bundle=on_bundle,
                        accept_reports=self.accept_reports)

    def start(self) -> "AnalystRuntime":
        """Analyse on a worker thread from now on, so a delivery returns at once."""
        if self.worker is None:
            self.worker = AnalysisQueue(self._work, complain=self.complain,
                                        on_skip=self._passed_over)
        self.worker.start()
        return self

    def stop(self, wait_s: float = 5.0) -> bool:
        """Let the analysis in hand finish, for up to ``wait_s``; drop what is queued.

        Nothing queued is lost by dropping it: a record without a report is exactly what
        the next process's first sweep picks up.
        """
        return True if self.worker is None else self.worker.stop(wait_s)

    def submit(self, incident_id: str, seq: Optional[int] = None,
               when_needed: bool = False) -> bool:
        """Queue an analysis for the worker, or run it here if none is running.

        ``when_needed`` re-checks at run time that the record still has no real report,
        for work found by a sweep while the same record may already be in hand.
        """
        if self.worker is not None and self.worker.running:
            return self.worker.put(incident_id, seq, when_needed)
        self._work(incident_id, seq, when_needed)
        return True

    def on_bundle(self, bundle: EvidenceBundle) -> None:
        self.submit(bundle.incident_id, bundle.observation_seq)

    def keep_bundle(self, bundle: EvidenceBundle) -> Optional[str]:
        """Store evidence the analyst gathered itself: a loopback answer, a re-measure.

        The report rests on it as much as on what the station shipped, so it is kept
        beside the rest — otherwise the report cannot be regenerated from the store and
        the wall cannot show what the analyst asked the station. Content-named, so a
        second keep of the same bundle is the same file. Never raises: a bundle that
        cannot be written costs its file, not the report.
        """
        try:
            return self.store.put_bundle(bundle)
        except (OSError, ValueError) as exc:
            self.complain("keeping evidence", exc)
            return None

    def analyse(self, incident_id: str,
                seq: Optional[int] = None) -> Optional[Tuple[Report, str]]:
        # Read before the envelope: a forget that lands while the model thinks must be
        # seen when the answer comes back, or the answer re-creates what was forgotten.
        generation = self.store.generation()
        envelope = self.store.load(incident_id)
        if not envelope.observations:
            return None
        if seq is not None and not any(o.record_seq == seq
                                       for o in envelope.observations):
            return None                 # evidence for a record that has not landed yet
        stored = {id(bundle) for bundle in envelope.bundles}
        report = self.analyst.analyse(envelope, seq)
        if self._forgotten(incident_id, generation, []):
            return None
        written: List[str] = []
        # What the analyst fetched while it worked was appended to this envelope; keep it.
        for bundle in envelope.bundles:
            if id(bundle) not in stored and bundle.incident_id == incident_id:
                kept = self.keep_bundle(bundle)
                if kept:
                    written.append(kept)
        written.append(self.store.put_report(report))
        envelope.reports = [r for r in envelope.reports
                            if r.observation_seq != report.observation_seq]
        envelope.reports.append(report)
        text = markdown.from_envelope(envelope, report.observation_seq,
                                      self.store.details(incident_id)) or ""
        path = self.store.put_text(incident_id,
                                   f"report-{report.observation_seq:04d}.md", text)
        written.append(path)
        # Again after writing: a forget between the check above and these writes would
        # otherwise leave a report behind for an incident whose record is gone.
        if self._forgotten(incident_id, generation, written):
            return None
        self.analysed.append(f"{incident_id}#{report.observation_seq}")
        if self.on_report is not None:
            self.on_report(report, path)
        return report, path

    def sweep(self) -> List[str]:
        """Every incident whose newest record has no real report yet: analysed, or queued.

        No report at all is a record that arrived without evidence or was lost to a
        restart. A placeholder — the transcript written while the model was unreachable —
        is asked again too, on a backoff counted in sweeps (see ``RETRY_MAX_SWEEPS``).
        With a worker running this only queues; it returns the incidents it analysed or
        queued.
        """
        self._sweeps += 1
        generation = self.store.generation()
        if generation != self._generation:
            # Backoffs belong to records that no longer exist; a new one starts fresh.
            self._retry.clear()
            self._generation = generation
        done: List[str] = []
        for incident_id in self.store.incidents():
            envelope = self.store.load(incident_id)
            latest = envelope.latest
            if latest is None:
                continue
            key = (incident_id, latest.record_seq)
            if not self._needed(envelope, latest.record_seq):
                self._retry.pop(key, None)
                continue
            attempts, due_at = self._retry.get(key, (0, 0))
            if self._sweeps < due_at:
                continue
            if self.worker is not None and self.worker.running:
                if not self.worker.put(incident_id, latest.record_seq, True):
                    continue                     # already waiting: not an attempt
            elif self.analyse(incident_id, latest.record_seq) is None:
                continue
            self._retry[key] = (attempts + 1, self._sweeps
                                + min(2 ** attempts, RETRY_MAX_SWEEPS))
            done.append(incident_id)
        return done

    def watch(self, every_s: float = 60.0,
              stop: Optional[Callable[[], bool]] = None) -> None:
        """A sweep on a timer, for records that arrived without evidence."""
        while stop is None or not stop():
            time.sleep(every_s)
            try:
                self.sweep()
            except Exception as exc:                 # noqa: BLE001 - the next sweep
                self.complain("sweep", exc)

    # -- internals ---------------------------------------------------------
    def _forgotten(self, incident_id: str, generation: int, written: List[str]) -> bool:
        """Whether the store forgot everything since ``generation``; if so, take back
        ``written`` and say so — the analysis is dropped, not the process."""
        if self.store.generation() == generation:
            return False
        self.store.unwrite(incident_id, written)
        print(f"[analyst] {incident_id}: the store was cleared while it was being "
              f"analysed; its report was discarded", flush=True)
        return True

    def _passed_over(self, incident_id: str, seq: int, newer: int) -> None:
        self.superseded.append(f"{incident_id}#{seq}>{newer}")
        flow.note(self.flow, flow.ANALYSE, phase=flow.MARK, status=flow.NOT_RUN,
                  label=f"seq{seq} passed over", incident_id=incident_id,
                  detail={"superseded_by": newer,
                          "why": f"record seq {newer} of the same incident was waiting "
                                 f"behind it and will be analysed instead"})

    def _work(self, incident_id: str, seq: Optional[int],
              when_needed: bool = False) -> None:
        if when_needed and seq is not None \
                and not self._needed(self.store.load(incident_id), seq):
            return
        self.analyse(incident_id, seq)

    @staticmethod
    def _needed(envelope: Envelope, seq: int) -> bool:
        """Whether record ``seq`` has no report, or only the model-unavailable one."""
        report = next((r for r in envelope.reports if r.observation_seq == seq), None)
        return report is None or placeholder(report)


class AnalysisQueue:
    """One worker thread, analysing in arrival order, each record queued once.

    One thread and not a pool: both models are CPU-served, and two analyses at once are
    two analyses at half speed with twice the memory. Once per record: a record already
    waiting is not queued again, so a burst of re-deliveries and a sweep landing on the
    same record cost one analysis. A record taken off the queue may be queued again —
    evidence arriving while its record is being analysed is news the running analysis
    has not seen — but not by a sweep, which brings none.

    And once per incident at a time: a record whose incident already has a NEWER record
    waiting is passed over when its turn comes. Its report would describe a moment the
    station has left, and be replaced on the wall before anybody read it; the newer record
    carries the older one's findings in its history and the peak's evidence beside its
    own. On the 2026-09-24 sweep an analysis took about 23 s while one incident emitted a
    record every 16 s for six minutes, so its backlog only grew — and the next incident's
    first record waited 107 s behind the twenty-two records of that one. The newest record
    of an incident is never passed over, which is what makes the closing record always
    analysed: nothing of its incident comes after it. A record passed over whose request
    was unconditional makes the newer one's unconditional too, as ``put`` would have.
    ``on_skip(incident, seq, newer)`` hears each one, so a record without a report can
    say why.

    ``work(incident_id, seq, when_needed)`` is called on the worker thread. Whatever it
    raises is logged and the worker takes the next item; nothing a record does can stop
    the analysis of the records behind it.
    """

    def __init__(self, work: Callable[[str, Optional[int], bool], object],
                 complain: Optional[Complaints] = None, name: str = "np-analyst",
                 on_skip: Optional[Callable[[str, int, int], None]] = None) -> None:
        self.work = work
        self.name = name
        self.complain = complain or Complaints("analyst")
        self.on_skip = on_skip
        self.done = 0
        self.failed = 0
        self.skipped = 0
        self._queue: "queue.Queue[Optional[Tuple[str, Optional[int]]]]" = queue.Queue()
        #: Queued and not yet taken, with whether each is only wanted if still needed.
        self._waiting: Dict[Tuple[str, Optional[int]], bool] = {}
        #: The record being analysed now, if any.
        self._current: Optional[Tuple[str, Optional[int]]] = None
        self._lock = threading.Condition()
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> "AnalysisQueue":
        if not self.running:
            self._stopping.clear()
            self._thread = threading.Thread(target=self._run, name=self.name,
                                            daemon=True)
            self._thread.start()
        return self

    def put(self, incident_id: str, seq: Optional[int],
            when_needed: bool = False) -> bool:
        """Queue one analysis. ``False``: the same record is already waiting.

        A request that is unconditional upgrades a waiting conditional one, so evidence
        arriving behind a sweep's entry for the same record is still analysed. A
        conditional one for the record in hand is ``False`` too: that analysis is the
        answer the sweep is asking for.
        """
        key = (incident_id, seq)
        with self._lock:
            if key in self._waiting:
                self._waiting[key] = self._waiting[key] and when_needed
                return False
            if when_needed and key == self._current:
                return False
            self._waiting[key] = when_needed
        self._queue.put(key)
        return True

    def waiting(self) -> int:
        with self._lock:
            return len(self._waiting)

    def drain(self, timeout_s: float = 10.0) -> bool:
        """Wait until nothing is queued or in hand. ``False`` if that took too long."""
        deadline = time.monotonic() + timeout_s
        with self._lock:
            while self._waiting or self._current is not None:
                left = deadline - time.monotonic()
                if left <= 0 or not self.running:
                    return False
                self._lock.wait(left)
        return True

    def stop(self, wait_s: float = 5.0) -> bool:
        """Finish the item in hand, for up to ``wait_s``, and leave the rest queued."""
        self._stopping.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(max(wait_s, 0.0))
        return not self.running

    def _run(self) -> None:
        while not self._stopping.is_set():
            key = self._queue.get()
            if key is None or self._stopping.is_set():
                break
            with self._lock:
                when_needed = self._waiting.pop(key, False)
                newer = self._newer_waiting(key)
                if newer is None:
                    self._current = key
                else:
                    # A request that was not conditional brought news; the newer
                    # record's analysis is now the one that answers it.
                    later = (key[0], newer)
                    self._waiting[later] = self._waiting[later] and when_needed
                    self.skipped += 1
                    self._lock.notify_all()
            if newer is not None:
                if self.on_skip is not None:
                    try:
                        self.on_skip(key[0], key[1], newer)
                    except Exception as exc:         # noqa: BLE001 - a log line
                        self.complain("noting a passed-over record", exc)
                continue
            try:
                self.work(key[0], key[1], when_needed)
                self.done += 1
            except Exception as exc:                 # noqa: BLE001 - see the docstring
                self.failed += 1
                self.complain(f"analysis of {key[0]}#{key[1]}", exc)
            finally:
                with self._lock:
                    self._current = None
                    self._lock.notify_all()

    def _newer_waiting(self, key: Tuple[str, Optional[int]]) -> Optional[int]:
        """The newest record of ``key``'s incident waiting behind it, if any; under the lock.

        Only numbered records take part. ``seq=None`` asks for "whatever is newest when
        this runs", which no waiting record can make stale.
        """
        incident_id, seq = key
        if seq is None:
            return None
        newer = [other for (inc, other) in self._waiting
                 if inc == incident_id and other is not None and other > seq]
        return max(newer) if newer else None


def placeholder(report: Report) -> bool:
    """A report written because the model did not answer: see ``rca.analyst``."""
    return report.analyst.endswith(UNANSWERED)


def _no_evidence(observation: Observation, exc: BaseException) -> Collected:
    """The bundle of a record whose evidence stage fell over: one item that says so."""
    item = EvidenceItem(tool="none", reason="evidence collection",
                        requested_by="station", status=EvidenceStatus.ERROR,
                        summary=f"evidence collection failed: "
                                f"{type(exc).__name__}: {exc}"[:600])
    return Collected(EvidenceBundle(incident_id=observation.incident_id,
                                    observation_seq=observation.record_seq,
                                    produced_by=PRODUCER, items=(item,),
                                    counts={"items": 1, EvidenceStatus.ERROR.value: 1}))


def seed_from(detector: Detector, paths: Iterable[str]) -> int:
    """Learn what the daemons printed about themselves, from logs we do not replay.

    Given in the order the operator named them, so a log they consider more current wins
    over an earlier one. See ``Detector.seed_config`` for why only the configuration is
    taken. A free function because it is not the station's alone: a one-shot replay of an
    excerpt needs exactly the same thing, and it needs it without a runtime.
    """
    return sum(detector.seed_config(config_scan(path)) for path in paths)


def config_scan(path: str, cap_bytes: int = CONFIG_SCAN_BYTES) -> List[str]:
    """Whole lines from both ends of a file, head first, or nothing if it cannot be read.

    Only WHOLE lines. A chunk boundary lands in the middle of a line, and half of
    ``config item ptp4l.domainNumber is 24`` is ``... is 2`` — a value that parses, is
    wrong, and would send every management request into a domain nobody is in. A missing
    line costs a fallback; a truncated one costs the answer.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(cap_bytes)
            if len(head) < cap_bytes:                    # the whole file, and it is small
                return _whole_lines(head)
            size = handle.seek(0, os.SEEK_END)
            if size <= 2 * cap_bytes:                    # read it once rather than twice
                handle.seek(0)
                return _whole_lines(handle.read())
            handle.seek(size - cap_bytes)
            tail = handle.read()
    except OSError:
        return []
    return _whole_lines(head, drop_last=True) + _whole_lines(tail, drop_first=True)


def _whole_lines(raw: bytes, drop_first: bool = False,
                 drop_last: bool = False) -> List[str]:
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if drop_first:
        lines = lines[1:]
    if drop_last:
        lines = lines[:-1]
    return lines


class Follower:
    """One growing file, followed across truncation and rotation.

    Rotation is checked by inode and by size rather than assumed absent. A log that was
    rotated while a station was faulting is exactly the moment this pipeline is supposed
    to be watching, and a follower that silently keeps reading a deleted file reports a
    healthy station for as long as nobody notices.

    A log that only appears after the watch started is read whole for the same reason a
    rotated one is: everything in it is news. Skipping to its end would silently discard
    the startup lines of a daemon that has just been restarted, which is precisely the
    window an operator restarted it to have looked at.
    """

    def __init__(self, path: str, from_start: bool = False) -> None:
        self.path = path
        self.from_start = from_start
        self._handle = None
        self._inode: Optional[int] = None
        self._buffer = ""
        self._was_absent = False

    def lines(self) -> Iterator[str]:
        """Whatever whole lines are available now. Never blocks."""
        if not self._open():
            return
        chunk = self._handle.read()
        if chunk:
            self._buffer += chunk
        while "\n" in self._buffer:
            line, _, self._buffer = self._buffer.partition("\n")
            yield line

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "Follower":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _open(self) -> bool:
        try:
            stat = os.stat(self.path)
        except OSError:
            self._was_absent = True
            return self._handle is not None      # keep reading what we already hold
        if self._handle is None:
            self._handle = open(self.path, encoding="utf-8", errors="replace")
            self._inode = stat.st_ino
            if not self.from_start and not self._was_absent:
                self._handle.seek(0, os.SEEK_END)
            return True
        if stat.st_ino != self._inode or stat.st_size < self._handle.tell():
            self._handle.close()
            self._handle = None
            self._buffer = ""
            self.from_start = True               # a new file is read whole
            return self._open()
        return True
