# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The simulated station's state, and the daemons' log lines it writes as it changes.

One lock, one clock. Every line the two daemons write and every answer ``sim.render``
gives is read off the same objects under ``SimStation.lock``, on the clock the pipeline
stamps everything with (``pipeline.clock``: seconds since boot), so a log line and a
measurement taken in the same second describe the same state.

THE DAEMONS ARE linuxptp's as a vDU runs them, at log level 7 so they print their
configuration (which is where the detector reads the domain from), and they follow the
pull-in a hardware-timestamped slave does: a foreign master heard, selected four announce
periods later, the servo through s0 and s1 to s2, then nanoseconds. phc2sys runs in
automatic mode (``-a -r``) in the grandmaster's domain, waiting for its ptp4l to be
synchronised before it steers the system clock.

THE CATALOGUE IS THE REFERENCE STATION'S, by name. m05 restarts ptp4l in domain 37 while
the grandmaster and phc2sys stay in 24: the restarted ptp4l prints its new configuration,
hears no announce in its own domain, times its reference out every receipt timeout and
names its own oscillator the best master, and phc2sys loses the ptp4l it was answered by.
``revert`` restarts it in 24.

Nothing here runs a process or touches the machine. The files it writes are its own
logs, in a directory it was given.
"""
from __future__ import annotations

import heapq
import itertools
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .. import clock as host_clock
from ..detect.profile import Profile
from ..dpll_feed import DpllFeed
from ..perturb import STATION, Case
from . import wire

#: What the simulator offers, under the reference station's menu names. Only what this
#: model can play; ``Case.key`` is that menu's option number, kept so the two read alike.
CASES: Tuple[Case, ...] = (
    Case(STATION, "5", "m05_wrong_ptp4l_domain",
         "ptp4l restarted on domain 37 while the grandmaster and phc2sys stay on 24",
         reverts_by_restart=True),
)

#: How often the scheduler looks for lines that are due. Lines are stamped with the time
#: they were due, not the time they were written, so this is latency and not jitter.
TICK_S = 0.05

#: How often the DPLL feed takes a full snapshot, as ``dpll-feed`` does by default.
DPLL_SNAPSHOT_S = 60.0

#: The grandmaster's domain, and the one m05 moves ptp4l to.
GM_DOMAIN = 24
WRONG_DOMAIN = 37

#: How long a systemd restart of a daemon takes, stop to first line.
RESTART_GAP_S = 0.3

#: Announce periods a port collects foreign-master announces for before it selects one:
#: linuxptp's FOREIGN_MASTER_TIME_WINDOW.
FOREIGN_MASTER_WINDOW = 4


@dataclass
class Grandmaster:
    """The clock this station follows, on the far end of its port. Always there."""

    clock: str = "001b21.fffe.aa0001"
    mac: str = "00:1b:21:aa:00:01"
    domain: int = GM_DOMAIN
    clock_class: int = 6               # locked to GNSS
    accuracy: int = 0x21               # within 100 ns
    variance: int = 0x4E5D
    time_source: int = 0x20            # GNSS
    utc_offset: int = 37


@dataclass
class Ptp4l:
    pid: int
    started: float
    domain: int
    alive: bool = True
    port_state: str = "INITIALIZING"
    samples: int = 0
    local_best_said: bool = False
    #: The last servo output, for pmc and the frequency the phc reports.
    offset_ns: int = 0
    freq_ppb: int = 0
    delay_ns: int = 0
    locked_since: Optional[float] = None
    #: Where this run's Delay_Req sequence starts, so a restart starts it again.
    seq_base: int = 0
    #: The process this one replaced was synchronised in phc2sys's domain. Until this one
    #: writes its first line, phc2sys has nothing to tell it otherwise: it keeps steering
    #: from the PHC, and loses its ptp4l only once the new one is there not answering.
    replaced_synced_in: Optional[int] = None


@dataclass
class Phc2sys:
    pid: int
    started: float
    domain: int = GM_DOMAIN
    alive: bool = True
    steering: bool = False
    samples: int = 0
    offset_ns: int = 0
    freq_ppb: int = 0


@dataclass
class Unit:
    """A systemd unit, as ``systemctl show`` reports it."""

    name: str
    pid: int = 0
    started_us: int = 0
    active: bool = False
    restarts: int = 0


@dataclass
class Capture:
    """A packet capture this station ran, for the kernel lines it makes the NIC print."""

    start: float
    end: float


@dataclass
class Fault:
    slug: str
    since: float
    since_wall: float


class SimStation:
    """The station, its daemons and its fault, behind one lock."""

    def __init__(self, profile: Profile, out_dir: str,
                 now: Callable[[], float] = lambda: host_clock.uptime_s() or 0.0,
                 seed: Optional[int] = None, say: Callable[[str], None] = print) -> None:
        if not profile.interfaces:
            raise ValueError("a simulated station needs the interface its profile monitors")
        self.profile = profile
        self.out_dir = out_dir
        self.now = now
        self.say = say
        self.rng = random.Random(seed)  # nosec B311 - the simulator's seeded, deterministic noise, not a secret
        self.lock = threading.RLock()

        self.iface = profile.interfaces[0]
        self.pci = profile.pci_addresses[0] if profile.pci_addresses else "0000:51:00.0"
        self.mac = "3c:fd:fe:5a:1e:40"
        self.clock_id = "3cfdfe.fffe.5a1e40"
        self.dpll_clock_id = (profile.dpll_clock_ids[0] if profile.dpll_clock_ids
                              else str(int("3cfdfefffe5a1e40", 16)))
        self.gm = Grandmaster()
        self.sync_per_s = float(profile.expected_rates.get("sync_per_s") or 1.0)
        self.announce_per_s = float(profile.expected_rates.get("announce_per_s") or 1.0)
        self.receipt_timeout = profile.announce_receipt_timeout

        self.running = False
        self.started_at: Optional[float] = None
        self.ptp4l: Optional[Ptp4l] = None
        self.phc2sys: Optional[Phc2sys] = None
        self.units = {"ptp4l": Unit("ptp4l.service"), "phc2sys": Unit("phc2sys.service")}
        self.fault: Optional[Fault] = None
        self.captures: List[Capture] = []
        self.history: List[str] = []
        self._pids = itertools.count(4100, 7)
        self._queue: List[Tuple[float, int, Callable[[float], None]]] = []
        self._order = itertools.count()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._wall: Optional[float] = None

        os.makedirs(out_dir, exist_ok=True)
        self.paths = {name: os.path.join(out_dir, f"{name}.log")
                      for name in ("ptp4l", "phc2sys", "dpll", "control")}
        # A new log per process: the station reads its feed from the start, and an old
        # simulator's lines would replay a previous run's incidents.
        for path in self.paths.values():
            open(path, "w", encoding="utf-8").close()
        self._dpll_fh = open(self.paths["dpll"], "a", encoding="utf-8", buffering=1)
        self.dpll = DpllFeed(lambda line: self._dpll_fh.write(line + "\n"),
                             profile.dpll_clock_ids, clock=self.now)
        self._at(self.now(), self._dpll_snapshot)
        # A simulator that starts stopped says so, so a station that was grading the
        # daemons of a previous simulator process stops grading them.
        self._marker(self.now(), "stop", "the simulator started; its daemons are stopped")

    # -- the scheduler -------------------------------------------------------
    def _at(self, due: float, fn: Callable[[float], None]) -> None:
        heapq.heappush(self._queue, (due, next(self._order), fn))

    def run_due(self, now: Optional[float] = None) -> int:
        """Everything due by ``now``, in time order. Returns how many ran."""
        ran = 0
        with self.lock:
            now = self.now() if now is None else now
            while self._queue and self._queue[0][0] <= now:
                due, _, fn = heapq.heappop(self._queue)
                fn(due)
                ran += 1
        return ran

    def start_clock(self) -> "SimStation":
        self._thread = threading.Thread(target=self._loop, name="sim-station", daemon=True)
        self._thread.start()
        return self

    def stop_clock(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(TICK_S):
            try:
                self.run_due()
            except Exception as exc:                 # noqa: BLE001 - keep the station up
                self.say(f"[sim] scheduler: {type(exc).__name__}: {exc}")

    # -- what a browser or the lab asks for ------------------------------------
    def status(self) -> Dict[str, object]:
        with self.lock:
            now = self.now()
            p = self.ptp4l
            return {
                "simulated": True,
                "station": self.profile.station,
                "profile_id": self.profile.profile_id,
                "running": self.running,
                "started_s_ago": (round(now - self.started_at, 1)
                                  if self.running and self.started_at is not None else None),
                "phase": self._phase(),
                "fault": self.fault.slug if self.fault else "",
                "fault_s_ago": round(now - self.fault.since, 1) if self.fault else None,
                "fault_since_wall_s": self.fault.since_wall if self.fault else None,
                "ptp4l": ({"pid": p.pid, "domain": p.domain, "port_state": p.port_state,
                           "offset_ns": p.offset_ns} if p and p.alive else None),
                "phc2sys": ({"pid": self.phc2sys.pid, "steering": self.phc2sys.steering}
                            if self.phc2sys and self.phc2sys.alive else None),
                "grandmaster": {"clock": self.gm.clock, "domain": self.gm.domain},
                "iface": self.iface,
                "cases": [case.as_json() for case in CASES],
                "history": self.history[-12:],
            }

    def _phase(self) -> str:
        if not self.running:
            return "stopped"
        p = self.ptp4l
        if self.fault:
            return f"fault {self.fault.slug}"
        if p is None or not p.alive:
            return "restarting ptp4l"
        if self.synchronised():
            return "synchronised"
        return "locking"

    def synchronised(self) -> bool:
        """Both servos at s2: ptp4l a slave of the grandmaster, phc2sys steering from it."""
        p, phc = self.ptp4l, self.phc2sys
        return (p is not None and p.alive and p.port_state == "SLAVE"
                and phc is not None and phc.alive and phc.steering and phc.samples >= 3)

    def _note(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        self.history.append(f"{stamp} {text}")
        self.say(f"[sim] {text}")

    # -- the controls --------------------------------------------------------
    def start(self) -> Tuple[bool, str]:
        with self.lock:
            if self.running:
                return False, "the simulated daemons are already running"
            now = self.now()
            self._marker(now, "start", "its daemons start now")
            self.running = True
            self.started_at = now
            self._start_ptp4l(now + 0.05, GM_DOMAIN)
            self._start_phc2sys(now + 0.6)
            self._note(f"daemons started: ptp4l on {self.iface} in domain {GM_DOMAIN}, "
                       f"phc2sys -a -r")
            return True, "started"

    def stop(self) -> Tuple[bool, str]:
        with self.lock:
            if not self.running:
                return False, "the simulated daemons are not running"
            for daemon in (self.ptp4l, self.phc2sys):
                if daemon is not None:
                    daemon.alive = False
            for unit in self.units.values():
                unit.active = False
            self.running = False
            self.fault = None
            self._marker(self.now(), "stop", "its daemons stopped")
            self._note("daemons stopped; their logs go quiet, which the detector reads "
                       "as a station that stopped writing")
            return True, "stopped"

    def inject(self, slug: str) -> Tuple[int, str]:
        with self.lock:
            case = next((c for c in CASES if c.slug == slug), None)
            if case is None:
                return 404, f"no simulated case named {slug!r}"
            if not self.running:
                return 409, "start the simulated station first"
            if self.fault is not None:
                return 409, f"a fault is already active: {self.fault.slug}"
            if not self.synchronised():
                # A fault pressed into a station that is still pulling in is two stories in
                # one incident: the detector would report the servo that never locked as
                # well as the fault, and the demo would explain neither.
                return 409, ("the simulated station is still locking: wait for "
                             "'synchronised', then press it")
            now = self.now()
            self.fault = Fault(slug, now, round(time.time(), 3))
            if slug == "m05_wrong_ptp4l_domain":
                self._restart_ptp4l(now, WRONG_DOMAIN)
            self._note(f"injected {slug}: {case.what}")
            return 200, f"[OK] {slug} is active"

    def revert(self) -> Tuple[int, str]:
        with self.lock:
            if self.fault is None:
                return 200, "[OK] no active fault; nothing to revert"
            slug = self.fault.slug
            if slug == "m05_wrong_ptp4l_domain" and self.running:
                self._restart_ptp4l(self.now(), GM_DOMAIN)
            self.fault = None
            self._note(f"reverted {slug}: ptp4l restarted in domain {GM_DOMAIN}")
            return 200, f"[OK] {slug} reverted"

    # -- the log -------------------------------------------------------------
    def _marker(self, at: float, what: str, why: str) -> None:
        """The start or stop of a simulated run, for the station (``sim.sim_marker``).

        A station started with ``--sim-control`` grades nothing between a stop and the
        next start, and grades a run from a fresh detector: switching the simulator off
        and on is not a fault of the station it simulates.
        """
        with open(self.paths["control"], "a", encoding="utf-8") as fh:
            fh.write(f"np-sim[{at:.3f}]: SIMULATION {what} — {why}\n")

    def _write(self, name: str, at: float, body: str) -> None:
        with open(self.paths[name], "a", encoding="utf-8") as fh:
            fh.write(f"{name}[{at:.3f}]: {body}\n")

    # -- ptp4l ----------------------------------------------------------------
    def _config_lines(self, domain: int) -> List[str]:
        """What ``ptp4l -l 7`` prints of its configuration at start, in its own order."""
        port = self.iface
        items = [
            ("(null)", "assume_two_step", "0"), ("(null)", "check_fup_sync", "0"),
            ("(null)", "clockClass", "248"), ("(null)", "clockAccuracy", "0xfe"),
            ("(null)", "domainNumber", str(domain)), ("(null)", "priority1", "128"),
            ("(null)", "priority2", "128"), ("(null)", "slaveOnly", "1"),
            ("(null)", "logging_level", "7"), ("(null)", "summary_interval", "0"),
            ("(null)", "time_stamping", "hardware"), ("(null)", "tx_timestamp_timeout", "10"),
            ("(null)", "uds_address", "/var/run/ptp4l"),
            ("(null)", "network_transport", "L2"), ("(null)", "delay_mechanism", "E2E"),
            (port, "logAnnounceInterval", "0"), (port, "logSyncInterval", "0"),
            (port, "logMinDelayReqInterval", "0"),
            (port, "announceReceiptTimeout", str(self.receipt_timeout)),
            (port, "network_transport", "L2"), (port, "delay_mechanism", "E2E"),
        ]
        return [f"config item {section}.{key} is {value}" for section, key, value in items]

    def _start_ptp4l(self, at: float, domain: int) -> None:
        proc = Ptp4l(pid=next(self._pids), started=at, domain=domain,
                     seq_base=self.rng.randrange(0, 60000))
        self.ptp4l = proc
        unit = self.units["ptp4l"]
        unit.pid, unit.started_us, unit.active = proc.pid, int(at * 1e6), True

        def begin(t: float) -> None:
            if not proc.alive:
                return
            for i, body in enumerate(self._config_lines(domain)):
                self._write("ptp4l", t + i * 0.0001, body)
            t += 0.004
            self._write("ptp4l", t, "selected /dev/ptp0 as PTP clock")
            self._write("ptp4l", t + 0.001,
                        f"port 1 ({self.iface}): INITIALIZING to LISTENING on INIT_COMPLETE")
            self._write("ptp4l", t + 0.002,
                        "port 0 (/var/run/ptp4l): INITIALIZING to LISTENING on INIT_COMPLETE")
            self._write("ptp4l", t + 0.003,
                        "port 0 (/var/run/ptp4lro): INITIALIZING to LISTENING on "
                        "INIT_COMPLETE")
            proc.port_state = "LISTENING"
            if domain == self.gm.domain:
                self._at(t + self._announce_s() * 0.9, hear)
            else:
                self._at(t + self._timeout_s(), timed_out)

        def hear(t: float) -> None:
            if not proc.alive:
                return
            self._write("ptp4l", t, f"port 1 ({self.iface}): new foreign master "
                                    f"{self.gm.clock}-1")
            self._at(t + FOREIGN_MASTER_WINDOW * self._announce_s(), select)

        def select(t: float) -> None:
            if not proc.alive:
                return
            self._write("ptp4l", t, f"selected best master clock {self.gm.clock}")
            self._write("ptp4l", t + 0.0002,
                        f"port 1 ({self.iface}): LISTENING to UNCALIBRATED on RS_SLAVE")
            proc.port_state = "UNCALIBRATED"
            self._at(t + 0.9, sample)

        def sample(t: float) -> None:
            if not proc.alive:
                return
            k = proc.samples
            servo = 0 if k == 0 else 1 if k == 1 else 2
            if k == 0:
                offset = self.rng.randint(18000, 42000) * self.rng.choice((-1, 1))
            elif k == 1:
                offset = self.rng.randint(-900, 900)
            else:
                pull = 600.0 * (0.45 ** (k - 2))
                offset = int(round(pull * self.rng.choice((-1, 1))
                                   + self.rng.gauss(0.0, 3.0)))
            freq = int(round(-5810 + (2400 * 0.5 ** k if k < 6 else 0)
                             + self.rng.gauss(0.0, 1.5)))
            delay = int(round(512 + self.rng.gauss(0.0, 2.0)))
            proc.offset_ns, proc.freq_ppb, proc.delay_ns = offset, freq, delay
            self._write("ptp4l", t, f"master offset {offset:9d} s{servo} freq {freq:+7d} "
                                    f"path delay {delay:9d}")
            if servo == 2 and proc.port_state == "UNCALIBRATED":
                self._write("ptp4l", t + 0.0001, f"port 1 ({self.iface}): UNCALIBRATED to "
                                                 f"SLAVE on MASTER_CLOCK_SELECTED")
                proc.port_state = "SLAVE"
                proc.locked_since = t
            proc.samples += 1
            self._at(t + 1.0 / self.sync_per_s, sample)

        def timed_out(t: float) -> None:
            if not proc.alive:
                return
            # A slave-only port with no master in its domain stays LISTENING and says only
            # this, once per receipt timeout (linuxptp at -l 7).
            self._write("ptp4l", t, f"port 1 ({self.iface}): announce timeout")
            if not proc.local_best_said:
                self._write("ptp4l", t + 0.0001,
                            f"selected local clock {self.clock_id} as best master")
                proc.local_best_said = True
            self._at(t + self._timeout_s(), timed_out)

        self._at(at, begin)

    def _restart_ptp4l(self, now: float, domain: int) -> None:
        old = self.ptp4l
        synced_in = (old.domain if old is not None and old.alive
                     and old.port_state == "SLAVE" else None)
        if old is not None:
            old.alive = False
        self.units["ptp4l"].active = False
        self._start_ptp4l(now + RESTART_GAP_S, domain)
        self.ptp4l.replaced_synced_in = synced_in

    def _announce_s(self) -> float:
        return 1.0 / self.announce_per_s

    def _timeout_s(self) -> float:
        return self.receipt_timeout * self._announce_s() + self.rng.uniform(0.0, 0.1)

    # -- phc2sys --------------------------------------------------------------
    def _start_phc2sys(self, at: float) -> None:
        proc = Phc2sys(pid=next(self._pids), started=at)
        self.phc2sys = proc
        unit = self.units["phc2sys"]
        unit.pid, unit.started_us, unit.active = proc.pid, int(at * 1e6), True

        def poll(t: float) -> None:
            if not proc.alive:
                return
            ptp = self.ptp4l
            answered = ptp is not None and (
                (ptp.alive and ptp.domain == proc.domain and ptp.port_state == "SLAVE")
                or (t < ptp.started and ptp.replaced_synced_in == proc.domain))
            if not answered:
                if proc.steering:
                    proc.steering, proc.samples = False, 0
                self._write("phc2sys", t, "Waiting for ptp4l...")
            else:
                if not proc.steering:
                    self._write("phc2sys", t, "reconfiguring after port state change")
                    self._write("phc2sys", t + 0.0001,
                                "selecting CLOCK_REALTIME for synchronization")
                    self._write("phc2sys", t + 0.0002,
                                f"selecting {self.iface} as the master clock")
                    proc.steering = True
                k = proc.samples
                servo = 0 if k == 0 else 1 if k == 1 else 2
                offset = (self.rng.randint(2000, 9000) if k == 0
                          else int(round(self.rng.gauss(0.0, 6.0)
                                         + (300 * 0.4 ** (k - 1) if k < 8 else 0))))
                freq = int(round(12345 + self.rng.gauss(0.0, 2.0)))
                delay = int(round(520 + self.rng.gauss(0.0, 4.0)))
                proc.offset_ns, proc.freq_ppb = offset, freq
                self._write("phc2sys", t + 0.0003,
                            f"CLOCK_REALTIME phc offset {offset:9d} s{servo} freq "
                            f"{freq:+7d} delay {delay:6d}")
                proc.samples += 1
            interval = self.profile.processes.get("phc2sys")
            self._at(t + (interval.sample_interval_s if interval else 1.0), poll)

        self._at(at, poll)

    # -- the DPLLs ------------------------------------------------------------
    def dpll_devices(self) -> List[dict]:
        """``dpll -j device show``'s list: the NIC's EEC and PPS DPLLs, on GNSS."""
        common = {"module-name": "ice", "mode": "automatic",
                  "mode-supported": ["automatic"], "clock-id": int(self.dpll_clock_id),
                  "lock-status": "locked-ho-acq", "lock-status-error": "none"}
        return [{"id": 0, "type": "eec", **common}, {"id": 1, "type": "pps", **common}]

    def dpll_pins(self) -> List[dict]:
        def parents(state: str, prio: int, phase: Optional[int]) -> List[dict]:
            out = []
            for dev in (0, 1):
                entry = {"parent-id": dev, "direction": "input", "prio": prio,
                         "state": state}
                if phase is not None:
                    entry["phase-offset"] = phase + self.rng.randint(-40000, 40000)
                out.append(entry)
            return out
        clock = int(self.dpll_clock_id)
        return [
            {"id": 0, "module-name": "ice", "clock-id": clock, "board-label": "GNSS-1PPS",
             "type": "gnss", "frequency": 1, "capabilities": ["priority-can-change"],
             "parent-device": parents("connected", 0, -1520000),
             "fractional-frequency-offset": 0},
            {"id": 1, "module-name": "ice", "clock-id": clock, "board-label": "SMA1",
             "type": "ext", "frequency": 1, "capabilities": ["state-can-change",
                                                             "priority-can-change"],
             "parent-device": parents("selectable", 2, None)},
            {"id": 2, "module-name": "ice", "clock-id": clock, "board-label": "SMA2",
             "type": "ext", "frequency": 10000000, "capabilities": ["state-can-change"],
             "parent-device": [{"parent-id": dev, "direction": "output",
                                "state": "disconnected"} for dev in (0, 1)]},
        ]

    def _dpll_snapshot(self, t: float) -> None:
        self.dpll.snapshot(self.dpll_devices(), self.dpll_pins())
        self._at(t + DPLL_SNAPSHOT_S, self._dpll_snapshot)

    # -- the wire ---------------------------------------------------------------
    def frames(self, start: float, end: float) -> List[wire.Frame]:
        """Every PTP frame on this station's port between two moments, in time order.

        The grandmaster serves its domain whatever this station does. This station's
        ptp4l asks it for a delay measurement once a second while it follows it, and a
        slave-only port with no master — m05's — is required to stay silent.
        """
        out: List[wire.Frame] = []
        sync_s, ann_s = 1.0 / self.sync_per_s, self._announce_s()
        wall = self.wall_offset()
        for k in range(int(start / sync_s), int(end / sync_s) + 1):
            at = k * sync_s + 0.103 * sync_s
            if not start <= at < end:
                continue
            origin = at + wall + self.gm.utc_offset - 0.0000025
            out.append(self._gm_frame(at, wire.SYNC, k, 0, two_step=True))
            out.append(self._gm_frame(at + 0.00004, wire.FOLLOW_UP, k, 0, origin_s=origin))
        for k in range(int(start / ann_s), int(end / ann_s) + 1):
            at = k * ann_s + 0.611 * ann_s
            if start <= at < end:
                out.append(self._gm_frame(at, wire.ANNOUNCE, k, 0,
                                          origin_s=at + wall + self.gm.utc_offset))
        p = self.ptp4l
        if (p is not None and p.alive and p.domain == self.gm.domain
                and p.port_state in ("UNCALIBRATED", "SLAVE")):
            for k in range(int(start), int(end) + 1):
                at = k + 0.377
                if not (start <= at < end and at >= p.started + 6.0):
                    continue
                seq = (p.seq_base + k) & 0xFFFF
                out.append(wire.Frame(at, wire.DELAY_REQ, self.mac, self.clock_id, 1,
                                      p.domain, seq, wire.NO_INTERVAL))
                out.append(self._gm_frame(at + 0.00021, wire.DELAY_RESP, seq, 0,
                                          origin_s=at + wall + self.gm.utc_offset,
                                          requester=self.clock_id))
        out.sort(key=lambda f: f.at_mono_s)
        return out

    def _gm_frame(self, at: float, kind: int, seq: int, log_interval: int,
                  two_step: bool = False, origin_s: float = 0.0,
                  requester: str = "") -> wire.Frame:
        gm = self.gm
        return wire.Frame(at, kind, gm.mac, gm.clock, 1, gm.domain, seq & 0xFFFF,
                          log_interval, origin_s=origin_s, two_step=two_step,
                          gm_class=gm.clock_class, gm_accuracy=gm.accuracy,
                          gm_variance=gm.variance, gm_clock=gm.clock,
                          time_source=gm.time_source, utc_offset=gm.utc_offset,
                          requester_clock=requester, requester_port=1 if requester else 0)

    def wall_offset(self) -> float:
        """What to add to a stamp on this station's clock to get a UNIX time.

        Taken once: ``/proc/uptime`` moves in hundredths of a second, so an offset read
        per capture would move every frame's arrival against its origin by up to 10 ms
        between two captures, which is what a path delay change looks like.
        """
        if self._wall is None:
            self._wall = time.time() - self.now()
        return self._wall
