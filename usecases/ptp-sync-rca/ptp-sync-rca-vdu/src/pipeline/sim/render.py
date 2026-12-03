# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Every command and file the evidence tools read, answered from the simulated station.

The answers are the programs' own output formats, because the tools parse those and
nothing else: ``ethtool``'s indented ``key: value``, ``pmc``'s datasets, ``dpll -j`` and
``devlink -j`` JSON, ``/proc/<pid>/stat`` counted from its last parenthesis. A command
this does not model answers 127 with a sentence saying so, the way a station without
the program would — never an empty success, which a tool would read as a measurement.

Read under the station's lock, so one answer describes one moment. The one command that
takes time, ``tcpdump``, waits outside it (``Renderer.run``), and is rendered at the end
of its window from what the station was doing then.
"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

from . import wire
from .station import Capture, SimStation

#: What a station without the program answers.
NOT_MODELLED = 127

#: The tool server's own process on the simulated station, and the ``ps`` it starts:
#: ``host_load`` leaves both out of the competition for a core.
SELF_PID, SELF_PPID, PS_PID = 5555, 5501, 5602

#: The kernel the simulated station runs, named so nobody mistakes it for a build.
KERNEL = "6.8.0-simulated"

CORES = 16

#: The cores the PTP daemons are pinned to, as ``Cpus_allowed_list`` reports them.
DAEMON_CORE = 2


class Renderer:
    def __init__(self, station: SimStation, sleep=time.sleep) -> None:
        self.station = station
        self.sleep = sleep

    # -- run -------------------------------------------------------------------
    def run(self, argv: Sequence[str], timeout_s: float) -> Dict[str, object]:
        """One command: ``{"rc", "stdout", "stderr", "duration_s", "timed_out"}``."""
        argv = [str(a) for a in argv]
        name = argv[0].rsplit("/", 1)[-1] if argv else ""
        if name == "tcpdump":
            return self._tcpdump(argv, timeout_s)
        with self.station.lock:
            handler = {
                "dmesg": self._dmesg, "ethtool": self._ethtool,
                "systemctl": self._systemctl, "pgrep": self._pgrep, "ps": self._ps,
                "pmc": self._pmc, "lspci": self._lspci, "dpll": self._dpll,
                "timedatectl": self._timedatectl, "devlink": self._devlink,
            }.get(name)
            if handler is None:
                return _result(NOT_MODELLED, "", f"{name}: not part of the simulated "
                                                 f"station")
            rc, out, err = handler(argv)
        return _result(rc, out, err, duration_s=0.02)

    # -- read ------------------------------------------------------------------
    def read(self, path: str) -> Optional[str]:
        with self.station.lock:
            return self._read(path)

    def _read(self, path: str) -> Optional[str]:
        s = self.station
        now = s.now()
        parts = path.strip("/").split("/")
        if path == "/proc/loadavg":
            return f"0.31 0.27 0.22 2/{412 + self._threads()} {int(now) % 30000 + 9000}\n"
        if path == "/proc/stat":
            busy = int(now * 100)
            lines = [f"cpu  {busy * 2} 0 {busy} {busy * 60} 120 0 40 0 0 0"]
            lines += [f"cpu{n} {busy // 8} 0 {busy // 16} {busy * 4} 8 0 2 0 0 0"
                      for n in range(CORES)]
            return "\n".join(lines) + "\nintr 0\nctxt 0\nbtime 0\n"
        if path == "/proc/pressure/cpu":
            return ("some avg10=0.08 avg60=0.06 avg300=0.05 total=48211903\n"
                    "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
        if path == "/proc/uptime":
            return f"{now:.2f} {now * CORES * 0.9:.2f}\n"
        if path == "/proc/sys/kernel/osrelease":
            return KERNEL + "\n"
        if path == "/proc/self/stat":
            return _stat_line(SELF_PID, "python3", "R", SELF_PPID, now - 600.0, 6)
        if len(parts) == 3 and parts[0] == "proc" and parts[1].isdigit():
            return self._proc_file(int(parts[1]), parts[2], now)
        if path == f"/sys/class/net/{s.iface}/address":
            return s.mac + "\n"
        if path == f"/sys/class/net/{s.iface}/device/uevent":
            return (f"DRIVER=ice\nPCI_CLASS=20000\nPCI_ID=8086:159B\n"
                    f"PCI_SUBSYS_ID=8086:0003\nPCI_SLOT_NAME={s.pci}\n"
                    f"MODALIAS=pci:v00008086d0000159Bsv00008086sd00000003bc02sc00i00\n")
        if path.startswith("/sys/module/ice/"):
            return {"initstate": "live\n", "srcversion": "8C1F4D2A6B0E3F5A9D7C21E\n",
                    "taint": "\n", "refcnt": "0\n"}.get(parts[-1])
        return None

    def _proc_file(self, pid: int, name: str, now: float) -> Optional[str]:
        proc = self._process(pid)
        if proc is None:
            return None
        comm, started, core = proc
        if name == "stat":
            return _stat_line(pid, comm, "S", 1, started, core)
        if name == "status":
            return (f"Name:\t{comm}\nUmask:\t0022\nState:\tS (sleeping)\nTgid:\t{pid}\n"
                    f"Pid:\t{pid}\nPPid:\t1\nThreads:\t1\n"
                    f"Cpus_allowed:\t{1 << core:x}\nCpus_allowed_list:\t{core}\n"
                    f"voluntary_ctxt_switches:\t{int((now - started) * 3)}\n"
                    f"nonvoluntary_ctxt_switches:\t{int((now - started) * 0.01)}\n")
        if name == "schedstat":
            up = max(0.0, now - started)
            # About 180 µs on a core per second and a few µs waiting for one: a daemon
            # that wakes for each message and sleeps again, on a core nobody else wants.
            return f"{int(up * 180_000)} {int(up * 3_500)} {int(up * 3)}\n"
        return None

    def _process(self, pid: int) -> Optional[Tuple[str, float, int]]:
        """(name, start, core) of a live process of the simulated station, by pid."""
        s = self.station
        for daemon, name in ((s.ptp4l, "ptp4l"), (s.phc2sys, "phc2sys")):
            if daemon is not None and daemon.alive and daemon.pid == pid:
                return name, daemon.started, DAEMON_CORE
        for row in _BACKGROUND:
            if row[0] == pid:
                return row[5], 3.0 + pid / 1000.0, int(row[4])
        return None

    def _threads(self) -> int:
        s = self.station
        return sum(1 for d in (s.ptp4l, s.phc2sys) if d is not None and d.alive)

    # -- the commands ----------------------------------------------------------
    def _dmesg(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        lines = [(t, body.format(pci=s.pci, iface=s.iface, kernel=KERNEL))
                 for t, body in _BOOT_DMESG]
        for cap in s.captures:
            lines.append((cap.start, f"ice {s.pci} {s.iface}: entered promiscuous mode"))
            if cap.end <= s.now():
                lines.append((cap.end, f"ice {s.pci} {s.iface}: left promiscuous mode"))
        lines.sort()
        return 0, "".join(f"[{t:12.6f}] {body}\n" for t, body in lines), ""

    def _ethtool(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        flag = argv[1] if len(argv) > 2 else ""
        iface = argv[-1]
        if iface != s.iface:
            return 1, "", f"netlink error: no device matches name ({iface})"
        if flag == "-S":
            return 0, self._counters(), ""
        if flag == "-T":
            return 0, (f"Time stamping parameters for {iface}:\nCapabilities:\n"
                       "\thardware-transmit\n\tsoftware-transmit\n\thardware-receive\n"
                       "\tsoftware-receive\n\tsoftware-system-clock\n\thardware-raw-clock\n"
                       "PTP Hardware Clock: 0\nHardware Transmit Timestamp Modes:\n"
                       "\toff\n\ton\nHardware Receive Filter Modes:\n\tnone\n\tall\n"), ""
        if flag == "-i":
            return 0, (f"driver: ice\nversion: {KERNEL}\n"
                       "firmware-version: 4.40 0x8001c967 1.3534.0\n"
                       f"expansion-rom-version: \nbus-info: {s.pci}\n"
                       "supports-statistics: yes\nsupports-test: yes\n"
                       "supports-eeprom-access: yes\nsupports-register-dump: yes\n"
                       "supports-priv-flags: yes\n"), ""
        return 0, (f"Settings for {iface}:\n\tSupported ports: [ FIBRE ]\n"
                   "\tSupported link modes:   25000baseSR/Full\n"
                   "\tSupported pause frame use: Symmetric\n"
                   "\tSupports auto-negotiation: Yes\n"
                   "\tAdvertised link modes:  25000baseSR/Full\n"
                   "\tSpeed: 25000Mb/s\n\tDuplex: Full\n\tAuto-negotiation: off\n"
                   "\tPort: FIBRE\n\tPHYAD: 0\n\tTransceiver: internal\n"
                   "\tLink detected: yes\n"), ""

    def _counters(self) -> str:
        """``ethtool -S``: ice's names, nothing lost, the PTP multicast arriving."""
        s = self.station
        now = s.now()
        frames_per_s = 2 * s.sync_per_s + s.announce_per_s
        p = s.ptp4l
        asking = (p is not None and p.alive and p.domain == s.gm.domain
                  and p.port_state in ("UNCALIBRATED", "SLAVE"))
        rx_mc = int(now * frames_per_s) + 1841
        tx_mc = int(now * 0.6) + (int(now - p.started) if asking else 0)
        values = [
            ("rx_unicast", int(now * 41) + 90211), ("tx_unicast", int(now * 37) + 81002),
            ("rx_multicast", rx_mc + int(now * 0.2)), ("tx_multicast", tx_mc),
            ("rx_broadcast", int(now * 0.4) + 77), ("tx_broadcast", int(now * 0.1) + 12),
            ("rx_bytes", int(now * 5200) + 9123456), ("tx_bytes", int(now * 4700) + 8012345),
            ("rx_dropped", 0), ("tx_errors", 0), ("tx_linearize", 0), ("tx_busy", 0),
            ("tx_restart", 0), ("rx_csum_bad", 0), ("rx_page_failed", 0),
            ("rx_buf_failed", 0), ("tx_hwtstamp_skipped", 0), ("tx_hwtstamp_timeouts", 0),
            ("tx_hwtstamp_flushed", 0), ("tx_hwtstamp_discarded", 0),
            ("late_cached_phc_updates", 0),
            ("rx_multicast.nic", rx_mc), ("tx_multicast.nic", tx_mc),
            ("rx_crc_errors.nic", 0), ("rx_length_errors.nic", 0),
            ("rx_undersize.nic", 0), ("rx_oversize.nic", 0), ("rx_fragments.nic", 0),
            ("rx_jabber.nic", 0), ("link_xon_rx.nic", 0), ("link_xoff_rx.nic", 0),
        ]
        return "NIC statistics:\n" + "".join(f"     {k}: {v}\n" for k, v in values)

    def _systemctl(self, argv: List[str]) -> Tuple[int, str, str]:
        unit_name = next((a for a in argv[2:] if not a.startswith("--")), "")
        unit = next((u for u in self.station.units.values() if u.name == unit_name), None)
        if unit is None:
            # What systemd prints for a unit it does not know: no ActiveState worth having.
            return 0, "ActiveState=inactive\nSubState=dead\nResult=success\nNRestarts=0\n" \
                      "ExecMainPID=0\nExecMainStartTimestampMonotonic=0\n", ""
        if unit.active:
            body = (f"ActiveState=active\nSubState=running\nResult=success\n"
                    f"NRestarts={unit.restarts}\nExecMainPID={unit.pid}\n"
                    f"ExecMainStartTimestampMonotonic={unit.started_us}\n")
        else:
            body = (f"ActiveState=inactive\nSubState=dead\nResult=success\n"
                    f"NRestarts={unit.restarts}\nExecMainPID=0\n"
                    f"ExecMainStartTimestampMonotonic={unit.started_us}\n")
        wanted = [a.split("=", 1)[1] for a in argv if a.startswith("--property=")]
        if wanted:
            body = "".join(line + "\n" for line in body.splitlines()
                           if line.split("=", 1)[0] in wanted)
        return 0, body, ""

    def _pgrep(self, argv: List[str]) -> Tuple[int, str, str]:
        name = argv[-1]
        pids = [str(pid) for pid, comm in self._table_names() if comm == name]
        return (0, "\n".join(pids) + "\n", "") if pids else (1, "", "")

    def _table_names(self) -> List[Tuple[int, str]]:
        return [(int(row[0]), row[5]) for row in self._rows()]

    def _rows(self) -> List[Tuple[int, int, float, str, str, str]]:
        """(pid, ppid, pcpu, rtprio, psr, comm) — every process, busiest first."""
        s = self.station
        rows = [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in _BACKGROUND]
        for daemon, name, cpu in ((s.ptp4l, "ptp4l", 0.2), (s.phc2sys, "phc2sys", 0.1)):
            if daemon is not None and daemon.alive:
                rows.append((daemon.pid, 1, cpu, "-", str(DAEMON_CORE), name))
        rows.append((SELF_PID, SELF_PPID, 1.1, "-", "6", "python3"))
        rows.append((PS_PID, SELF_PID, 0.0, "-", "6", "ps"))
        return sorted(rows, key=lambda row: -row[2])

    def _ps(self, argv: List[str]) -> Tuple[int, str, str]:
        out = []
        for pid, ppid, pcpu, rtprio, psr, comm in self._rows():
            policy = "FF" if rtprio not in ("-", "0") else "TS"
            out.append(f"{pid:>7} {ppid:>7} {pcpu:4.1f} {rtprio:>3} {policy:<3} {psr:>3} "
                       f"{comm}")
        return 0, "\n".join(out) + "\n", ""

    def _pmc(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        domain = int(argv[argv.index("-d") + 1]) if "-d" in argv else 0
        asks = [a for a in argv[1:] if a.startswith("GET ")]
        p = s.ptp4l
        answers = p is not None and p.alive and p.domain == domain \
            and p.port_state != "INITIALIZING"
        out: List[str] = []
        for seq, ask in enumerate(asks):
            out.append(f"sending: {ask}")
            if not answers:
                continue
            dataset = ask.split(" ", 1)[1].strip()
            fields = self._dataset(dataset)
            if fields is None:
                continue
            out.append(f"\t{s.clock_id}-{1 if dataset == 'PORT_DATA_SET' else 0} seq {seq} "
                       f"RESPONSE MANAGEMENT {dataset} ")
            width = max(len(k) for k, _ in fields) + 1
            out.extend(f"\t\t{k:<{width}}{v}" for k, v in fields)
        return 0, "\n".join(out) + "\n", ""

    def _dataset(self, name: str) -> Optional[List[Tuple[str, str]]]:
        s = self.station
        p = s.ptp4l
        following = p.port_state in ("UNCALIBRATED", "SLAVE")
        gm = s.gm
        gm_id = gm.clock if following else s.clock_id
        if name == "DEFAULT_DATA_SET":
            return [("twoStepFlag", "1"), ("slaveOnly", "1"), ("numberPorts", "1"),
                    ("priority1", "128"), ("clockClass", "255"),
                    ("clockAccuracy", "0xfe"), ("offsetScaledLogVariance", "0xffff"),
                    ("priority2", "128"), ("clockIdentity", s.clock_id),
                    ("domainNumber", str(p.domain))]
        if name == "PARENT_DATA_SET":
            return [("parentPortIdentity", f"{gm.clock}-1" if following
                     else f"{s.clock_id}-0"),
                    ("parentStats", "0"),
                    ("observedParentOffsetScaledLogVariance", "0xffff"),
                    ("observedParentClockPhaseChangeRate", "0x7fffffff"),
                    ("grandmasterPriority1", "128"),
                    ("gm.ClockClass", str(gm.clock_class if following else 255)),
                    ("gm.ClockAccuracy", f"0x{gm.accuracy:02x}" if following else "0xfe"),
                    ("gm.OffsetScaledLogVariance",
                     f"0x{gm.variance:04x}" if following else "0xffff"),
                    ("grandmasterPriority2", "128"), ("grandmasterIdentity", gm_id)]
        if name == "CURRENT_DATA_SET":
            return [("stepsRemoved", "1" if following else "0"),
                    ("offsetFromMaster", f"{p.offset_ns if following else 0}.0"),
                    ("meanPathDelay", f"{p.delay_ns if following else 0}.0")]
        if name == "TIME_PROPERTIES_DATA_SET":
            return [("currentUtcOffset", str(gm.utc_offset)), ("leap61", "0"),
                    ("leap59", "0"), ("currentUtcOffsetValid", "1" if following else "0"),
                    ("ptpTimescale", "1"), ("timeTraceable", "1" if following else "0"),
                    ("frequencyTraceable", "1" if following else "0"),
                    ("timeSource", f"0x{gm.time_source if following else 0xa0:02x}")]
        if name == "PORT_DATA_SET":
            return [("portIdentity", f"{s.clock_id}-1"), ("portState", p.port_state),
                    ("logMinDelayReqInterval", "0"), ("peerMeanPathDelay", "0"),
                    ("logAnnounceInterval", "0"),
                    ("announceReceiptTimeout", str(s.receipt_timeout)),
                    ("logSyncInterval", "0"), ("delayMechanism", "1"),
                    ("logMinPdelayReqInterval", "0"), ("versionNumber", "2")]
        if name == "TIME_STATUS_NP":
            return [("master_offset", str(p.offset_ns if following else 0)),
                    ("ingress_time", str(int((s.now() + s.wall_offset()) * 1e9))),
                    ("cumulativeScaledRateOffset", "+0.000000000"),
                    ("scaledLastGmPhaseChange", "0"), ("gmTimeBaseIndicator", "0"),
                    ("lastGmPhaseChange", "0x0000'0000000000000000.0000"),
                    ("gmPresent", "true" if following else "false"),
                    ("gmIdentity", gm_id)]
        return None

    def _lspci(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        serial = int(s.dpll_clock_id).to_bytes(8, "big").hex()
        dsn = "-".join(serial[i:i + 2] for i in range(0, 16, 2))
        return 0, (f"{s.pci[5:]} Ethernet controller: Intel Corporation Ethernet Controller "
                   f"E810-XXV for SFP (rev 02)\n"
                   f"\tSubsystem: Intel Corporation Ethernet Network Adapter E810-XXV-2\n"
                   f"\tFlags: bus master, fast devsel, latency 0, IRQ 16, NUMA node 0\n"
                   f"\tCapabilities: [150] Device Serial Number {dsn}\n"
                   f"\tKernel driver in use: ice\n\tKernel modules: ice\n"), ""

    def _dpll(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        if "device" in argv:
            return 0, json.dumps({"device": s.dpll_devices()}), ""
        if "pin" in argv:
            return 0, json.dumps({"pin": s.dpll_pins()}), ""
        return 1, "", "dpll: unsupported request on the simulated station"

    def _timedatectl(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        steering = s.phc2sys is not None and s.phc2sys.alive and s.phc2sys.steering
        return 0, ("Timezone=Etc/UTC\nLocalRTC=no\nCanNTP=yes\nNTP=no\n"
                   f"NTPSynchronized={'yes' if steering else 'no'}\n"
                   f"TimeUSec={time.strftime('%a %Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"), ""

    def _devlink(self, argv: List[str]) -> Tuple[int, str, str]:
        s = self.station
        running = {"fw.mgmt": "7.4.13", "fw.mgmt.api": "1.7.11", "fw.undi": "1.3534.0",
                   "fw.psid.api": "4.40", "fw.bundle_id": "0x8001c967",
                   "fw.app.name": "ICE OS Default Package", "fw.app": "1.3.36.0",
                   "fw.netlist": "4.4.5000-1.15.0", "fw.cgu": "8032.16973825.6021"}
        stored = {k: v for k, v in running.items() if k in ("fw.undi", "fw.psid.api",
                                                            "fw.bundle_id", "fw.netlist")}
        serial = int(s.dpll_clock_id).to_bytes(8, "big").hex()
        return 0, json.dumps({"info": {f"pci/{s.pci}": {
            "driver": "ice",
            "serial_number": "-".join(serial[i:i + 2] for i in range(0, 16, 2)),
            "versions": {"fixed": {"board.id": "K91258-000"}, "running": running,
                         "stored": stored}}}}), ""

    # -- the one that takes time ---------------------------------------------
    def _tcpdump(self, argv: List[str], timeout_s: float) -> Dict[str, object]:
        s = self.station
        iface = argv[argv.index("-i") + 1] if "-i" in argv else ""
        count = int(argv[argv.index("-c") + 1]) if "-c" in argv else 10 ** 9
        if iface != s.iface:
            return _result(1, "", f"tcpdump: {iface}: No such device exists\n"
                                  f"(SIOCGIFHWADDR: No such device)\n")
        with s.lock:
            start = s.now()
            planned = s.frames(start, start + timeout_s)
            # The capture lasts until its count is reached or its deadline, whichever
            # comes first; the NIC says it went promiscuous for exactly that long.
            stops = planned[count - 1].at_mono_s + 0.0005 if len(planned) >= count else None
            end = stops if stops is not None else start + timeout_s
            s.captures.append(Capture(start, end))
            del s.captures[:-50]
        self.sleep(max(0.0, end - s.now()))
        with s.lock:
            frames = s.frames(start, end)[:count]
            text = wire.tcpdump_text(frames, iface, s.wall_offset())
        if stops is not None:
            return _result(0, text, wire.tcpdump_stderr(iface, len(frames)),
                           duration_s=round(end - start, 3))
        return _result(124, text, wire.tcpdump_stderr(iface, None),
                       duration_s=round(timeout_s, 3), timed_out=True)


def _result(rc: int, stdout: str, stderr: str, duration_s: float = 0.0,
            timed_out: bool = False) -> Dict[str, object]:
    return {"rc": rc, "stdout": stdout, "stderr": stderr, "duration_s": duration_s,
            "timed_out": timed_out}


def _stat_line(pid: int, comm: str, state: str, ppid: int, started: float,
               core: int) -> str:
    """``/proc/<pid>/stat``: 52 fields, starttime (22) in USER_HZ, processor (39)."""
    fields = [str(pid), f"({comm})", state, str(ppid), str(pid), str(pid), "0", "-1",
              "4194560", "180", "0", "0", "0", "12", "31", "0", "0", "20", "0", "1", "0",
              str(int(started * 100)), "13459456", "1024", "18446744073709551615",
              "1", "1", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "17",
              str(core), "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0"]
    return " ".join(fields) + "\n"


#: The rest of the simulated station's process table: (pid, ppid, pcpu, rtprio, psr,
#: comm). Ordinary services and a few kernel threads, none of them on the daemons' core
#: at a real-time priority.
_BACKGROUND: Tuple[Tuple[int, int, float, str, str, str], ...] = (
    (1, 0, 0.0, "-", "0", "systemd"),
    (2, 0, 0.0, "-", "1", "kthreadd"),
    (19, 2, 0.0, "99", "2", "migration/2"),
    (24, 2, 0.0, "-", "2", "ksoftirqd/2"),
    (612, 1, 0.0, "-", "4", "systemd-journal"),
    (812, 1, 0.0, "-", "1", "sshd"),
    (921, 1, 0.3, "-", "4", "dockerd"),
    (1405, 1, 0.1, "-", "5", "containerd"),
    (1733, 1, 0.0, "-", "7", "cron"),
)

#: The kernel's boot, as far as this station's port is concerned. Stamps in seconds since
#: boot, the clock the daemons stamp their lines with.
_BOOT_DMESG: Tuple[Tuple[float, str], ...] = (
    (0.000000, "Linux version {kernel} (simulated station for the PTP Sync RCA demo)"),
    (0.000000, "Command line: BOOT_IMAGE=/vmlinuz-{kernel} root=/dev/sda2 ro "
               "isolcpus=2-3 nohz_full=2-3"),
    (2.418311, "ice: Intel(R) Ethernet Connection E800 Series Linux Driver"),
    (2.418316, "ice: Copyright (c) 2018, Intel Corporation."),
    (3.102944, "ice {pci}: The DDP package was successfully loaded: ICE OS Default "
               "Package version 1.3.36.0"),
    (3.311871, "ice {pci}: PTP init successful"),
    (3.402117, "ice {pci}: DCB is enabled in the hardware, max number of TCs supported "
               "on this port are 8"),
    (3.915502, "ice {pci} {iface}: renamed from eth0"),
    (11.204438, "ice {pci} {iface}: NIC Link is up 25 Gbps Full Duplex, Requested FEC: "
                "RS-FEC, Negotiated FEC: RS-FEC, Autoneg Advertised: Off, Autoneg "
                "Negotiated: False, Flow Control: None"),
)
