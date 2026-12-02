# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The station's DPLLs as a log: ``pipeline dpll-feed``.

The detector reads the daemons' logs and nothing else, and a DPLL that loses its input
under a servo still in budget changes no line any daemon writes (m13, 2026-10-23). So this
process writes the lines: one per change of a DPLL's lock status, or of a pin's state,
priority or direction towards a DPLL, stamped on the monotonic clock the daemons stamp
theirs with, into a file the station's log feed merges with theirs. The format is the one
``detect.dpll_state`` reads.

Two sources, because neither is enough alone:

* ``dpll monitor`` — the kernel's own change notifications, which cost the board nothing.
  On a healthy GNRd it reports about one ``PIN_CHANGE`` a second, every one of them a
  phase-offset move on the input being followed; those are dropped here, and only the
  settings and lock states that can change what the DPLL follows get a line.
* a snapshot every ``SNAPSHOT_S`` (``dpll -j device show`` / ``pin show``): the first
  state, a resync after the monitor was restarted, and a heartbeat — a feed that is
  normally silent must still prove it is alive, or its silence reads as health.

Read-only: it subscribes and lists, it never sets anything. The snapshot needs
CAP_NET_ADMIN (without it the kernel answers an empty listing), the monitor does not.
"""
from __future__ import annotations

import json
import re
import select
import subprocess
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SNAPSHOT_S = 60.0
RESTART_S = 5.0

_HEADER = re.compile(r"^\[(?P<kind>[A-Z_]+)\]\s+(?P<what>device|pin) id (?P<id>\d+):")
_KEY = re.compile(r"^\s{2}(?P<key>[a-z-]+):\s*(?P<value>.*)$")
_PARENT = re.compile(r"^\s{4}id (?P<id>\d+)\s+(?P<rest>.*)$")


def now_mono() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC)


class DpllFeed:
    """State and the lines that say how it changed. ``write`` takes one line."""

    def __init__(self, write: Callable[[str], None], clock_ids: Sequence[str] = (),
                 clock: Callable[[], float] = now_mono) -> None:
        self.write = write
        self.clock_ids = {str(c) for c in clock_ids}
        self.clock = clock
        self.devices: Dict[str, Dict[str, str]] = {}
        #: (pin id, device id) -> {"state", "prio", "direction"}
        self.parents: Dict[Tuple[str, str], Dict[str, str]] = {}
        self.labels: Dict[str, str] = {}

    # -- what a line says ----------------------------------------------------
    def _emit(self, body: str) -> None:
        self.write(f"dpll[{self.clock():.3f}]: {body}")

    def _mine(self, clock_id: str) -> bool:
        return not self.clock_ids or str(clock_id) in self.clock_ids

    def device(self, dev_id: str, attrs: Mapping[str, str]) -> None:
        clock_id = str(attrs.get("clock-id", ""))
        if not self._mine(clock_id):
            return
        lock = str(attrs.get("lock-status", "")) or self.devices.get(dev_id, {}).get("lock", "")
        if not lock:
            return
        known = self.devices.get(dev_id)
        entry = {"module": str(attrs.get("module-name", known.get("module", "?")
                                         if known else "?")),
                 "type": str(attrs.get("type", known.get("type", "?") if known else "?")),
                 "clock": clock_id or (known or {}).get("clock", ""), "lock": lock}
        if known is None or known["lock"] != lock:
            arrow = f"{known['lock']} -> " if known else ""
            self._emit(f"device {dev_id} {entry['module']} {entry['type']} clock-id "
                       f"{entry['clock']} lock-status {arrow}{lock}")
        self.devices[dev_id] = entry

    def pin(self, pin_id: str, attrs: Mapping[str, str],
            parents: Iterable[Mapping[str, str]]) -> None:
        if not self._mine(str(attrs.get("clock-id", ""))):
            return
        label = str(attrs.get("board-label") or attrs.get("package-label")
                    or self.labels.get(pin_id) or f"pin{pin_id}").replace(" ", "_")
        self.labels[pin_id] = label
        for parent in parents:
            dev = str(parent.get("id", parent.get("parent-id", "")))
            if not dev:
                continue
            key = (pin_id, dev)
            known = self.parents.get(key)
            # Inputs only: what a DPLL follows is the question, and its outputs are in the
            # pin table dpll_pin_config reads when a change asks for it. But only on first
            # sight: an input this feed tracks that turns into an output is a
            # reconfiguration of what the DPLL can follow, and its line is written below.
            if known is None and parent.get("direction", "input") != "input":
                continue
            now = {k: str(parent[k]) for k in ("state", "prio", "direction") if k in parent}
            for name in ("state", "prio", "direction"):
                if name not in now:
                    continue
                was = (known or {}).get(name)
                if was is None and name != "state":
                    continue              # first sight: only the state is worth a line
                if was is None and now[name] != "connected":
                    continue              # an input not followed needs no first line
                if was != now[name]:
                    arrow = f"{was} -> " if was is not None else ""
                    self._emit(f"pin {pin_id} {label} device {dev} {name} "
                               f"{arrow}{now[name]}")
            if now.get("direction", "input") != "input":
                # No longer an input: its line is written, and its later changes are an
                # output's. If it turns back into an input, it is first seen again.
                self.parents.pop(key, None)
                continue
            self.parents[key] = {**(known or {}), **now}

    # -- the two sources ------------------------------------------------------
    def snapshot(self, devices: Optional[List[dict]], pins: Optional[List[dict]],
                 log: Callable[[str], None] = print) -> bool:
        """One read of both tables, and the heartbeat when it saw what it should.

        ``None`` for a table is a read that failed (the command did not run, or exited
        non-zero, or printed no JSON). Then no heartbeat is written, and neither is one
        when a DPLL the profile names is missing from the listing (an empty listing is
        what the kernel answers without CAP_NET_ADMIN). A heartbeat says the clock tree is
        watched; without it the detector's DPLL_FEED_SILENT abstention says it is not,
        rather than the last states it saw standing in for current ones.
        """
        if devices is None or pins is None:
            log("[dpll-feed] the snapshot failed: no heartbeat until a read works")
            return False
        for dev in devices:
            self.device(str(dev.get("id")), {k: str(v) for k, v in dev.items()
                                             if not isinstance(v, (list, dict))})
        for pin in pins:
            self.pin(str(pin.get("id")), {k: str(v) for k, v in pin.items()
                                          if not isinstance(v, (list, dict))},
                     [{"id": str(p.get("parent-id")), **{k: str(v) for k, v in p.items()}}
                      for p in pin.get("parent-device") or ()])
        mine = [d for d in devices if self._mine(str(d.get("clock-id", "")))]
        missing = sorted(self.clock_ids - {str(d.get("clock-id", "")) for d in mine})
        if missing:
            log(f"[dpll-feed] the profile's DPLL clock-id(s) {', '.join(missing)} are not "
                f"in the listing: no heartbeat until they are")
            return False
        self._emit(f"heartbeat {len(mine)} devices {len(pins)} pins")
        return True

    def block(self, kind: str, what: str, obj_id: str, lines: Sequence[str]) -> None:
        """One ``dpll monitor`` block, already split into its lines."""
        if kind.endswith("DELETE"):
            return
        attrs: Dict[str, str] = {}
        parents: List[Dict[str, str]] = []
        in_parents = False
        for line in lines:
            key = _KEY.match(line)
            if key:
                in_parents = key["key"] == "parent-device"
                attrs[key["key"]] = key["value"].split(" ")[0] if key["key"] in (
                    "frequency", "esync-frequency") else key["value"]
                continue
            parent = _PARENT.match(line) if in_parents else None
            if parent:
                words = parent["rest"].split()
                fields = dict(zip(words[0::2], words[1::2]))
                parents.append({"id": parent["id"], **fields})
        if what == "device":
            self.device(obj_id, attrs)
        else:
            self.pin(obj_id, attrs, parents)


def _json_list(text: Optional[str], key: str) -> Optional[List[dict]]:
    """The listing under ``key``, or None when there is no readable one."""
    if text is None:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    listed = data.get(key, [])
    if not isinstance(listed, list):
        return None
    return [x for x in listed if isinstance(x, dict)]


def _read(argv: Sequence[str]) -> Optional[str]:
    """stdout of a command that worked, or None."""
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True,  # nosec B603 - fixed argv, no shell
                              timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def run(out_path: str, clock_ids: Sequence[str] = (), dpll: str = "dpll",
        snapshot_s: float = SNAPSHOT_S, log=print) -> None:
    """Forever: the monitor's changes and a snapshot every ``snapshot_s``, into a file."""
    with open(out_path, "a", encoding="utf-8", buffering=1) as fh:
        feed = DpllFeed(lambda line: fh.write(line + "\n"), clock_ids)

        def snap() -> None:
            feed.snapshot(_json_list(_read([dpll, "-j", "device", "show"]), "device"),
                          _json_list(_read([dpll, "-j", "pin", "show"]), "pin"), log=log)

        snap()
        next_snap = time.monotonic() + snapshot_s
        while True:
            try:
                proc = subprocess.Popen(["stdbuf", "-oL", dpll, "monitor"],  # nosec B607 - stdbuf from the image's PATH
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
            except OSError as exc:
                log(f"[dpll-feed] cannot start the monitor: {exc}; snapshots only")
                proc = None
            header: Optional[Tuple[str, str, str]] = None
            body: List[str] = []
            while proc is not None and proc.poll() is None:
                ready, _, _ = select.select([proc.stdout], [], [],
                                            max(0.1, next_snap - time.monotonic()))
                if ready:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    found = _HEADER.match(line)
                    if found:
                        if header is not None:
                            feed.block(*header, body)
                        header, body = (found["kind"], found["what"], found["id"]), []
                    elif header is not None:
                        body.append(line.rstrip("\n"))
                if header is not None and not ready:
                    feed.block(*header, body)     # a quiet moment ends the block
                    header, body = None, []
                if time.monotonic() >= next_snap:
                    if header is not None:
                        feed.block(*header, body)
                        header, body = None, []
                    snap()
                    next_snap = time.monotonic() + snapshot_s
            log(f"[dpll-feed] the monitor ended; restarting in {RESTART_S:g} s")
            time.sleep(RESTART_S)
            snap()
            next_snap = time.monotonic() + snapshot_s
