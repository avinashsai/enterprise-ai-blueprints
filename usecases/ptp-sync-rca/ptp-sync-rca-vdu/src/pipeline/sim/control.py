# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The lab's fault trigger, when the station is the simulator.

The same surface as ``lab.Injector`` — ``catalogue``, ``status``, ``refresh``, ``due``,
``inject``, ``revert`` — so the page, its routes and its beats are the ones a real station
gets, plus the two presses only a simulated station has: start its daemons, stop them.
What it drives is ``sim.server`` over HTTP (through the SMO tunnel's ``-L``), which is why
it needs no ssh key, no menu and no dead-man: nothing it can press reaches a real station.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

from .. import flow
from ..lab import FAULT_POLL_S, Run
from ..perturb import STATION

#: How often the simulator's state is re-read. Cheap, unlike a real station's marker over
#: ssh, so the badge keeps up with a press.
POLL_S = 2.0


class SimInjector:
    """Presses for a simulated station, with a beat on the lab's lane for each."""

    simulated = True

    def __init__(self, log: flow.FlowLog, url: str,
                 say: Callable[[str], None] = print) -> None:
        self.log = log
        self.url = url.rstrip("/")
        self.enabled = True
        self.say = say
        self._lock = threading.Lock()
        self._run: Optional[Run] = None
        self._last: Optional[Run] = None
        self._sim: Dict[str, Any] = {}
        self._fault: Dict[str, Any] = {"watching": True, "known": False}
        self._fault_at = 0.0
        self.refresh()

    # -- what a browser may ask for ----------------------------------------
    def catalogue(self) -> Dict[str, Any]:
        sim = self._sim or {}
        station = sim.get("station") or "the simulated station"
        return {
            "enabled": True, "why_disabled": "",
            "simulated": True,
            "station": f"{station} (SIMULATED)",
            "script": "pipeline.sim",
            "marker": "the simulator's own fault state",
            "deadman_s": 0, "wire_note": "",
            "families": [{"code": STATION, "title": "on the simulated station",
                          "what": "reconfigures the simulated daemons the pipeline reads; "
                                  "the grandmaster on its wire is simulated too"}],
            "cases": sim.get("cases") or [],
            "risks": {},
        }

    def status(self) -> Dict[str, Any]:
        out = dict(self._fault)
        out["enabled"] = True
        out["simulated"] = True
        out["sim"] = {k: self._sim.get(k) for k in
                      ("running", "phase", "started_s_ago", "fault", "fault_s_ago",
                       "station", "history", "ptp4l", "phc2sys")} if self._sim else {}
        out["busy"] = self._run is not None
        current = self._run or self._last
        out["run"] = current.as_json() if current else None
        return out

    def refresh(self) -> Dict[str, Any]:
        try:
            sim = self._get("/status")
            self._sim = sim
            fault = str(sim.get("fault") or "")
            self._fault = {"watching": True, "known": True, "active": bool(fault),
                           "marker": (f"{fault} since {sim.get('fault_s_ago')} s"
                                      if fault else ""),
                           "read_wall_s": round(time.time(), 3)}
        except (OSError, ValueError) as exc:
            self._fault = {"watching": True, "known": False,
                           "why": f"the simulator does not answer at {self.url}: "
                                  f"{exc}"[:200],
                           "read_wall_s": round(time.time(), 3)}
        self._fault_at = time.monotonic()
        return self._fault

    def due(self) -> bool:
        return (time.monotonic() - self._fault_at) >= min(POLL_S, FAULT_POLL_S)

    # -- pressing it -------------------------------------------------------
    def inject(self, slug: str) -> Tuple[int, Dict[str, Any]]:
        return self._press("inject", slug, f"inject {slug}", {"case": slug})

    def revert(self) -> Tuple[int, Dict[str, Any]]:
        return self._press("revert", "revert", "revert", {})

    def start_station(self) -> Tuple[int, Dict[str, Any]]:
        return self._press("start", "sim start", "start the simulated daemons", {})

    def stop_station(self) -> Tuple[int, Dict[str, Any]]:
        return self._press("stop", "sim stop", "stop the simulated daemons", {})

    def _press(self, action: str, label: str, what: str,
               body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if self._run is not None:
                return 409, {"error": f"already pressing: {self._run.what}"}
            run = Run(what=what, case=body.get("case", ""),
                      started_wall_s=round(time.time(), 3))
            self._run = run
        status, payload = 0, {}
        with flow.span(self.log, flow.FAULT, label,
                       detail={"station": self._sim.get("station", ""), "simulated": True,
                               **({"case": body["case"]} if body.get("case") else {})}
                       ) as beat:
            try:
                status, payload = self._post(f"/control/{action}", body)
                run.rc = 0 if status < 400 else status
                run.accepted = status < 400
                run.judged_by = "the simulator's own state"
                run.lines = [str(payload.get("said") or payload.get("error") or "")]
                if not run.accepted:
                    run.error = f"refused: {payload.get('error') or status}"
                if beat is not None:
                    beat.done(flow.OK if run.accepted else flow.ERROR,
                              lines=run.lines, judged_by=run.judged_by)
            except (OSError, ValueError) as exc:
                status = 502
                run.error = f"the simulator does not answer: {exc}"[:300]
                payload = {"error": run.error}
                if beat is not None:
                    beat.done(flow.ERROR, error=run.error)
        run.ended_wall_s = round(time.time(), 3)
        if isinstance(payload.get("status"), dict):
            self._sim = payload["status"]
        self.refresh()
        with self._lock:
            self._last, self._run = run, None
        self.say(f"[lab] {what} on the simulated station: "
                 + ("accepted" if run.accepted else run.error))
        out = {"accepted": bool(run.accepted), "run": run.as_json()}
        if not run.accepted:
            out["error"] = run.error
        return (status if status >= 400 else 200), out

    # -- the wire -----------------------------------------------------------
    def _get(self, route: str) -> Dict[str, Any]:
        with _opener().open(self.url + route, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, route: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(self.url + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with _opener().open(req, timeout=10.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))
