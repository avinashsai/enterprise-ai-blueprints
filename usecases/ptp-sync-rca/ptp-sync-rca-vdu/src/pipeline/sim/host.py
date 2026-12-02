# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The ``Host`` the evidence tools are given on a simulated station.

Two of them, one behaviour. ``RendererHost`` answers in this process, from a
``sim.render.Renderer`` — for a run where the station and the tools share a process.
``SimHost`` asks the simulator's own process over HTTP (``sim.server``), which is how the
deployed tool server reaches it: the simulator holds the one state, and every container
that reads it reads the same one.

What stays local is what a real host keeps locally: the output cap (``host._cap``, with
the caller's line filter), the tools' remembered state (``LocalHost``'s directory), the
clock and the waits. The clock is this box's, because the simulator runs on this box and
stamps its daemons' lines with it.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Optional, Sequence

from .. import clock
from ..evidence.host import CommandResult, LineFilter, LocalHost, _cap


class _Stateful:
    """The parts of a host that are this box's: state, clock, waits."""

    def __init__(self, state_dir: Optional[str] = None) -> None:
        self._local = LocalHost(state_dir=state_dir)

    def uptime_s(self) -> float:
        return clock.uptime_s() or 0.0

    def state_read(self, name: str) -> Optional[str]:
        return self._local.state_read(name)

    def state_write(self, name: str, text: str) -> bool:
        return self._local.state_write(name, text)

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))

    @staticmethod
    def _result(argv: Sequence[str], answer: Dict[str, object],
                keep: Optional[LineFilter]) -> CommandResult:
        out, cut, tail = _cap(str(answer.get("stdout") or ""), argv, keep)
        return CommandResult(list(argv), int(answer.get("rc", 1)), out,
                             str(answer.get("stderr") or "")[:4096],
                             float(answer.get("duration_s") or 0.0),
                             timed_out=bool(answer.get("timed_out")),
                             truncated_bytes=cut, kept_tail=tail)


class RendererHost(_Stateful):
    """The simulated station, in this process."""

    def __init__(self, renderer, state_dir: Optional[str] = None) -> None:
        super().__init__(state_dir)
        self.renderer = renderer

    def run(self, argv: Sequence[str], timeout_s: float,
            keep: Optional[LineFilter] = None) -> CommandResult:
        return self._result(argv, self.renderer.run(argv, timeout_s), keep)

    def read(self, path: str) -> Optional[str]:
        return self.renderer.read(path)


class SimHost(_Stateful):
    """The simulated station, in the simulator's process, reached on its loopback port.

    A simulator that does not answer is a station whose commands failed, said in the
    result like any other failure — never an exception and never an empty success.
    """

    def __init__(self, url: str, state_dir: Optional[str] = None) -> None:
        super().__init__(state_dir)
        self.url = url.rstrip("/")

    def run(self, argv: Sequence[str], timeout_s: float,
            keep: Optional[LineFilter] = None) -> CommandResult:
        started = time.monotonic()
        try:
            answer = self._post("/exec", {"argv": list(argv), "timeout_s": timeout_s},
                                timeout_s + 10.0)
        except (OSError, ValueError) as exc:
            return CommandResult(list(argv), 127, "",
                                 f"the simulated station did not answer: {exc}",
                                 round(time.monotonic() - started, 3))
        return self._result(argv, answer, keep)

    def read(self, path: str) -> Optional[str]:
        try:
            answer = self._get("/read?" + urllib.parse.urlencode({"path": path}))
        except (OSError, ValueError):
            return None
        return answer.get("text") if answer.get("found") else None

    def _get(self, route: str) -> Dict[str, object]:
        with _opener().open(self.url + route, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, route: str, body: Dict[str, object], timeout: float) -> Dict[str, object]:
        req = urllib.request.Request(self.url + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with _opener().open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return json.loads(exc.read().decode("utf-8") or "{}")


def _opener() -> urllib.request.OpenerDirector:
    """No proxy, whatever the environment says: the simulator is on this box."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))
