# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The simulator as a process: ``python -m pipeline sim``.

One socket, on loopback, two audiences.

*The tool server* (``sim.host.SimHost``) asks ``POST /exec`` and ``GET /read`` for what
the station's commands and files say. These change nothing.

*The lab* (``sim.control.SimInjector``, through the SMO tunnel's ``-L``) asks
``GET /status`` and presses ``POST /control/{start,stop,inject,revert}``. These change the
simulated station and nothing else: there is no real station behind this process to
break, which is why they need neither a dead-man nor ssh — but they are still the only
routes in this package that change anything, and they say so in every answer.

``GET /health`` is for the script that starts it.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .render import Renderer
from .station import SimStation

DEFAULT_PORT = 8085

#: The largest request body anything here needs: an argument list.
MAX_BODY_BYTES = 64 * 1024


def make_handler(station: SimStation, renderer: Renderer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "np-sim/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:                             # noqa: N802
            url = urlparse(self.path)
            if url.path == "/health":
                return self._json(200, {"ok": True, "role": "sim", "simulated": True,
                                        "station": station.profile.station,
                                        "running": station.running})
            if url.path == "/status":
                return self._json(200, station.status())
            if url.path == "/read":
                path = (parse_qs(url.query).get("path") or [""])[0]
                text = renderer.read(path)
                return self._json(200, {"found": text is not None, "text": text or ""})
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:                            # noqa: N802
            route = urlparse(self.path).path
            body = self._body()
            if body is None:
                return
            if route == "/exec":
                argv = body.get("argv")
                if not isinstance(argv, list) or not argv:
                    return self._json(400, {"error": "exec needs an argv list"})
                try:
                    timeout = float(body.get("timeout_s") or 10.0)
                except (TypeError, ValueError):
                    timeout = 10.0
                return self._json(200, renderer.run(argv, min(timeout, 120.0)))
            if route.startswith("/control/"):
                status, payload = control(station, route[len("/control/"):], body)
                return self._json(status, payload)
            self._json(404, {"error": "not found"})

        def _body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self.close_connection = True
                self._json(400, {"error": "bad Content-Length"})
                return None
            raw = self.rfile.read(length) if length else b""
            try:
                parsed = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._json(400, {"error": f"bad JSON: {exc}"})
                return None
            return parsed if isinstance(parsed, dict) else {}

        def _json(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def control(station: SimStation, action: str,
            body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """One press, and the station's state after it."""
    if action == "start":
        ok, said = station.start()
        status = 200 if ok else 409
    elif action == "stop":
        ok, said = station.stop()
        status = 200 if ok else 409
    elif action == "inject":
        status, said = station.inject(str(body.get("case") or ""))
    elif action == "revert":
        status, said = station.revert()
    else:
        return 404, {"error": f"no control named {action!r}"}
    payload: Dict[str, Any] = {"said": said, "status": station.status(),
                               "simulated": True}
    if status >= 400:
        payload["error"] = said
    return status, payload


def serve(station: SimStation, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          log=print) -> None:
    renderer = Renderer(station)
    server = ThreadingHTTPServer((host, port), make_handler(station, renderer))
    server.daemon_threads = True
    station.start_clock()
    log(f"[sim] simulated station {station.profile.station} on http://{host}:{port}; "
        f"logs in {station.out_dir}; its daemons start when the lab (or POST "
        f"/control/start) says so")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("\n[sim] stopped")
    finally:
        station.stop_clock()
        server.server_close()


def start(station: SimStation, host: str = "127.0.0.1",
          port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Serve on a daemon thread, for a caller that owns the process."""
    server = ThreadingHTTPServer((host, port), make_handler(station, Renderer(station)))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="sim", daemon=True).start()
    station.start_clock()
    return server
