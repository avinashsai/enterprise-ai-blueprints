# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The one HTTP primitive of the driver (plain HTTP to the slots, no proxy).

request(method, url, deadline, body=None, headers=None, on_line=None) enforces an ABSOLUTE time.monotonic()
deadline over every stage: connect, send, response headers, the whole body or stream, and an error body.
  * The whole exchange, connection setup included, runs in ONE worker thread that request() always joins.
  * Nothing is sent once the deadline has passed: the worker checks the deadline again (and the caller's cancel flag)
    under a lock after the connection is set up and immediately before sending; a late connection is closed unsent.
  * At the deadline the caller sets the cancel flag and shuts the socket down (the one captured at connect:
    http.client drops conn.sock for a close delimited response), which aborts the worker's blocked read, then joins
    the worker. Connection setup is bounded by the socket timeout (<= the time left) and the resolver's own
    timeout, so the join is bounded too; a worker that does not stop raises WorkerNotStopped (never a silent leak).
  * Every obtained response and its socket are closed in the worker's finally block, on success, on an error and
    when on_line raises: when request() returns, its request work is over and the connection is closed.
  * A result that arrives after the deadline is a timeout, never a success.
  * The deadline stops new exchange work and bounds response processing; it is NOT the exact return time: retiring a
    connection still in setup can add up to JOIN_AFTER_ABORT (35 s) of cleanup. The caller counts that time.
    WorkerNotStopped (a worker that outlasts the cleanup allowance) is FATAL to the owning job: the slot's lease
    stays quarantined and no COMPLETE marker is written. It derives from BaseException, so no adapter's
    "except Exception" can turn it into a recoverable infra record; it is never a timeout.
  * on_line(bytes) receives a 200 response line by line (SSE); an exception raised by it stops the request and
    propagates unchanged (after the cleanup). A stream silent for SOCKET_TIMEOUT is an "io" error; a plain
    response may take until the deadline (a nonstreaming API answers only when its turn is over).
Every expected network / protocol failure is a TransportError:
  kind "timeout"  the deadline passed (status None);
  kind "http"     a status >= 400; status kept, body = the error body or b"" if it could not be read;
  kind "io"       connection refused / reset, a truncated body (IncompleteRead), a protocol error.
Other exceptions (programming errors) are not caught."""
import http.client
import json
import socket
import threading
import time
from urllib.parse import urlsplit

SOCKET_TIMEOUT = 30.0          # connection setup, and each read of a stream (on_line); never longer than the
                               # time left. A plain (nonstreaming) response is bounded by the deadline only.
JOIN_AFTER_ABORT = SOCKET_TIMEOUT + 5.0   # a worker still in connection setup finishes it first


class WorkerNotStopped(BaseException):
    """A cancelled request worker did not stop: fatal to the job (see the module docstring)."""


class TransportError(Exception):
    def __init__(self, kind, status, detail, body=b""):
        super().__init__(f"{kind}{'' if status is None else ' ' + str(status)}: {str(detail)[:300]}")
        self.kind, self.status, self.detail, self.body = kind, status, detail, body


def _shutdown(sock):
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def request(method, url, deadline, body=None, headers=None, on_line=None):
    """-> the response body (bytes; b"" when on_line consumed a stream). Raises TransportError."""
    if deadline - time.monotonic() <= 0:
        raise TransportError("timeout", None, f"deadline passed before {method} {url}")
    u = urlsplit(url)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    data = None if body is None else json.dumps(body).encode()
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    lock = threading.Lock()
    st = {"cancelled": False, "sock": None, "sent": False}
    box = {}

    def run():
        conn = resp = None
        abnormal = True
        try:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=min(left, SOCKET_TIMEOUT))
            conn.connect()
            with lock:                          # the last point before anything is sent
                st["sock"] = conn.sock
                if st["cancelled"] or time.monotonic() >= deadline:
                    return
                st["sent"] = True
            if on_line is None:                 # a plain response may stay silent for the whole call (a
                conn.sock.settimeout(max(0.001, deadline - time.monotonic()))   # nonstreaming agent turn)
            conn.request(method, path, body=data, headers=hdrs)
            resp = conn.getresponse()
            if resp.status >= 400:
                try:
                    err = resp.read()
                except (OSError, http.client.HTTPException):
                    err = b""
                box["value"] = (resp.status, err)
            elif on_line is not None:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    on_line(line)
                box["value"] = (resp.status, b"")
            else:
                box["value"] = (resp.status, resp.read())
            box["t"] = time.monotonic()
            abnormal = False
        except BaseException as e:  # noqa: BLE001  # handed to the caller below
            box["error"] = e
        finally:
            if abnormal:
                _shutdown(st["sock"])
            if resp is not None:
                resp.close()
            if conn is not None:
                conn.close()

    th = threading.Thread(target=run, name=f"transport {method} {path}", daemon=True)
    th.start()
    th.join(max(0.0, deadline - time.monotonic()))
    timed_out = th.is_alive()
    if timed_out:
        with lock:
            st["cancelled"] = True
            sock = st["sock"]
        _shutdown(sock)
        th.join(JOIN_AFTER_ABORT)
        if th.is_alive():
            raise WorkerNotStopped(f"request worker {method} {url} did not stop after it was cancelled")
    late = "value" in box and box["t"] > deadline
    if timed_out or late or not (box or st["sent"]):
        raise TransportError("timeout", None, f"{method} {url}: deadline passed"
                             + ("" if st["sent"] else " (nothing sent)"))
    if "error" in box:
        e = box["error"]
        if isinstance(e, socket.timeout):
            raise TransportError("timeout" if time.monotonic() >= deadline else "io", None,
                                 f"{method} {url}: socket timeout") from e
        if isinstance(e, (OSError, http.client.HTTPException)):
            raise TransportError("io", None, f"{method} {url}: {type(e).__name__}: {e}") from e
        raise e                                   # on_line's own exception, or a programming error
    status, payload = box["value"]
    if status >= 400:
        raise TransportError("http", status, payload[:300], payload)
    return payload


def request_json(method, url, deadline, body=None, headers=None):
    """request() + JSON decode; a non JSON body is TransportError("io")."""
    raw = request(method, url, deadline, body, headers)
    try:
        return json.loads(raw)
    except ValueError as e:
        raise TransportError("io", None, f"{method} {url}: not JSON: {raw[:100]!r}") from e
