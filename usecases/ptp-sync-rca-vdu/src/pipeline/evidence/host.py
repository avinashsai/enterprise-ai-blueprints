# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The only module in this pipeline that starts a process.

Everything above it — tools, planner, agent — asks a ``Host``. That is what makes the
two claims this stage rests on checkable by reading one file: nothing runs through a
shell, and nothing runs without a deadline.

*No shell.* Commands are argument lists. There is no string to interpolate, so there
is no place for a quoted value to become a second command, and an argument that
arrives from a model is data no matter what it contains.

*A deadline always.* A read-only command that hangs (a capture on a silent link, a
sysfs read behind a wedged driver) is a stalled pipeline, and a stalled pipeline is
indistinguishable from a healthy station.

``FixtureHost`` exists because this pipeline was written while the station it targets
was unreachable. It answers from files, and it answers "missing" honestly with a
non-zero status rather than an empty string, so a fixture gap surfaces as an ERROR in
the record instead of as an absence somebody reads as health.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Protocol, Sequence

from .. import clock

#: Output cap per command. Anything above this is truncated at the source; a tool that
#: needs more than 256 KiB to summarise something is asking the wrong question.
MAX_OUTPUT_BYTES = 256 * 1024

#: A state entry is a plain file name: never a path a caller could aim elsewhere.
_STATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")

#: Programs whose output is a log in time order, oldest first. For these the cap keeps the
#: END: a station up for a week has a kernel ring buffer of a megabyte or more, the incident
#: being asked about is in its last minutes, and a cap that kept the head returned the boot
#: messages and never the window.
CHRONOLOGICAL = frozenset({"dmesg", "journalctl"})

#: Which lines of an over-long output to keep, asked once per line in order. Only consulted
#: when the output would not fit, so a small log still reaches the store whole.
LineFilter = Callable[[str], bool]


@dataclass(frozen=True)
class CommandResult:
    argv: Sequence[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    truncated_bytes: int = 0
    #: Which end the cap kept when ``truncated_bytes`` is non-zero: the start for most
    #: commands, the end for the ones in ``CHRONOLOGICAL``.
    kept_tail: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class Host(Protocol):
    def run(self, argv: Sequence[str], timeout_s: float,
            keep: Optional[LineFilter] = None) -> CommandResult:
        """Run once, with a deadline; output over the cap is cut, and says so.

        ``keep`` is how a caller that knows which lines it wants (the kernel read knows its
        window) gets those rather than whichever end of the output survives the cap.
        """

    def read(self, path: str) -> Optional[str]:
        """File contents, or ``None`` when it does not exist.

        ``None`` and ``""`` are different answers: a sysfs attribute that is absent
        means the feature is not there, and one that is empty means it is there and
        says nothing. Collapsing them loses the only fact worth having.
        """

    def uptime_s(self) -> float:
        """Seconds since THIS station booted: the clock every stamp in a record uses.

        Asked of the host rather than read from ``/proc`` by whoever needs it, because
        the station being measured is not always the machine doing the measuring. A
        fixture-backed run that stamps its tool results with the local box's uptime puts
        every measurement on a boot the record knows nothing about, and the report then
        says — correctly, and uselessly — that all of its own evidence is on another
        clock.
        """

    def state_read(self, name: str) -> Optional[str]:
        """A tool's own remembered state on this station, or ``None`` when there is none.

        The one thing a read-only tool may keep: what this station looked like when it was
        healthy (``wire_ptp_capture``'s baseline), so that a capture taken during an
        incident has something to be compared with. Never configuration, never the
        station's own files — a directory of the tool server's, named on its command line.
        """

    def state_write(self, name: str, text: str) -> bool:
        """Remember ``text`` under ``name``; False when this host keeps no state."""

    def sleep(self, seconds: float) -> None:
        """Wait, for a tool that measures a counter twice.

        Here rather than ``time.sleep`` for the same reason a capture's duration is a
        command argument: whether waiting can change the answer is a property of the
        station, not of the tool. On a real box a rate is the difference between two
        reads and the wait is the measurement; against files there is nothing for the
        wait to change, and a suite that pays for it once per tool call pays for
        nothing.
        """


class LocalHost:
    """This machine, for real."""

    def __init__(self, env: Optional[Dict[str, str]] = None,
                 state_dir: Optional[str] = None) -> None:
        #: Where the tools remember a healthy station (see ``Host.state_read``); ``None``
        #: keeps nothing, and a tool that would compare with the past says it has none.
        self.state_dir = state_dir
        # A fixed, minimal environment: inherited locale settings change how the tools
        # this stage parses format their numbers, which would make a parser that works
        # on one station wrong on another.
        #
        # SYSTEMD_NSS_DYNAMIC_BYPASS keeps a user or group lookup from asking systemd
        # itself. With ``systemd`` in nsswitch.conf, every lookup ends at PID 1, which
        # serves the dynamic users, and while PID 1 is busy the lookup waits. tcpdump makes
        # one before it prints anything, when it drops root to its own user. On the station,
        # the m07 revert (``timedatectl set-ntp false``) made systemd reload for 39 s, and
        # both captures in that window printed nothing, not even that they were
        # listening. Each read as a port with no PTP on it, beside a ptp4l logging a master
        # offset every second. strace there shows the one connect to PID 1's socket, and
        # shows it gone with this variable set. Dynamic users are service accounts that
        # none of these commands asks about.
        self.env = {"LC_ALL": "C", "LANG": "C", "SYSTEMD_NSS_DYNAMIC_BYPASS": "1",
                    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin", **(env or {})}

    def run(self, argv: Sequence[str], timeout_s: float,
            keep: Optional[LineFilter] = None) -> CommandResult:
        started = time.monotonic()
        try:
            proc = subprocess.run(list(argv), capture_output=True, timeout=timeout_s,
                                  env=self.env, shell=False, check=False)
        except subprocess.TimeoutExpired as exc:
            # Capped like any other answer: a command that hung after printing a megabyte
            # has still printed a megabyte, and the deadline is not a licence to ship it.
            out, cut, tail = _cap(_text(exc.stdout), argv, keep)
            return CommandResult(argv, 124, out, _text(exc.stderr)[:4096],
                                 round(time.monotonic() - started, 3), timed_out=True,
                                 truncated_bytes=cut, kept_tail=tail)
        except (FileNotFoundError, PermissionError, OSError) as exc:
            return CommandResult(argv, 127, "", str(exc),
                                 round(time.monotonic() - started, 3))
        out, cut, tail = _cap(_text(proc.stdout), argv, keep)
        return CommandResult(argv, proc.returncode, out, _text(proc.stderr)[:4096],
                             round(time.monotonic() - started, 3),
                             truncated_bytes=cut, kept_tail=tail)

    def read(self, path: str) -> Optional[str]:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                return fh.read(MAX_OUTPUT_BYTES)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return None
        except OSError:
            return None

    def uptime_s(self) -> float:
        return clock.uptime_s() or 0.0

    def state_read(self, name: str) -> Optional[str]:
        if not self.state_dir or not _STATE_NAME.fullmatch(name):
            return None
        return self.read(os.path.join(self.state_dir, name))

    def state_write(self, name: str, text: str) -> bool:
        if not self.state_dir or not _STATE_NAME.fullmatch(name):
            return False
        try:
            os.makedirs(self.state_dir, exist_ok=True)
            path = os.path.join(self.state_dir, name)
            temp = f"{path}.{os.getpid()}.tmp"
            with open(temp, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(temp, path)              # a reader never sees half a baseline
            return True
        except OSError:
            return False

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))


class FixtureHost:
    """A station made of files, for developing without one.

    The mapping from a command to a file is intentionally crude — the argument list
    joined with underscores — because a clever mapping would hide which fixture
    answered which call, and that is the one thing worth knowing when a fixture-backed
    result turns out to be wrong.
    """

    def __init__(self, root: str, latency_s: float = 0.0) -> None:
        self.root = root
        self.latency_s = latency_s
        self.calls: list = []
        #: How long a real station would have waited inside these tools. Kept rather
        #: than discarded so a test can assert the wait was asked for.
        self.slept_s = 0.0
        #: The tools' remembered state, in memory: a fixture station starts with none.
        self.state: Dict[str, str] = {}

    def run(self, argv: Sequence[str], timeout_s: float,
            keep: Optional[LineFilter] = None) -> CommandResult:
        self.calls.append(list(argv))
        name = self.key(argv)
        path = os.path.join(self.root, f"{name}.txt")
        try:
            with open(path, encoding="utf-8") as fh:
                body = fh.read()
        except FileNotFoundError:
            return CommandResult(argv, 127, "",
                                 f"no fixture for {name} (looked in {self.root})",
                                 self.latency_s)
        if body.startswith("#timeout"):
            return CommandResult(argv, 124, "", "fixture says this call hangs",
                                 timeout_s, timed_out=True)
        if body.startswith("#rc="):
            head, _, rest = body.partition("\n")
            out, cut, tail = _cap(rest, argv, keep)
            return CommandResult(argv, int(head[4:].strip()), out, "",
                                 self.latency_s, truncated_bytes=cut, kept_tail=tail)
        out, cut, tail = _cap(body, argv, keep)
        return CommandResult(argv, 0, out, "", self.latency_s, truncated_bytes=cut,
                             kept_tail=tail)

    def read(self, path: str) -> Optional[str]:
        local = os.path.join(self.root, "files", path.lstrip("/").replace("/", "_"))
        try:
            with open(local, encoding="utf-8") as fh:
                body = fh.read()
        except FileNotFoundError:
            return None
        return self._counting(body) if body.startswith("#counting") else body

    def _counting(self, body: str) -> str:
        """A counter file that moves: ``#counting <step per second>...`` over its values.

        A file reads the same however often it is read, so on its own a fixture cannot
        express a rate — and some measurements ARE one: two reads of a cumulative counter
        with a wait between. The only clock a fixture has is the waits the tools asked for,
        which ``sleep`` counts instead of taking, so each value advances by its step times
        that. A word that is not a number is returned as it is.
        """
        head, _, rest = body.partition("\n")
        steps = head.split()[1:]
        out = []
        for index, word in enumerate(rest.split()):
            try:
                step = float(steps[index]) if index < len(steps) else 0.0
                out.append(str(int(word) + round(step * self.slept_s)))
            except ValueError:
                out.append(word)
        return " ".join(out) + "\n"

    def uptime_s(self) -> float:
        """The fixture's own clock, so a replayed log and its evidence agree.

        Where the fixture does not state one, this machine's uptime is used and the
        mismatch shows up in the report as evidence gathered on another boot — which is
        the truth about such a run, and is better than a plausible number.
        """
        raw = (self.read("/proc/uptime") or "").split()
        try:
            return float(raw[0])
        except (IndexError, ValueError):
            return clock.uptime_s() or 0.0

    def state_read(self, name: str) -> Optional[str]:
        return self.state.get(name)

    def state_write(self, name: str, text: str) -> bool:
        self.state[name] = text
        return True

    def sleep(self, seconds: float) -> None:
        """Not a wait: a file says the same thing however long you look at it.

        A tool that samples a counter twice gets the same number twice here, and reports
        a difference of zero. That zero is a fact about this directory and not about a
        station, which is what the header of this module says about every number in it —
        unless the file says it is ``#counting``, in which case the waits counted here
        are what it counts in.
        """
        self.slept_s += max(0.0, seconds)

    @staticmethod
    def key(argv: Sequence[str]) -> str:
        """A filename from an argument list. Crude, and stable.

        Whitespace inside a single argument becomes an underscore like everything else.
        One tool passes whole management requests as arguments (``GET PARENT_DATA_SET``),
        and a fixture whose name contains spaces is a file nobody can name on a command
        line while working out why it answered. Parentheses are dropped for the same
        reason: a capture filter groups its terms with them, as separate arguments.
        """
        parts = [os.path.basename(str(argv[0]))]
        parts += [str(a).lstrip("-").replace("/", "_").replace(",", "_")
                  .replace("(", "").replace(")", "") for a in argv[1:]]
        return "_".join("_".join(p.split()) for p in parts if p)[:120]


def _text(raw) -> str:
    if raw is None:
        return ""
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)


def _chronological(argv: Sequence[str]) -> bool:
    return bool(argv) and os.path.basename(str(argv[0])) in CHRONOLOGICAL


def _cap(text: str, argv: Sequence[str] = (),
         keep: Optional[LineFilter] = None) -> tuple:
    """The output within ``MAX_OUTPUT_BYTES``: ``(text, bytes not kept, tail kept)``.

    Over the cap, ``keep`` chooses lines first; what still does not fit loses its start
    for a log in time order and its end for anything else. A kept tail starts at a line
    boundary, so the first line a parser meets is a whole one and not half a stamp.
    """
    raw = text.encode("utf-8")
    if len(raw) <= MAX_OUTPUT_BYTES:
        return text, 0, False
    total = len(raw)
    if keep is not None:
        text = "".join(line for line in text.splitlines(True)
                       if keep(line.rstrip("\r\n")))
        raw = text.encode("utf-8")
        if len(raw) <= MAX_OUTPUT_BYTES:
            return text, total - len(raw), False
    if not _chronological(argv):
        return (raw[:MAX_OUTPUT_BYTES].decode("utf-8", "ignore"),
                total - MAX_OUTPUT_BYTES, False)
    start = len(raw) - MAX_OUTPUT_BYTES
    if raw[start - 1:start] != b"\n":
        newline = raw.find(b"\n", start)
        start = newline + 1 if newline >= 0 else start
    kept = raw[start:]
    return kept.decode("utf-8", "ignore"), total - len(kept), True
