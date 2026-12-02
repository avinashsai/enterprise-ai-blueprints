# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Driving the operator's own fault-injection menu, from one implementation.

``/home/achacko/ptp_perturb.sh`` on PTP-GNRd is not ours. It is the script the people who
run that station wrote to break it on purpose, and everything here talks to it the way a
hand does: through its menu, one key per prompt. That constraint is the whole design.
Nothing in this module edits the script, runs its internals directly, or injects anything
an operator sitting at the terminal could not — so a sweep, and now a lab page, cannot
produce a fault the station's own owners have no way to cause or to undo.

WHY A PTY AND NOT A PIPE. Option 9 dispatches the fault over ``ssh`` from the station, and
that ssh inherits the menu's stdin: it swallows every keystroke already queued there, after
which the menu's own ``read`` hits EOF and spins its "Invalid selection" branch forever at
one iteration per microsecond — on the box whose nanoseconds are the measurement. Allocating
a tty and writing each key only once ITS prompt has appeared means nothing is ever queued
for the injector to eat.

WHY THIS FILE EXISTS AT ALL. The pty loop, the case catalogues and the safety primitives
were first written inside the sweep harnesses (development tooling, not part of this tree).
A second caller — the lab visualiser, which triggers a fault from a browser — would have
been a second implementation of the same judgement about what is safe to press, and it would
have drifted from the first. So the judgement moved here and the sweeps import it. What did
NOT move is measurement: ground truth, the log slice arithmetic and the per-case report stay
in the sweeps, because those grade a run and this module only presses keys.

THE FOUR SAFETY PROPERTIES, all of them load-bearing and all of them measured the hard way:

*One fault at a time.* The script's own ``/tmp/ptp_perturb_active_fault`` marker is the
gate, and it is read, never written, from here.

*The operator's menu is never killed.* Every menu this module starts carries ``NP_DRIVE``,
a mark minted once per process, and ``kill_strays`` kills only menus that carry this
process's mark. The search is anchored (``^bash <path>$``) because an unanchored
``pgrep -f`` also matches the shell running the pgrep, and killing that kills the caller.

*Option 10 can take the revert with it.* FIFO-priority ``stress-ng`` on the daemons' core
leaves sshd unable to complete a login within about seventy seconds, so the revert must be
armed ON the station before the injection or the box stays wedged.

*The log slice comes before the revert for some cases.* Options 3-6 revert by restarting the
daemons, and their ``| tee .../ptp4l.log`` truncates the file. ``Case.reverts_by_restart``
carries that so a caller does not have to remember which.
"""
from __future__ import annotations

import os
import re
import secrets
import select
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

#: The station, by its ssh alias. The alias sets ``User root``; ``ptp-ai@`` breaks key auth
#: even though the paths under it are ``/home/ptp-ai``.
GNRD = os.environ.get("NP_GNRD", "PTP-GNRd")

#: The operator's script, and the marker it uses to refuse a second overlapping fault.
PERTURB = os.environ.get("NP_PERTURB", "/home/achacko/ptp_perturb.sh")
ACTIVE = "/tmp/ptp_perturb_active_fault"  # nosec B108 - on the station, read over ssh: the operator script's own marker

#: Option 10's own bookkeeping: the pid of the loop that respawns its stressor.
STRESS_PIDFILE = "/tmp/ptp_perturb_cpu_stress.pid"  # nosec B108 - a path on the station, used in commands sent over ssh

#: The dead-man's files on the station, and the only ones this module writes there: the
#: log it prints into, and one flag per armed dead-man, holding its pid.
DEADMAN_LOG = "/tmp/np_deadman.log"  # nosec B108 - a path on the station, used in commands sent over ssh
DEADMAN_ARMED = "/tmp/np_deadman_armed"  # nosec B108 - a path on the station, used in commands sent over ssh

PTP4L_LOG = os.environ.get("NP_PTP4L_LOG", "/home/ptp-ai/logs/ptp4l.log")
PHC2SYS_LOG = os.environ.get("NP_PHC2SYS_LOG", "/home/ptp-ai/logs/phc2sys.log")

#: The station's monitored port and the one with no master behind it, as the menu's own
#: environment names them.
PTP_IFACE = os.environ.get("NP_PTP_IFACE", "enp19s0f0np0")
WRONG_PTP_IFACE = os.environ.get("NP_WRONG_PTP_IFACE", "enp27s0f1np1")

#: Where the tmux shim goes. ``start_ptp_tmux.sh`` ends in ``tmux attach -t test``: a person
#: lands in that session and detaches, a driver over a pty cannot, and a full-screen client
#: swallows every key still owed to the menu. The shim suppresses exactly that one
#: subcommand and execs the real tmux for every other, so the panes, domains and interfaces
#: stay the operator's own.
SHIM_DIR = "/tmp/np_sweep_bin"  # nosec B108 - a path on the station, used in commands sent over ssh

#: Seconds one command on the station may take. A fault can starve the box the login runs
#: on, and an ssh that times out mid-hold takes the caller's own revert with it.
SSH_TIMEOUT = 60

#: The mark on every menu this process starts, in the menu's own environment, where the
#: script never looks. A stray is a menu carrying it. The test it replaces was absence
#: from a protected set, a snapshot taken when the caller started: a menu an operator
#: opened by hand after that was in nobody's protected set, and the next cleanup would
#: have killed it.
DRIVER_ENV = "NP_DRIVE"
DRIVER = secrets.token_hex(6)

#: The menu's prompts, as the substrings worth waiting for.
OPTION = "Select option:"
EXAMPLE = "Select example:"
ENTER = "Press Enter"

_ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b[()][A-Z0-9]|\x1b[=>]")
#: ptp4l's summary shape, one line per summary_interval when more than one servo update
#: landed in it: ``ptp4l[1.0]: rms 2 max 4 freq +21957981 +/- 3 delay 24 +/- 0``.
_SUMMARY = re.compile(r"(?P<proc>ptp4l|phc2sys)\[(?P<t>\d+\.\d+)\][^\n]*?"
                      r"\brms\s+(?P<rms>-?\d+)\s+max\s+(?P<max>-?\d+)")
_OFFSET = re.compile(r"(?P<proc>ptp4l|phc2sys)\[(?P<t>\d+\.\d+)\][^\n]*?"
                     r"(?:master offset|phc offset|sys offset)\s+(?P<off>-?\d+)"
                     r"\s+s(?P<servo>\d)")

#: What a case may cost beyond the fault itself. Shown on a lab button, because pressing
#: one of these from a browser is a different decision from pressing the others.
RISK_NONE = ""
RISK_WEDGES_SSH = "wedges-ssh"
RISK_STOPS_DAEMONS = "stops-daemons"

STATION = "station"
WIRE = "wire"


@dataclass(frozen=True)
class Case:
    """One menu option, and everything a caller must know before pressing it."""

    family: str
    key: str
    slug: str
    what: str
    risk: str = RISK_NONE
    #: Its revert restarts the daemons, whose ``tee`` truncates the log. Harvest first.
    reverts_by_restart: bool = False
    #: It clears its own active-fault marker, so there is nothing for ``r`` to undo.
    clears_own_marker: bool = False
    #: Arm a station-side self-revert before injecting, or lose the box.
    needs_deadman: bool = False

    @property
    def name(self) -> str:
        return self.slug

    def as_json(self) -> Dict[str, object]:
        return {"family": self.family, "key": self.key, "slug": self.slug,
                "what": self.what, "risk": self.risk,
                "reverts_by_restart": self.reverts_by_restart,
                "clears_own_marker": self.clears_own_marker,
                "needs_deadman": self.needs_deadman}


#: Main-menu options that act on THIS station: they reconfigure or starve the daemons the
#: pipeline reads. Not listed, with the reason: 1 and 8 act on the remote grandmaster's tmux
#: only; 2 kills the daemons' tmux session with no way back except 12; 9 is the on-wire
#: family below.
STATION_CASES: Tuple[Case, ...] = (
    Case(STATION, "10", "m10_cpu_contention",
         "bursty FIFO-priority stress-ng on core 5, the core both daemons are pinned to",
         risk=RISK_WEDGES_SSH, needs_deadman=True),
    Case(STATION, "7", "m07_ntp_clock_jumps",
         "timedatectl set-ntp yes: a second writer on CLOCK_REALTIME, which phc2sys owns"),
    Case(STATION, "6", "m06_wrong_phc2sys_domain",
         "ptp4l stays on domain 24, phc2sys -n 37: its -w handshake asks a domain nobody "
         "answers, so it never produces a sample",
         reverts_by_restart=True),
    Case(STATION, "5", "m05_wrong_ptp4l_domain",
         "ptp4l restarted on domain 37 while the master and phc2sys stay on 24",
         reverts_by_restart=True),
    Case(STATION, "4", "m04_wrong_ptp_port",
         f"both daemons moved to {WRONG_PTP_IFACE}, a port with no master behind it",
         reverts_by_restart=True),
    Case(STATION, "3", "m03_nonexistent_port",
         "both daemons started on bad0: they exit at once and the logs stop",
         risk=RISK_STOPS_DAEMONS, reverts_by_restart=True),
    Case(STATION, "11", "m11_iperf_irq_flood",
         "iperf3 over the PTP link with its IRQs pinned to the PTP core",
         clears_own_marker=True),
    Case(STATION, "12", "m12_restart_services",
         "a clean restart on the right port and domain: the control case",
         clears_own_marker=True),
    # Under the daemons rather than in them: the zl3073x pps DPLL loses the 1 PPS it follows
    # (ptp1's own, out of SDP2) and runs on holdover. The slave's ptp4l/phc2sys sit ABOVE it
    # in the chain, so their logs may not move at all — which is what this case measures.
    Case(STATION, "13", "m13_dpll_pps_input_lost",
         "the board DPLL's pps device loses its 1PPS input (pin 7 disconnected) and "
         "runs on holdover; the menu's revert puts the pin back as it was"),
)

#: Why the on-wire family is offered but not expected to land. Measured, not assumed: the
#: monitored slave follows clock ``ec9161.fffe.db5bd4-2``, whose frames come from GNRd's own
#: ``ens101f0np0`` — the boundary clock started in the same tmux session as the slave. So
#: option 9 injects on a grandmaster that is no longer in this station's chain, and a
#: ``netem-delay 100ms`` on either of its ports left ptp4l at 2 ns, s2.
WIRE_UNREACHABLE = ("option 9 injects on a grandmaster outside this station's chain: the "
                    "slave follows GNRd's own boundary clock, so these land on the wire "
                    "and reach nothing here")

#: Option 9's submenu. 4 is read-only status and 11 is the revert, so neither is a case.
WIRE_CASES: Tuple[Case, ...] = (
    Case(WIRE, "1", "case01_all_mixed_20pct", "every corruption at once, 20 % of frames"),
    Case(WIRE, "2", "case02_drop_sync_10pct", "drop 10 % of Sync"),
    Case(WIRE, "3", "case03_domain_rewrite_100", "rewrite the domain on every frame"),
    Case(WIRE, "5", "case05_netem_loss_10pct", "netem 10 % loss on the grandmaster port"),
    Case(WIRE, "6", "case06_netem_reorder_25pct", "netem reorder 25 %"),
    Case(WIRE, "7", "case07_seq_corrupt_25pct", "corrupt the sequence id on 25 %"),
    Case(WIRE, "8", "case08_correction_50pct", "corrupt correctionField on 50 %"),
    Case(WIRE, "9", "case09_drop_followup_10pct", "drop 10 % of Follow_Up"),
    Case(WIRE, "10", "case10_netem_delay_100ms", "netem 100 ms delay"),
)

ALL_CASES: Tuple[Case, ...] = STATION_CASES + WIRE_CASES


def cases(family: str = "") -> Tuple[Case, ...]:
    return tuple(c for c in ALL_CASES if not family or c.family == family)


def find(slug_or_key: str, family: str = STATION) -> Optional[Case]:
    """A case by slug, or by menu key within one family.

    Slug first, and the family only narrows the key lookup: the two families reuse the same
    digits for entirely different faults (station ``3`` stops the daemons, wire ``3``
    rewrites a domain on the grandmaster), so a bare key is ambiguous without one.
    """
    for case in ALL_CASES:
        if case.slug == slug_or_key:
            return case
    for case in cases(family):
        if case.key == slug_or_key:
            return case
    return None


# ---------------------------------------------------------------------------
# Talking to the station
# ---------------------------------------------------------------------------

def ssh(command: str, timeout: Optional[int] = None) -> Tuple[int, str]:
    """One command on the station. Returns (rc, stdout+stderr), never raises on rc."""
    timeout = SSH_TIMEOUT if timeout is None else timeout
    proc = subprocess.run(  # nosec B607 - ssh from the image's PATH
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", GNRD, command],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def uptime() -> float:
    """The station's own clock, which is the one its logs are stamped in."""
    rc, text = ssh("cut -d' ' -f1 /proc/uptime")
    if rc != 0:
        raise RuntimeError(f"cannot read the station's uptime: {text.strip()}")
    return float(text.split()[0])


def reachable() -> Tuple[bool, str]:
    """Can we log in at all right now? Asked before and after a fault that starves sshd."""
    try:
        rc, text = ssh("echo ok", timeout=20)
    except subprocess.TimeoutExpired:
        return False, "ssh login did not complete in 20 s"
    return rc == 0, text.strip()


def tail_ptp4l(lines: int = 4) -> str:
    rc, text = ssh(f"tail -n {lines} {PTP4L_LOG}")
    return text.strip() if rc == 0 else f"(tail failed: {text.strip()})"


def locked_now() -> Tuple[bool, str]:
    """Is ptp4l locked with a sane offset right now? Read from its own last lines.

    A ptp4l whose master sends faster than it prints writes one ``rms … max …`` summary
    per summary_interval instead of ``master offset … sN`` lines (16 Sync/s on GNRd since
    2026-10-08), and that shape has no servo state. A summary exists only when the servo
    updated, so a recent one whose worst offset is sane counts as locked; the per-sample
    shape, where there is one, still decides by its own sN.
    """
    text = tail_ptp4l(12)
    best: Optional[Tuple[float, float, int]] = None      # (stamp, |offset|, servo; 2 = locked)
    for match in _OFFSET.finditer(text):
        if match.group("proc") == "ptp4l":
            best = (float(match.group("t")), abs(float(match.group("off"))),
                    int(match.group("servo")))
    for match in _SUMMARY.finditer(text):
        stamp = float(match.group("t"))
        if best is None or stamp >= best[0]:
            best = (stamp, abs(float(match.group("max"))), 2)
    if best is None:
        return False, text.splitlines()[-1] if text else "(no offset line)"
    _, offset, servo = best
    return (servo == 2 and offset < 10_000.0), text.splitlines()[-1]


def log_slice(start: float, end: float) -> str:
    """The daemons' own lines inside a window, by their own monotonic stamps."""
    awk = (f"awk -v a={start:.3f} -v b={end:.3f} "
           "'match($0, /\\[[0-9]+\\.[0-9]+\\]/) "
           "{ t = substr($0, RSTART+1, RLENGTH-2) + 0; if (t >= a && t <= b) print }' "
           f"{PTP4L_LOG} {PHC2SYS_LOG}")
    rc, text = ssh(awk, timeout=120)
    return text if rc == 0 else ""


# ---------------------------------------------------------------------------
# The menu
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    return _ANSI.sub("", text).replace("\r", "")


def menu_command(shim: bool = False, remote_iface: str = "",
                 ptp_iface: str = PTP_IFACE,
                 wrong_iface: str = WRONG_PTP_IFACE) -> str:
    """How the menu is started, with the environment it reads.

    ``remote_iface`` is the grandmaster port an on-wire fault is applied to. The script's
    default is the port whose MAC is the clock identity, which is not necessarily the port
    a given station is cabled behind: getting it wrong injects perfectly and measures
    nothing.
    """
    parts: List[str] = []
    if shim:
        parts.append(f"PATH={SHIM_DIR}:$PATH")
    if remote_iface:
        parts.append(f"REMOTE_PTP_IFACE='{remote_iface}'")
    parts += [f"PTP_IFACE={ptp_iface}", f"WRONG_PTP_IFACE={wrong_iface}",
              f"{DRIVER_ENV}={DRIVER}", f"bash {PERTURB}"]
    return " ".join(parts)


class Cancelled(RuntimeError):
    """The caller stopped a drive while the menu was still owed keys."""


def drive_command(command: str, steps: Sequence[Tuple[str, str]],
                  timeout: float = 300.0,
                  cancel: Optional[threading.Event] = None) -> Tuple[int, str]:
    """The prompt-driven pty loop: one key per prompt, never ahead of it.

    Raises if the menu never reached a prompt we still owe a key for — a silent partial
    drive is how a fault gets injected and then not reverted. The process is killed in
    ``finally`` either way, because a menu left running with a dead stdin spins.

    ``cancel`` stops the drive between prompts, with ``Cancelled``. A key already written
    stays pressed, so what the menu did with it is the caller's to undo: the lab follows a
    stopped press with ``r``. Without it, a menu that stopped answering held the menu, and
    the revert behind it, for the whole ``timeout``.
    """
    #: How long one wait for output may last: the latency of a cancel.
    wait_s = 5.0 if cancel is None else 1.0
    proc = subprocess.Popen(  # nosec B607 - ssh from the image's PATH
        ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", GNRD, command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=0)
    transcript: List[str] = []
    pending = list(steps)
    buf = ""
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            if cancel is not None and cancel.is_set():
                if pending:
                    raise Cancelled(f"stopped at the prompt {pending[0][0]!r} with "
                                    f"{len(pending)} key(s) unpressed")
                break
            ready, _, _ = select.select([proc.stdout], [], [], wait_s)
            if ready:
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
                text = _clean(data.decode("utf-8", "replace"))
                transcript.append(text)
                buf += text
            if not pending:
                if proc.poll() is not None:
                    break
                continue
            prompt, key = pending[0]
            if prompt in buf:
                buf = buf.split(prompt, 1)[1]
                proc.stdin.write((key + "\n").encode())
                proc.stdin.flush()
                pending.pop(0)
        if pending:
            raise RuntimeError(
                f"the menu never reached the prompt {pending[0][0]!r} "
                f"(still owed {len(pending)} key(s))")
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        # Closed here rather than left to the garbage collector: the lab presses this menu
        # from a long-lived server, and one unclosed pipe pair per press is a descriptor
        # leak in the process an operator is watching the station through.
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
    return proc.returncode or 0, "".join(transcript)


def drive(steps: Sequence[Tuple[str, str]], timeout: float = 300.0,
          shim: bool = False, remote_iface: str = "",
          cancel: Optional[threading.Event] = None) -> Tuple[int, str]:
    """``shim`` is off by default because it is only needed where the menu starts tmux.

    The station family reaches option 12, which runs ``start_ptp_tmux.sh`` and ends in
    ``tmux attach``; the on-wire family never does, and the sweep that has been run against
    it nine times drove the menu with the real tmux on PATH. Defaulting it on would have
    quietly changed the command a measured harness issues.
    """
    if shim:
        # Put there by whoever drives, every time: the sweeps installed it and the lab never
        # did, and /tmp is emptied at boot — so a lab press of a station case drove the menu
        # with the real tmux, `tmux attach` took the pty, and the menu never reached the
        # prompt that writes the fault marker. The fault was up and nothing could revert it.
        rc, text = install_shim()
        if rc != 0:
            raise RuntimeError(f"the tmux shim could not be installed on the station "
                               f"(rc={rc}): {text.strip()[-160:]}")
    return drive_command(menu_command(shim, remote_iface), steps, timeout=timeout,
                         cancel=cancel)


def steps_for(case: Case) -> List[Tuple[str, str]]:
    """The keystrokes that inject one case and leave both menus.

    The two families differ by one level of menu and nothing else: a station case is a
    main-menu key, a wire case is ``9`` and then a submenu key.
    """
    if case.family == WIRE:
        return [(OPTION, "9"), (EXAMPLE, case.key), (ENTER, ""),
                (OPTION, "0"), (OPTION, "0")]
    return [(OPTION, case.key), (ENTER, ""), (OPTION, "0")]


REVERT_STEPS: List[Tuple[str, str]] = [(OPTION, "r"), (ENTER, ""), (OPTION, "0")]


def inject(case: Case, timeout: float = 420.0, shim: bool = False,
           remote_iface: str = "",
           cancel: Optional[threading.Event] = None) -> Tuple[int, str]:
    """Press one case, leaving its fault active. Refuses while another fault is up.

    The refusal is this module's own, ahead of the script's marker check, so a caller gets
    a reason instead of a transcript in which the menu declined. Two overlapping faults is
    the one mistake that makes a whole run unreadable afterwards.
    """
    try:
        active = fault_active()
    except StationUnreachable as exc:
        return 1, f"refused: {exc}, and nothing is pressed onto a station in that state"
    if active:
        return 1, f"refused: a fault is already active ({active_fault()})"
    return drive(steps_for(case), timeout=timeout, shim=shim,
                 remote_iface=remote_iface, cancel=cancel)


def revert(timeout: float = 420.0, shim: bool = False, remote_iface: str = "",
           force: bool = False) -> Tuple[int, str]:
    """``r`` runs the revert the injector itself recorded.

    Guarded on the marker: options that clear their own (11, 12) and a station that was
    never broken leave nothing to undo, and pressing ``r`` at an empty menu is a
    transcript nobody can read later.
    """
    if not force:
        try:
            active = fault_active()
        except StationUnreachable as exc:
            return 1, f"not reverted: {exc}"
        if not active:
            return 0, "(no active fault to revert)"
    return drive(REVERT_STEPS, timeout=timeout, shim=shim, remote_iface=remote_iface)


def wire_status(iface: str) -> Tuple[int, str]:
    """The on-wire injector's read-only mode, on one grandmaster port. Sets no fault."""
    return drive([(OPTION, "9"), (EXAMPLE, "4"), (ENTER, ""),
                  (EXAMPLE, "0"), (OPTION, "0")], remote_iface=iface)


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

class StationUnreachable(RuntimeError):
    """The station did not answer a read, so what it would have said is not known."""


def fault_active() -> bool:
    """Is the script's marker there? Raises ``StationUnreachable`` when nobody could look.

    ``test -f`` answers 0 or 1 and nothing else. Any other code is ssh's own (255: no
    login), and reading it as "no marker" is how a second fault gets pressed onto a station
    the first one has already made unreachable — the one case where not knowing matters.
    """
    try:
        rc, text = ssh(f"test -f {ACTIVE}")
    except subprocess.TimeoutExpired as exc:
        raise StationUnreachable(
            f"the fault marker could not be read: ssh did not finish in "
            f"{exc.timeout:g} s") from exc
    if rc in (0, 1):
        return rc == 0
    raise StationUnreachable(
        f"the fault marker could not be read (ssh rc {rc}: "
        f"{text.strip()[-160:] or 'no output'})")


def active_fault() -> str:
    """What the marker says, or "" when there is none. Read-only, always."""
    rc, text = ssh(f"cat {ACTIVE} 2>/dev/null || true")
    return text.strip() if rc == 0 else ""


def perturb_pids() -> set:
    """Menus running on the station.

    Anchored, because an unanchored ``pgrep -f`` also matches the shell running the pgrep —
    and killing that kills the caller.
    """
    rc, text = ssh(f"pgrep -f '^bash {PERTURB}$' || true")
    return {int(p) for p in text.split() if p.strip().isdigit()}


def ours_command(driver: str, script: str) -> str:
    """The line that lists the menus started with ``driver``'s mark, one pid per line.

    ``/proc/<pid>/environ`` is the environment a process was exec'd with, and a subshell
    the menu forks inherits it, so every process of one drive answers and nobody else's
    does: not the operator's menu, and not a menu another harness process started.
    """
    return (f"for p in $(pgrep -f '^bash {script}$'); do "
            f"tr '\\0' '\\n' < /proc/$p/environ 2>/dev/null "
            f"| grep -qx '{DRIVER_ENV}={driver}' && echo $p; done; true")


def our_menus() -> set:
    """The menus on the station that this process started, found by their mark."""
    rc, text = ssh(ours_command(DRIVER, PERTURB))
    return {int(p) for p in text.split() if p.strip().isdigit()}


def kill_strays(protected: set,
                log: Optional[Callable[[str], None]] = None) -> List[int]:
    """Any menu this process started and lost. Nobody else's menu is a stray.

    A menu left running with a dead stdin is not idle: it spins, on the station whose
    nanoseconds are the measurement. What makes one ours is the mark it was started with
    (``DRIVER``). ``protected``, the menus open when the caller started, is still honoured
    as a second guard.
    """
    strays = sorted(our_menus() - set(protected))
    if not strays:
        return []
    ssh("kill -9 " + " ".join(str(p) for p in strays))
    if log:
        log(f"killed stray menu process(es) {strays} "
            f"(protected: {sorted(protected)})")
    return strays


def install_shim(log: Optional[Callable[[str], None]] = None) -> Tuple[int, str]:
    """Put the attach-suppressing tmux on PATH for the menu only. See ``SHIM_DIR``."""
    body = r'''#!/bin/bash
# Sweep-harness shim, on PATH only for the menu this harness drives.
#
# start_ptp_tmux.sh ends in `tmux attach -t test`. An operator running the menu by hand
# lands in that session and detaches with C-b d; a script driving the menu over a pty
# cannot, and a full-screen client would swallow every keystroke still owed to the menu.
# So `attach` returns instead of attaching. Every other subcommand is the real tmux,
# argument for argument: the panes, the domains and the interfaces are the operator's own.
case "$1" in
  attach|attach-session) echo "[harness] tmux $1 suppressed (a driver holds the menu)"; exit 0 ;;
esac
exec /usr/bin/tmux "$@"
'''
    quoted = body.replace("'", "'\\''")
    rc, text = ssh(f"mkdir -p {SHIM_DIR} && printf '%s' '{quoted}' > {SHIM_DIR}/tmux "
                   f"&& chmod +x {SHIM_DIR}/tmux && {SHIM_DIR}/tmux attach -t nosuch")
    if log:
        log(f"shim installed rc={rc}: {text.strip()}")
    return rc, text


def deadman_script(token: str, marker: str = ACTIVE, pidfile: str = STRESS_PIDFILE,
                   stressor: str = "stress-ng", armed: str = DEADMAN_ARMED) -> str:
    """What the dead-man does when it wakes: undo option 10, and nothing else.

    Three guards, in the order they are checked:

    * its own flag, which a confirmed revert removes (``disarm_deadman``), so a dead-man
      left over from one press cannot cut a later press of the same case short;
    * the marker naming CPU contention, so a late firing cannot reach into another case;
    * ``[s]tress-ng`` rather than ``stress-ng``. ``pkill -f`` matches whole command
      lines, this script's among them, and the plain pattern killed the shell running it
      before it got as far as removing the marker.

    It kills the stressor's process GROUP because the option respawns it every six seconds.
    """
    flag = f"{armed}.{token}"
    pattern = f"[{stressor[0]}]{stressor[1:]}"
    return "; ".join((
        f"[ -e {flag} ] || exit 0",
        f"rm -f {flag}",
        f"grep -qi {shlex.quote('CPU contention')} {marker} 2>/dev/null || exit 0",
        f"p=$(cat {pidfile} 2>/dev/null)",
        '[ -n "$p" ] && kill -9 -- -"$p" 2>/dev/null',
        '[ -n "$p" ] && kill -9 "$p" 2>/dev/null',
        f"pkill -9 -f {shlex.quote(pattern)}",
        f"rm -f {pidfile} {marker}",
        "echo np-deadman fired"))


def deadman_command(after_s: float, token: str, marker: str = ACTIVE,
                    pidfile: str = STRESS_PIDFILE, stressor: str = "stress-ng",
                    armed: str = DEADMAN_ARMED, log_path: str = DEADMAN_LOG) -> str:
    """The one line that arms it, and answers ``armed <token>`` only if it is running.

    The script is one ``shlex.quote``d argument. It used to be spliced between two single
    quotes, and the quotes around ``'CPU contention'`` inside it ended the argument early:
    ``bash -c`` was handed ``sleep 300; grep -qi CPU`` and the rest became ``$0``, so for
    as long as it existed the dead-man slept, grepped its own stdin, and undid nothing.

    The flag is written by the dead-man itself, before it sleeps, and the answer waits for
    it: a flag this line wrote would prove only that this line ran.
    """
    flag = f"{armed}.{token}"
    wait = f"{after_s:.1f}".rstrip("0").rstrip(".")
    script = f"echo $$ > {flag}; sleep {wait}; " + deadman_script(
        token, marker, pidfile, stressor, armed)
    return (f"rm -f {flag}; "
            f"setsid nohup bash -c {shlex.quote(script)} "
            f">{log_path} 2>&1 < /dev/null & "
            f"for i in 1 2 3 4 5 6 7 8 9 10; do [ -s {flag} ] && break; sleep 0.2; done; "
            f'[ -s {flag} ] && kill -0 "$(cat {flag})" 2>/dev/null '
            f"&& echo armed {token}")


def arm_deadman(after_s: float,
                log: Optional[Callable[[str], None]] = None) -> int:
    """A station-side self-revert for the one case that can cost us our own ssh.

    Option 10 runs ``chrt -f 10 stress-ng`` on the core both daemons are pinned to and
    respawns it every 6 s. Measured on this station: within about seventy seconds a plain
    ``ssh station 'test -f ...'`` no longer completes its login, so nothing off-box can
    reach it to press ``r`` — and the respawn loop means it does not recover on its own
    either. Arm this BEFORE injecting, or the box stays wedged until somebody walks to it.

    Returns 0 only when the station answered that a dead-man is running; anything else
    means it is not, and the case should not be pressed.
    """
    token = secrets.token_hex(4)
    rc, text = ssh(deadman_command(after_s, token))
    armed = rc == 0 and f"armed {token}" in text
    if log:
        log(f"dead-man armed on the station for +{after_s:.0f}s (rc={rc})" if armed
            else f"dead-man NOT armed for +{after_s:.0f}s (rc={rc}): "
                 f"{text.strip()[-160:] or 'the station said nothing'}")
    return 0 if armed else (rc or 1)


def disarm_command(armed: str = DEADMAN_ARMED) -> str:
    return f"rm -f {armed}.*"


def disarm_deadman(log: Optional[Callable[[str], None]] = None) -> int:
    """Stand down every armed dead-man. Only after a revert the marker confirms.

    With no fault on the station there is nothing for one to undo, and one still asleep
    would undo the next press of the same case at a moment nobody chose.
    """
    rc, text = ssh(disarm_command())
    if log:
        log(f"dead-man stood down (rc={rc})" + (f": {text.strip()[-120:]}"
                                                  if rc and text.strip() else ""))
    return rc
