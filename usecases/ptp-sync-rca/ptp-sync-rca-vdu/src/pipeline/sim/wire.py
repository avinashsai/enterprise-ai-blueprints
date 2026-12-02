# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""PTP frames as bytes, and a capture of them as ``tcpdump -nn -e -xx`` prints it.

``wire_ptp_capture`` decodes the frames itself, out of the hex, by the layout IEEE 1588
fixes — so this builds the bytes, not a description of them. A field this gets wrong is
a field the tool reads wrong, which is the point of building them at all: the capture a
simulated station answers with goes through the same decoder a real one does.

Layer 2 only (ethertype 0x88F7, the PTP multicast address), untagged, two-step Sync.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, List, Optional

PTP_MULTICAST = "01:1b:19:00:00:00"

SYNC, DELAY_REQ, FOLLOW_UP, DELAY_RESP, ANNOUNCE = 0x0, 0x1, 0x8, 0x9, 0xB

#: The bytes each message's body carries after the 34-byte header.
_BODY_BYTES = {SYNC: 10, DELAY_REQ: 10, FOLLOW_UP: 10, DELAY_RESP: 20, ANNOUNCE: 30}

#: logMessageInterval for a Delay_Req, which the standard says carries none.
NO_INTERVAL = 0x7F


@dataclass(frozen=True)
class Frame:
    """One frame on the wire: who sent it, when, and what its header and body say."""

    at_mono_s: float
    kind: int
    src_mac: str
    clock: str                   # 001b21.fffe.aa0001
    port: int
    domain: int
    seq: int
    log_interval: int
    origin_s: float = 0.0        # TAI seconds, where the message carries a timestamp
    two_step: bool = False
    #: Announce: the grandmaster's dataset.
    gm_class: int = 248
    gm_accuracy: int = 0xFE
    gm_variance: int = 0xFFFF
    gm_priority1: int = 128
    gm_priority2: int = 128
    gm_clock: str = ""
    steps_removed: int = 0
    time_source: int = 0xA0
    utc_offset: int = 37
    #: Delay_Resp: whose request this answers.
    requester_clock: str = ""
    requester_port: int = 0

    def to_bytes(self) -> bytes:
        body_len = _BODY_BYTES[self.kind]
        header = bytearray(34)
        header[0] = self.kind & 0x0F               # transportSpecific 0
        header[1] = 0x02                            # PTP version 2.0
        header[2:4] = (34 + body_len).to_bytes(2, "big")
        header[4] = self.domain & 0xFF
        flags = 0x0200 if self.two_step else 0x0000
        if self.kind == ANNOUNCE:
            flags |= 0x0008                         # ptpTimescale
        header[6:8] = flags.to_bytes(2, "big")
        header[20:28] = _clock_bytes(self.clock)
        header[28:30] = self.port.to_bytes(2, "big")
        header[30:32] = (self.seq & 0xFFFF).to_bytes(2, "big")
        header[32] = {SYNC: 0, DELAY_REQ: 1, FOLLOW_UP: 2, DELAY_RESP: 3}.get(self.kind, 5)
        header[33] = self.log_interval & 0xFF
        body = bytearray(_timestamp(self.origin_s))
        if self.kind == ANNOUNCE:
            body += self.utc_offset.to_bytes(2, "big", signed=True)
            body += bytes([0, self.gm_priority1, self.gm_class, self.gm_accuracy])
            body += self.gm_variance.to_bytes(2, "big")
            body += bytes([self.gm_priority2])
            body += _clock_bytes(self.gm_clock or self.clock)
            body += self.steps_removed.to_bytes(2, "big")
            body += bytes([self.time_source])
        elif self.kind == DELAY_RESP:
            body += _clock_bytes(self.requester_clock)
            body += self.requester_port.to_bytes(2, "big")
        ether = (_mac_bytes(PTP_MULTICAST) + _mac_bytes(self.src_mac)
                 + (0x88F7).to_bytes(2, "big"))
        return bytes(ether + header + body)


def _clock_bytes(clock: str) -> bytes:
    return bytes.fromhex(clock.replace(".", ""))


def _mac_bytes(mac: str) -> bytes:
    return bytes.fromhex(mac.replace(":", ""))


def _timestamp(seconds: float) -> bytes:
    whole = int(seconds)
    nanos = int(round((seconds - whole) * 1e9)) % 1_000_000_000
    return whole.to_bytes(6, "big") + nanos.to_bytes(4, "big")


def _hexdump(raw: bytes) -> List[str]:
    """``-xx``: an offset, then up to eight 16-bit words, tab-indented."""
    lines = []
    for offset in range(0, len(raw), 16):
        chunk = raw[offset:offset + 16].hex()
        words = " ".join(chunk[i:i + 4] for i in range(0, len(chunk), 4))
        lines.append(f"\t0x{offset:04x}:  {words}")
    return lines


def tcpdump_text(frames: Iterable[Frame], iface: str, wall_offset_s: float,
                 snaplen: int = 128) -> str:
    """What ``tcpdump -i IFACE -nn -e -xx -l`` prints on stdout for these frames.

    Times of day in UTC, which is what tcpdump prints in a container without a zone. The
    tool reads each frame's time from this line and its fields from the hex below it.
    """
    out: List[str] = []
    for frame in frames:
        raw = frame.to_bytes()[:snaplen]
        stamp = time.gmtime(frame.at_mono_s + wall_offset_s)
        micros = int(((frame.at_mono_s + wall_offset_s) % 1) * 1e6)
        out.append(f"{stamp.tm_hour:02d}:{stamp.tm_min:02d}:{stamp.tm_sec:02d}.{micros:06d} "
                   f"{frame.src_mac} > {PTP_MULTICAST}, ethertype Unknown (0x88f7), "
                   f"length {len(frame.to_bytes())}: ")
        out.extend(_hexdump(raw))
    return "\n".join(out) + ("\n" if out else "")


def tcpdump_stderr(iface: str, captured: Optional[int]) -> str:
    """The lines tcpdump writes beside a capture: listening, and its count at exit.

    ``captured`` is ``None`` for a capture killed at its deadline, which prints no count.
    """
    text = ("tcpdump: verbose output suppressed, use -v[v]... for full protocol decode\n"
            f"listening on {iface}, link-type EN10MB (Ethernet), snapshot length 128 bytes\n")
    if captured is not None:
        text += (f"{captured} packets captured\n{captured} packets received by filter\n"
                 f"0 packets dropped by kernel\n")
    return text
