title: A port the daemon took out of service
rules: port_faulty
codes:
tags: faulty, fault-reset, link, peer, socket, driver, firmware
---
FAULTY is ptp4l's own verdict on one of its ports: it detected an operational fault while
processing the port and stops doing PTP there. The cause is most often the link itself or
the NIC's driver or firmware. The transition line carries the reason, and the lines just
before it say what failed. After `fault_reset_interval` (2^4 = 16 s by default) the port
leaves FAULTY for LISTENING and tries again; a cause that persists sends it straight back.

- **A missing transmit timestamp.** "timed out while polling for tx timestamp" just before
  the transition: the NIC, the driver, or the host's handling of it. The port cycles
  FAULTY and LISTENING at the reset interval for as long as it continues.
- **The link went down.** "link down" before it, "link up" before it leaves; the kernel log
  shows the carrier drop, and a port configured on an interface with no link sits FAULTY
  until one appears.
- **A send or socket that failed.** The interface was reset, reconfigured or renamed under
  the daemon, or its address or multicast membership went away; the kernel log and the
  interface's own state say which.
- **A peer network the port cannot use.** With peer-to-peer delay measurement, more than
  one responder on a link — typically a switch that is not PTP-aware forwarding peer
  delay messages — is a fault of its own (FT_BAD_PEER_NETWORK) with its own reset interval.

Where the port faults matters for whose time is affected. A SLAVE port that faults takes
this station's reference away. A station can also have several MASTER ports: one of them
in FAULTY does not change the time on this station, but the clocks that follow that port
get no time from it.

What separates them: the reason in parentheses on the transition and the daemon's lines
before it; the kernel log for link, driver and PCIe messages at that second; the interface
counters; and how the port leaves FAULTY — once, or again and again at the reset interval.
