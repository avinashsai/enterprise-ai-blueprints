title: No announce reaching a slave port
rules: reference_lost, never_locked
codes: no_announce_data
tags: grandmaster, switch, multicast, igmp, vlan, port, interface
---
A slave port that receives no Announce usually falls into one of four observable cases,
and a packet capture on the port helps separate them.

- **The daemon is on the wrong port.** ptp4l was started on an interface that has no master
  behind it — a sibling port, a renamed device, an interface that does not exist. Every
  other cause is about the path; this one is about the configuration, and the interface the
  daemon logged at start-up against the one the station's profile declares settles it.
- **Nothing at all on the wire.** No PTP frames of any type are received. The expected
  master may not be transmitting on this interface or VLAN, or the forwarding path may be
  broken or filtering PTP. Link state being up does not contradict this: the link can be up
  and carrying other traffic while PTP traffic is blocked or sent elsewhere.
- **Sync but no Announce.** PTP traffic is reaching the port, but Announce is not. This
  narrows the problem considerably. Check whether the expected master is actually
  transmitting Announce, whether Sync and Announce originate from the expected PTP source,
  and whether intermediate switching, VLAN, multicast, or filtering configuration treats
  the message types differently. A capture at both ends of the path can distinguish "not
  transmitted" from "transmitted but not received."
- **PTP frames from an unexpected source.** Another grandmaster or boundary clock may be
  present, or the PTP topology may have changed. Compare the sourcePortIdentity and, where
  applicable, Ethernet/IP source addresses in the capture with the master previously
  selected by the daemon. The Announce messages themselves are especially useful because
  their datasets show which clock is advertising itself and provide the information used
  by BMCA.

For Layer-2 PTP, do not assume that every PTP message uses a single multicast destination
address. IEEE 1588 defines different multicast addresses for different purposes, and the
actual addressing also depends on the profile in use. For UDP/IPv4 PTP, multicast
forwarding and IGMP snooping on intermediate switches should be checked when packets leave
the sender but do not reach the receiver. The exact multicast addresses and forwarding
behavior should be interpreted according to the PTP profile and transport configuration
being used.

Announce loss is measured in Announce intervals, not simply in elapsed seconds.
announceReceiptTimeout specifies how many Announce message intervals a port waits without
receiving Announce before the receipt timeout expires. Therefore, the effective timeout is
approximately:

    timeout ≈ announceReceiptTimeout × 2^logAnnounceInterval seconds
