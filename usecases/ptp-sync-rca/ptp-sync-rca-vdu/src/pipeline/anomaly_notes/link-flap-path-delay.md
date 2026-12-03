title: A path delay step after a link event
rules: path_delay_step, lock_lost
codes:
tags: link, fec, autoneg, asymmetry, delay, switch, driver
---
The measured path delay is half the round trip, so it changes when the physical path
changes. A step in it that coincides with a link event is usually the new path, not a
fault in the clock.

Things that move path delay by a measurable amount:

- A renegotiated link with different FEC. RS-FEC adds encoding latency in both
  directions; a link that came back with FEC off, or on, changes the delay by a fixed
  amount.
- A different physical route after a topology change: a spanning-tree reconvergence
  or a bond failing over to its other member.
- A change in path asymmetry. PTP's normal two-way calculation assumes that the
  master-to-slave and slave-to-master delays are symmetric. Therefore, if one direction
  changes by X while the other remains unchanged, the estimated mean path delay changes by
  X/2 and the calculated clock offset is biased by X/2 in magnitude. The servo cannot
  eliminate this bias because PTP interprets it as clock offset rather than as an unknown
  one-way path asymmetry.

Correlate the event with the system and driver logs. If the measured path-delay step
occurs at the same time as a link down/up event, check the NIC/driver logs for changes in
negotiated link configuration, including speed and FEC where that information is available.
Close temporal correlation is strong evidence of a link or path change, but it should be
corroborated with the negotiated link state rather than treated as proof that the clock
itself is fault-free.
