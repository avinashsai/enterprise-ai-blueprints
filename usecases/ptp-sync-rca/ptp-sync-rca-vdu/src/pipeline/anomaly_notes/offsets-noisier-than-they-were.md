title: Offsets noisier than the same clock's own past
rules: offset_spread_grew
codes:
tags: pdv, jitter, congestion, noise, timestamping
---
A well-locked servo keeps its mean offset close to zero, so increased noise often appears
first as a widening of the |offset| distribution or its tail. Broadly, that widening can
originate from three places: the reference has become noisier, the network path to the
reference has become noisier, or the local clock measurement has become noisier. The
behavior of the measured path delay over the same interval is an important clue for
distinguishing path-induced noise from the other two.

- **The path.** Packet delay variation can result from variable queuing that is not
  compensated by PTP, for example, a non-PTP-aware switch, a transparent clock that is not
  applying the expected residence-time correction, or PTP traffic sharing queues with other
  traffic because the intended QoS treatment is not being applied. In this case, the offset
  and measured path-delay distributions may widen together, often correlating with changes
  in traffic load.
- **The reference.** A grandmaster whose own timing source has degraded, such as a GNSS
  receiver experiencing degraded reception, a grandmaster entering holdover, or an
  upstream boundary clock experiencing timing instability, can cause downstream clocks to
  see a noisier reference. The measured network path delay can remain relatively steady
  even while the offset and servo frequency adjustment become less stable. Changes in the
  master's announced PTP clockClass or clockAccuracy, when present, provide additional
  evidence of a reference-side event.
- **The measurement.** A clock measured through the host, for example phc2sys reading a
  PHC across PCIe, can also be affected by variation in the local measurement process.
  Scheduling latency, interrupt activity, CPU power-management states, or contention can
  increase measurement jitter. If the measurement mechanism exposes a read-delay or related
  latency metric, an increase in that metric at the same time provides useful supporting
  evidence. For a PTP port, unexpectedly using software rather than hardware timestamping
  can similarly introduce substantially more host-dependent timing variation.

What separates them. Correlate several observations rather than relying on offset alone:
whether another clock or daemon using the same reference becomes noisy at the same time;
whether the measured path-delay distribution widens; whether the sampling cadence shows
gaps or late samples; whether local measurement latency changes; and whether the master's
announced properties change. If multiple downstream clocks deteriorate together while their
individual path-delay measurements remain stable, the evidence points upstream. If only one
local measurement deteriorates while the network-facing PTP measurements remain stable, the
evidence points toward the local host or measurement path. If offset and path-delay
variation increase together, the network path becomes a strong suspect.
