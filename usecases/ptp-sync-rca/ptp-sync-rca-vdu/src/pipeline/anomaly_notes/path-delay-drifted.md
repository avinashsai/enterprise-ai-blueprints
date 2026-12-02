title: A path delay that drifted or widened
rules: path_delay_changed
codes:
tags: asymmetry, fec, reroute, queueing, correctionfield, residence
---
IEEE 1588's two-way timing calculation assumes that the master-to-slave and
slave-to-master path delays are symmetric. The path delay measured by a PTP port is half of
the corrected round-trip delay. Therefore, changes in the network path, queuing, or
correction fields can change the measured path delay. If the delay changes equally in both
directions, the path-delay estimate remains valid. If the change occurs in only one
direction, however, the symmetry assumption is violated, and PTP cannot distinguish that
asymmetry from clock offset. A one-way delay change of X results in an X/2 change in the
estimated mean path delay and an X/2 timing error.

- **A different physical path.** A link renegotiated at another speed or with different
  FEC, a bond failing over, a topology change rerouting through other switches. The delay
  moves by a fixed amount in the second of a link event, and the kernel log names it.
- **Queues.** A switch that does not correct for residence time adds whatever its queues
  hold: the delay's level and spread then follow the traffic, and they widen together.
- **Corrections that started, stopped, or are wrong.** A transparent or boundary clock in
  the path that stops filling in `correctionField`, one that fills it with wrong values,
  or a port whose configured delay asymmetry or ingress and egress latency changed at a
  restart, moves the delay with no packet travelling differently.
- **How the timestamp is taken.** Hardware versus software timestamping, or a different
  timestamping point after a driver or firmware change, moves the measured delay by the
  latency between the two points.

For `phc2sys` the delay it prints is not a network path: it is how long one read of the
PHC took through the host, and it moves with PCIe latency, CPU frequency and interrupts.

What separates them: a link event at the same second; interface counters for errors,
drops and pause frames; whether offsets shifted and stayed shifted (asymmetry) or only got
noisier (queues); and, in a capture, the `correctionField` values on Sync, Follow_Up and
Delay_Resp before and after.
