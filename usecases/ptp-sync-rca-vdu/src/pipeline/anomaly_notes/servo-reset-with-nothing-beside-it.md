title: A servo that reset itself with nothing beside it
rules: servo_downgraded
codes:
tags: step-threshold, reset, servo, pi, outlier, phase
---
In essence this is an anomaly with a big offset. A PTP servo corrects a clock in two ways:
by frequency adjustment, slowly steering the clock's rate, and by phase adjustment,
stepping the clock's time at once. linuxptp's `step_threshold` decides when the second is
used: when an offset exceeds it, the servo resets (s0), steps the clock (s1) and relocks
(s2). With the default of 0 it never steps after start-up. Every other reset is ordered by
the daemon with a line of its own — a port transition, a clock-jump warning, a restart — so
a reset with none beside it is a crossed threshold or a line nobody saw.

- **An offset past the threshold.** The offset on the sample before the reset says how far.
  Something moved the clock, or its measurement, that far in one interval: another writer
  on the clock, a master that stepped its own time, a single measurement that was wrong (a
  timestamp paired with the wrong message, a delay sample taken across a path change).
- **A reset whose line was not collected.** The daemon did print why, but at a log level
  the station does not keep, or journald suppressed it, or the collector dropped it.
  journald's own "Suppressed N messages" line, and gaps in the daemon's other output at the
  same moment, are the test.
- **For a follower, the clock it reads moved.** `phc2sys` resets when the PHC it follows is
  stepped or reprogrammed: by `ptp4l` (its own s1 sample), by the driver resetting the
  device (the kernel log names the reset), or by a tool writing the PHC directly.

Repeated resets at a steady period point at something that runs on a schedule; at random
moments, at a measurement that is sometimes wrong. A reset whose offset crossed the budget
is time the station served out of budget, however short.

What separates them: the configured `step_threshold`; the offset on the sample before each
reset; the kernel log at those seconds; what else can write to the clock; and whether the
daemon's log shows any gap in its output around the reset.
