title: Samples arriving late
rules: cadence_irregular
codes:
tags: scheduling, latency, rt, throttling, journald, sync-interval
---
A daemon prints one sample per measurement, stamped with its own monotonic clock, so a
late line is a measurement taken late: either the input came late, or the daemon ran late,
or the line was lost after it was written. A servo working on old measurements drifts
between them, and the offsets are still in budget when the gaps begin.

- **The daemon ran late.** Not scheduled on time: contention for its core, a real-time
  task of higher priority, real-time throttling (the kernel prints "RT throttling
  activated" when `sched_rt_runtime_us` is exhausted), a housekeeping core carrying work
  that isolation was meant to keep away. Gaps land on every daemon that shares the
  starved core, at the same moments.
- **The input came late.** The master sends Sync late or not at all — packet loss, an
  overloaded master, a changed `logSyncInterval`. Only the daemon fed by that input shows
  the gaps, and a capture shows the messages arriving late too.
- **The line was lost, not the sample.** journald rate-limits a noisy service and says so
  ("Suppressed N messages"); a collector with a full buffer drops lines silently. The
  daemon kept time, and the gaps are in what was collected.
- **A different cadence, not lateness.** A daemon restarted with another sync interval or
  summary interval prints at another rate from then on; its configuration lines at the
  restart tell.

What separates them: whether one daemon or all of them have gaps at the same moments; the
host's load and scheduling policy in those seconds and the kernel log; a capture showing
whether the input kept its rate; and journald's own suppression messages.
