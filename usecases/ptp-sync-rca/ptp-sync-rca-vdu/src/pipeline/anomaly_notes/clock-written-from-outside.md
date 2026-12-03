title: A clock that moved further than its servo could move it
rules: offset_stepped, clock_jumped
codes:
tags: step, writer, realtime, phc, clockcheck, sanity, reset, monotonic, ts2phc, gnss
---
A clock that moved further than the correction in force could have carried it was moved by
something other than the daemon that reports it. A servo steers by frequency: a correction
of N ppb moves a clock N nanoseconds per second and no faster. The movement shows two
ways: as an offset step between two samples, and — when it is large — as linuxptp's own
sanity check complaining.

**The sanity check.** linuxptp compares the clock it steers with CLOCK_MONOTONIC, allowing
for every correction it applied itself. When the two disagree by more than
`sanity_freq_limit` (20 % by default) it warns "clock jumped forward or running faster than
expected" (or backward, slower) and resets its servo. The limit is loose: a clock has to
move hundreds of milliseconds in a second to trip it, so smaller writes show only as offset
steps. Versions whose check also reads the frequency back warn "clock frequency changed
unexpectedly" when another process changed the clock's rate.

Which clock moved says where to look:

- **The system clock alone.** `phc2sys` grades CLOCK_REALTIME, which on Linux has more
  than one possible writer: an NTP client (`chronyd`, `ntpd`, `systemd-timesyncd`), a
  hypervisor time channel on a virtualised host, an operator's `date` or
  `hwclock --hctosys`, a second `phc2sys` instance started by hand, or a platform agent
  that syncs time as part of its own health checks. Two writers do not share a clock: each
  reads the other's correction as an error.
- **The hardware clock and the system clock together.** `ptp4l` grades the PHC against
  the master, so both moving in the same second puts the disturbance upstream of both —
  the reference stepped, or the PHC was reprogrammed.
- **The PHC with more than one writer.** A PHC disciplined from GNSS/PPS by `ts2phc` or
  another timing component must not simultaneously be independently disciplined by
  `ptp4l` unless that topology is deliberately designed to do so. Competing controllers can
  produce abrupt or repetitive PHC corrections that subsequently propagate to the system
  clock through `phc2sys`.
- **The device was reset.** A driver or firmware reset reprograms the PHC; the kernel log
  names the device and the reset in the same second, and the PHC may be re-registered.
- **Time stopped for the daemon but not for the clock.** A host that was suspended loses
  monotonic time while the hardware clock keeps running.

What separates the candidates:

- **When the other service last set the clock, not whether it is installed.** A running
  time client is not evidence; one that logged a step at that second is.
- **Size.** A movement close to a whole number of seconds, or to the current TAI−UTC
  offset, is a disagreement about the epoch or about the UTC offset rather than drift.
- **Repetition and direction.** The same size in the same direction at a fixed period is a
  service correcting a standing error again and again. Complaints that alternate, forward
  then backward within a second or two, are two writers taking turns, or measurements that
  are late and then early.

Two movements that are not this. A daemon that steps the clock it steers prints `s0` and
then `s1` and is reporting its own decision. A large offset that shrinks is the servo
working: the return is owned by whatever caused the departure.
