title: A frequency correction at its limit
rules: frequency_railed, offset_out_of_budget
codes:
tags: oscillator, max_adj, ppb, phc, servo, temperature, gnss, ts2phc, clockcheck
---
A servo whose frequency adjustment sits at the maximum the hardware accepts has run out
of authority: it is asking for all the correction it can and the error is still there.
The value the clock will accept is a property of the device, so compare against the
adjustment limit the profile states and not against a round number.

Readings that rail:

- **A competing writer.** Two processes steering the same PHC fight each other; each
  sees the other's correction as an error and both end up at their limits. The common
  case is a PHC disciplined from GNSS/PPS (by `ts2phc` or a timing component) while
  `ptp4l` disciplines it too; `ptp4l` then also tends to print
  `clockcheck: clock jumped forward or running faster than expected!`.
- **The clock is not the one being measured.** The servo drives one PHC and the offsets
  come from another, so the correction never has an effect and winds to the limit. Two
  timebases in one deployment is the usual cause.
- **A real frequency error beyond the adjustment range.** Rare, and mostly means a
  reference that is itself wrong, or an oscillator well outside its specification —
  which temperature can produce in a station with a failed fan.

Railing plus a linear offset ramp is a frequency problem. Railing plus a noisy offset is
a loop problem. Neither can be settled from the log alone: what the clock is being asked
to follow, and by whom, has to be read from the hardware and from the processes that can
write it.
