title: A frequency correction that moved
rules: frequency_changed
codes:
tags: oscillator, temperature, holdover, synce, dpll, ppb
---
A locked servo's steady-state frequency correction is an estimate of the frequency
difference between the clock it is steering and the reference it is following. A new
steady value means one of the two changed frequency; a wider spread means the servo is
chasing measurements it cannot hold still. The offsets can stay in budget throughout,
because absorbing a frequency change is what a servo is for.

What else moved in the same minutes says which one it was:

- **The local oscillator.** A crystal's frequency follows its temperature: fans changing
  speed, a load step on the board, airflow in the rack. It moves over minutes, not seconds,
  and comes back when the temperature does. A clock disciplined by a DPLL (SyncE or an
  external reference) moves from the second the DPLL changes reference or leaves lock.
- **The reference.** A grandmaster in holdover drifts at its own oscillator's rate; a new
  grandmaster runs at a different frequency; a boundary clock upstream re-locking passes
  its servo's movement on. Every clock following it moves, and a change of master is
  recorded as a finding of its own.
- **What a follower follows.** `phc2sys` measures the system clock against a PHC that
  `ptp4l` steers, so its correction moves whenever `ptp4l` moves the PHC's frequency. A
  follower moving with its leader is the leader's change; a follower moving alone is its
  own clock's.
- **Another writer.** A second service adjusting the same clock's frequency — an NTP client
  on the system clock, a tool on the PHC — changes the correction the servo has to apply.
  linuxptp versions whose sanity check reads the frequency back warn "clock frequency
  changed unexpectedly", which is a clock-jump finding as well.

What separates them: whether it coincides with a change of master; whether both daemons
moved or only the follower; check the DPLL's lock state and selected reference, and compare
the shape of the change. A sudden step suggests a discrete event such as a reference or
control-state change, while a slow ramp is more consistent with gradual oscillator or
environmental change.
