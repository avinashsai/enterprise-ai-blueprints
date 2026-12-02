title: Telling holdover drift from a servo fault
rules: offset_out_of_budget, reference_lost, lock_lost
codes: never_locked
tags: oscillator, holdover, drift, ppb, tcxo, ocxo, dpll
---
When the reference goes away the local oscillator keeps the time, and the error grows in
a shape that identifies holdover.

- **The frequency correction stops changing.** The servo has nothing to steer by, so it
  holds the last correction it had.
- **The offset grows close to linearly.** The slope in ns/s is the oscillator's frequency
  error in parts per billion: 100 ns/s is 100 ppb. A TCXO under a few degrees of
  temperature change drifts tens to hundreds of ppb; an OCXO an order of magnitude less.
  A linear ramp with a steady frequency is the reference being gone, not the clock being
  broken.
- **The reference loss comes first.** A timeout on the slave port, a master that
  announced a holdover clockClass, or a DPLL that left lock is in the same seconds as the
  start of the ramp; the DPLL's own state (locked, holdover, free-running) and its selected
  reference say which.

An offset that oscillates or overshoots while the correction moves with it is not holdover
but a loop fed bad measurements, and an offset that jumps and stays is a step from another
writer or a reset — both have notes of their own.

Holdover is not by itself a fault of the station. It is the station keeping time as
designed while its input is missing, and the report should say which of the two it is.
