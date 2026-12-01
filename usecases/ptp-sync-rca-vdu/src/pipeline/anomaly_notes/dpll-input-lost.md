title: A DPLL out of its normal state: lost input, reconfiguration, or a consequence
rules: dpll_lock_changed
codes: dpll_feed_silent
tags: dpll, holdover, 1pps, pin, zl3073x, clock tree, sdp
---
A DPLL leaves lock when the input it follows stops qualifying, and holdover means it is
running on its own memory of that input. What matters is why the input went away, and
the first test is where the input comes from.

- **The input is this station's own PHC output** (a 1 PPS or 1 kHz from an SDP pin of the
  slave's PHC). Then the DPLL is downstream of the PTP servo: a servo that steps or slews
  the PHC moves that pulse, and the DPLL drops it. A holdover that starts after the PTP
  findings, or within a minute of a daemon restart that re-arms the pin outputs, is a
  consequence of the timing fault, not its cause.
- **Nothing on the PTP side moved.** The servo is in budget, no daemon restarted, and the
  DPLL still lost its input. Then the input itself failed or was taken away: a cable, a
  GNSS receiver, an SDP output that stopped, or somebody's `dpll pin set`.
- **The pin's own settings changed** (state, priority, direction): that is a
  reconfiguration, the clock-tree equivalent of a changed domain number. The pin table
  against the station's healthy baseline says which pin and to what.
- **The kernel logged a driver or DPLL event at the same moment**: a NIC or DPLL reset
  takes every input with it, and the inputs come back in their default state.

A DPLL that is in holdover by design (its inputs disconnected on purpose) is not this:
the station profile declares that state normal, and only a change from it is graded.
