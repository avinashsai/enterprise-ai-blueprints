title: A daemon following a different grandmaster
rules: master_changed
codes:
tags: bmca, clockclass, announce, grandmaster, priority, gnss
---
The best master clock algorithm compares the datasets in the announces it hears and follows
the best, so the choice changes only when a dataset did: the chosen master announced
something worse, stopped being heard, or a better one appeared. A tie is broken by identity
and is stable, so a choice that alternates is not a tie.

The default order is priority1, clockClass, clockAccuracy, variance, priority2, identity;
the telecom profiles use their own order and add a local priority.

- **The master degraded.** A grandmaster losing its satellite reference announces a worse
  clockClass as it enters holdover, and a better-placed clock wins. The previous master is
  still announcing, now with the worse class.
- **The master went quiet.** Its announces stopped arriving for the announce receipt
  timeout — the master stopped, the path dropped them, a VLAN or multicast filter changed —
  and the next best was chosen. A capture has only one master left.
- **A better clock appeared, or a priority changed.** A new clock in the domain, or an
  operator's change of priority1 or priority2, reorders the list with nothing degraded.
- **The change is upstream.** The identity printed is the grandmaster's, not the parent
  port's: a boundary clock upstream switching its own reference changes the grandmaster
  this station follows while its parent stays the same port.

A choice that alternates between two masters is one of them intermittently looking worse or
intermittently not being heard, and each switch pulls the servo in again.

What separates them: the announce contents from both masters before and after, from a
capture or from the daemon's parent dataset; whether the previous master is still heard;
port state changes in the same seconds; and whether the parent port identity changed with
the grandmaster.
