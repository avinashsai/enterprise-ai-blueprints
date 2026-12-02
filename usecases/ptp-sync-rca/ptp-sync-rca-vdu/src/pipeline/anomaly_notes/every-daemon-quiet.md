title: Every daemon quiet at the same moment
rules: station_silent
codes:
tags: journald, rsyslog, ratelimit, starvation, suspend, stopped, container, operator
---
When every PTP daemon on a host stops writing in the same second, look first at what is
common to them — the path their lines travel and the machine they run on — but do not rule
out the time itself. Some deployments stop writing PTP lines precisely when
synchronisation stops: an operator-managed linuxptp (for example the PTP operator on
OpenShift) can stop filing its log when it no longer receives sync information, and that
silence is then a PTP fault seen through its logging.

Daemons that lose their reference in the ordinary way usually say so first: `ptp4l` prints
the timeout and its port's state change before its offsets stop, and `phc2sys` keeps
comparing two local clocks that are both still there. A silence with none of those lines
before it is more often the log path or the machine.

What separates the candidates:

- **The log path.** journald cuts off a unit that writes faster than its rate limit, and
  says so in a `Suppressed N messages` line of its own. A full or read-only filesystem
  stops a file log. A log reader that died can leave a writer blocked, or its lines
  dropped. In all three the clocks are still disciplined. Ask a daemon over its management
  socket: small offsets in its answer put the fault in the record, not in the time.
- **The machine.** A host starved of CPU (a real-time task above the daemons' priority,
  an interrupt storm), a paused virtual machine, or a process group stopped by a signal.
  The processes exist and do not run. Their scheduler state tells which:
  - `T` means stopped by a signal;
  - `R` at every look means runnable and not getting, or not giving back, a CPU;
  - `S` is the ordinary state of a daemon waiting for its next packet or timer, and says
    nothing about a fault.
  Load, run-queue length and the kernel log at that second separate the rest.
- **Everything restarted.** A unit or a container that owns both daemons takes both down
  together, and the processes' start times then fall inside the window.
- **The synchronisation itself.** Where the logging is tied to the sync state, the wire
  (is the master still transmitting, does the port still receive) and the daemon's
  management answers decide whether the time was lost or only its record.

The first offsets after the silence are a test. A servo that kept running comes back with
offsets as small as before the gap. One that did not run comes back to a clock that
drifted for the whole gap.
