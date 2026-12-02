title: A daemon that restarted during the window
rules: daemon_restarted, samples_stopped, process_absent
codes: no_samples
tags: systemd, socket, domain, restart, first_step_threshold
---
A daemon whose start time falls inside the incident window was restarted during the
incident. That changes how measurements on either side of the boundary should be
interpreted, because the process's servo state was reinitialized. The restart itself does
not establish why the previous instance exited: it may have crashed, been killed, been
stopped, or been deliberately restarted.

What to expect after a restart of phc2sys or ptp4l:

- **Initial offsets may be larger** and should be treated as acquisition/recovery data
  rather than steady-state data. For phc2sys, whether the clock is stepped depends on its
  configuration. `first_step_threshold` (`-F`) applies only to the first update; its
  default is 20 µs, while a value of zero disables the initial step. If the clock is not
  stepped, the servo must remove the offset by frequency adjustment, so recovery can take
  appreciable time depending on the initial offset and available correction. A report
  should therefore distinguish restart/acquisition behavior from steady-state performance.
- **When phc2sys is operating through ptp4l, verify that it is connected to the intended
  ptp4l instance and domain.** phc2sys uses the ptp4l management interface for automatic
  configuration and clock/port-state information. With multiple ptp4l instances, their
  management configuration and socket paths must therefore be checked explicitly rather
  than assuming that phc2sys is observing the intended instance.
- **systemd provides strong evidence for a restart.** `NRestarts` can establish that
  systemd restarted the service, while the service's start timestamp can be correlated with
  the daemon's monotonic log timestamps. Use this evidence to mark a restart boundary
  rather than interpreting the discontinuity as servo behavior.

**Correlate gaps across services.** A gap in one daemon's output while related daemons
continue logging points toward that process or its logging path. A simultaneous gap across
all relevant processes suggests a system-wide or logging-path event and should be
distinguished from a PTP synchronization fault — without ruling one out: some deployments
stop logging precisely when synchronisation stops.
