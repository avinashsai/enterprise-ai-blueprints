title: A transmit timestamp that never came back
rules: tx_timestamp_timeout
codes:
tags: hwtstamp, driver, firmware, timestamp, nic
---
Each PTP event message a port sends needs its hardware transmit timestamp, which the driver
hands back through the socket's error queue. linuxptp waits `tx_timestamp_timeout` for it
(10 ms by default), then logs "timed out while polling for tx timestamp" and faults the
port, which returns after `fault_reset_interval`.

Without the timestamp a slave loses its delay measurement and a two-step master cannot send
its Follow_Up. Where the timestamp was lost:

- **The NIC or the driver did not deliver.** Some NICs can hold only a few outstanding
  transmit timestamps per port; a second process timestamping on the same port — another
  PTP instance, any tool that reconfigures the interface's hardware timestamping — takes
  the slots or changes the configuration underneath. Driver and firmware defects produce
  the same message, which linuxptp itself names as the likely cause.
- **The host collected it too late.** The driver retrieves timestamps in an interrupt
  handler or a kernel thread. If that thread is not scheduled — a real-time task starving
  it, a busy core, deep idle states on the core that services the interrupt — the timestamp
  arrives after the timeout although the NIC took it on time.
- **The timeout is too tight for this hardware.** Some NICs routinely need more than 1 ms,
  and a station configured below what its NIC needs loses timestamps under any load.

Occasional timeouts with the port back within seconds degrade time quietly; timeouts on
every message keep the port FAULTY and the station has no PTP at all.

What separates them: the driver's own timestamp counters in `ethtool -S`, which count
skipped and timed-out timestamps where the driver keeps them; other processes using hardware
timestamps on the same port; the host's load and the scheduling of the driver's kernel
threads; and the kernel log for driver or firmware messages at the same seconds.
