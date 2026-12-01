title: A lock lost and regained again and again
rules: lock_flapping
codes:
tags: pdv, asymmetry, bmca, timestamp, faulty, flapping, driver, ice
---
A servo that repeatedly locks, loses lock, and locks again is seeing a disturbance large
enough that it cannot maintain its locked state. The fact that it can relock shows that the
clock is steerable, but does not by itself prove that the local clock or its control path
is fault-free. The period of the flapping, and the other measurements or state changes that
occur at the same time, help identify the source of the disturbance.

- **Measurements that jump.** A sudden change in network delay can disturb the offset
  measurement and, if sufficiently large, cause the servo to lose lock. Possible causes
  include a route or topology change, an upstream boundary or transparent clock changing
  state, or packet-delay variation caused by variable queuing that is not compensated by
  PTP. Compare the offset and path-delay behavior over the same interval. Correlated
  changes make the network path a strong suspect, although path delay alone does not prove
  the cause.
- **Two masters.** If BMCA repeatedly selects different masters, the slave may repeatedly
  re-synchronize as its selected parent changes. Look for changes in the parent/grandmaster
  identity and corresponding port-state transitions at each event. A packet capture can
  then be used to determine whether multiple masters are announcing themselves in the same
  PTP domain and why the selected master is changing.
- **Lost timestamps and the PTP device driver.** If a port does not receive a requested
  transmit timestamp within `tx_timestamp_timeout`, LinuxPTP can report errors such as
  "timed out while polling for tx timestamp," and the port can enter the FAULTY state
  before recovering according to its fault-recovery behavior. The PTP device driver is an
  important part of this path: delays or failures in delivering hardware timestamps from
  the NIC to the application can cause the same symptom (on Intel E8xx NICs, the `ice`
  driver). Investigate the NIC, PTP device driver, firmware, timestamping configuration,
  system load, and `tx_timestamp_timeout`. This symptom points first to the local
  timestamp-delivery path rather than ordinary network packet loss.
- **A servo that is not scheduled reliably.** If the daemon is delayed long enough to miss
  or significantly delay its normal measurement cycle, its next observation can contain a
  larger-than-normal error. If this repeats under system load, look for gaps or irregular
  intervals in the measurement cadence that coincide with the lock-loss events, together
  with CPU scheduling, interrupt, and system-load behavior.

One loss followed by a stable lock is not flapping. It is a single lock-loss event. The
most useful evidence is therefore the set of state transitions, measurements, errors, and
system events immediately surrounding that event.
