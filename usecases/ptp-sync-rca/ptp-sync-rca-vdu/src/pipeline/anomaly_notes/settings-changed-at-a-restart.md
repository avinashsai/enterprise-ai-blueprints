title: A daemon that came back with different settings
rules: config_changed
codes:
tags: domain, transport, delay, interval, priority, clientonly
---
A daemon that restarts with a different configuration was changed on purpose, by someone
or by something, and who did it is not a question a report can answer. The question it can
answer is whether the new settings still agree with the rest of the chain. A setting that
does not agree is a fault that prints no error of its own:

- **domainNumber.** A slave ignores every message outside its own domain. A mismatch reads
  as silence — no announce, no sync, the reference timing out — and never as a complaint
  about the domain.
- **Transport and delay mechanism.** The transport is layer 2, or UDP over IPv4 or IPv6;
  the delay mechanism is end-to-end or peer-to-peer. With the transport wrong, nothing
  arrives. With the delay mechanism wrong, Sync arrives but the delay measurement never
  completes, so the port cannot lock.
- **Message intervals.** A receipt timeout is a count of announce intervals. A slave whose
  configured interval is shorter than the rate its master sends at can declare a healthy
  reference lost. Compare the configured interval with the rate a capture measured.
- **Clock class, priorities, and client-only or slave-only mode.** These decide who wins
  the best-master contest. A station can make itself the master of its own segment.

Compare each changed key with what the capture and the master's announce say. A key that
changed and still agrees is only a change.
