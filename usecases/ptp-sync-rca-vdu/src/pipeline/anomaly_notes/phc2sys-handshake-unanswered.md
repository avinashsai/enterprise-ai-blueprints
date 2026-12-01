title: A servo writing lines and producing no output
rules: samples_stopped
codes:
tags: uds, management, domainNumber, handshake, socket
---
This note applies only while `ptp4l` itself is locked and sampling: if `ptp4l` has no
samples, lost its master, or never locked, the handshake is not the fault and this note
does not apply. In that state a `phc2sys` that writes on schedule and produces nothing
gradeable is usually waiting for an answer it will never be sent.

Before `phc2sys -w` steers, it asks the `ptp4l` on this host, over the local management
interface and not the wire, whether it is synchronised, and `ptp4l` answers only requests
in its own domain. A `phc2sys` asking in a domain the local `ptp4l` is not in waits
forever, repeating `Waiting for ptp4l...` at its own interval and printing nothing else for
as long as it is left running. The same handshake is unanswered if the servo was pointed at
a management socket path no `ptp4l` is listening on, or if the local `ptp4l` was started
with management messages disabled. It is a basic configuration error and rare outside a
deliberate test.

The shape in the record: `writing_without_output_s` well above zero on a daemon whose
`siblings_producing` shows the other daemon still sampling. A daemon that simply stopped
has `writing_without_output_s` at or near zero, and this note is not about that.

None of the three can be separated by reading the log: nothing `phc2sys` prints names the
domain it asks in or the socket it asks on. The reachable finding is that the handshake is
unanswered, and the step that settles it is to compare the domain number and management
socket the two daemons were given.

The station around it looks healthy, and the network side genuinely is: `ptp4l` locks,
samples, and holds its offset inside budget throughout, and its own numbers are the
evidence for that. What is wrong is that the operating system's clock is no longer being
steered by anybody, so it drifts at the rate of the host's own oscillator with no PTP fault
to show for it.

Two readings to avoid. A line repeated at a steady rate is not a daemon making progress; it
can be the same unanswered question asked again. And a servo in this state cannot be cited
as evidence about the system clock's offset in either direction — it has measured nothing
since it stopped, so that clock is unmeasured rather than good.
