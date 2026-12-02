title: Log lines that no parser recognised
rules:
codes: unrecognised_format
tags: journald, syslog, ingest, prefix, container, cri
---
When most of a log does not parse, nothing that follows in the record is about the
station. It is about the input, and the report must say so plainly rather than reporting
a healthy station.

The formats that break naive parsers, all of them carrying the same content:

- Native linuxptp on stdout: `ptp4l[1234.567]: master offset ...`
- Through journald or syslog: `host ptp4l: [1234.567] master offset ...` — the process
  name and the bracket are separated, and a regex anchored on `ptp4l[` matches nothing.
- Container runtime logs, which prefix every line with an RFC3339 timestamp and a stream
  name before any of the above, for example:
  `2026-10-12T11:37:14.209118123Z stdout F ptp4l[314305.872]: master offset 3 s2 freq +100 path delay 22`

More formats will come — other collectors, other runtimes, structured (JSON) logging — and
each one is a new prefix around the same linuxptp line.

The failure is silent and expensive: a very large capture parses to nothing, every rule
abstains, and a reader who does not notice the abstention code sees a record with no
findings and concludes the station is fine. Coverage has to be measured — what fraction
of lines produced a known event — and a low fraction has to become a stated code rather
than an absence.

Note that the stamps in a linuxptp line are seconds since boot, not a date. A parser
that expects a date will also reject every line.
