# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A simulated base station, for watching the pipeline work without one.

Nothing in here is evidence about a real station, and every document a simulated station
produces says so: its profile's id starts with ``simulated/`` (``SIMULATED_PREFIX``), and
the wall and the report name it SIMULATED wherever they name the station.

WHAT IS SIMULATED, AND WHAT IS NOT. One model of a station — a grandmaster on the wire,
the two daemons, the NIC, the DPLLs, the host — is the single source of two outputs: the
daemons' log lines, which the station's ordinary feed tails, and the answer to every
command and file read the evidence tools make, served behind the ``Host`` seam
(``sim.host.SimHost``). Everything above that seam is the pipeline as deployed: the
detector, the planner, the evidence agent, the tool server and its scope ceiling, the
shipper, the tunnel, the analyst and its loopback. A measurement the analyst asks for
during an incident is rendered from the model at that moment, so it agrees with the log
for the same reason a real station's would: both describe one state.

The faults are mutations of that state, and they are offered under the menu's own names
(``pipeline.perturb``) so that a simulated run and a run on the reference station can be
read side by side. Only what this package models is offered: today m05, ptp4l restarted
in a domain its grandmaster does not serve.
"""

import re
from typing import Optional

#: The line the simulator writes into the station's feed when its daemons start or stop,
#: in its own file (``control.log``), so it reaches the station in order with the
#: daemons' lines. Honoured only by a station started with ``--sim-control``: on a real
#: station nothing writes it, and nothing reads it.
_MARKER = re.compile(r"^np-sim\[\d+(?:\.\d+)?\]: SIMULATION (?P<what>start|stop)\b")


def sim_marker(line: str) -> Optional[str]:
    """``"start"`` or ``"stop"`` for the simulator's own feed line, else ``None``."""
    found = _MARKER.match(line.strip())
    return found.group("what") if found else None


#: What a simulated station's profile id starts with. Read by the wall and the report:
#: the one field every record already carries that says which station profile wrote it.
SIMULATED_PREFIX = "simulated/"


def is_simulated(profile_id: str) -> bool:
    return str(profile_id or "").startswith(SIMULATED_PREFIX)
