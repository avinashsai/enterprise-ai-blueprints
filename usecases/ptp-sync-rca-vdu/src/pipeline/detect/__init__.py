# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Stage 1: station logs to observations, deterministically.

    profile    what this site is: daemons, budgets, rates, thresholds
    ptp_log    text to structured records, prefix-robust, counting what it missed
    window     the recent past of one daemon, and of the station
    rules      one function per measurable fault, registered in RULES
    detector   incident lifecycle: when to speak, and what to send

No model runs in this stage. Its output is the only thing downstream may treat as a
measurement of the station.
"""

__all__ = ()
