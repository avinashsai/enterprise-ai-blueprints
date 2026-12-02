# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Stage 4: the only stage allowed to have an opinion.

    kb         retrieval over PTP notes somebody wrote down, as files
    mediator   the loopback: the analyst asking the station for two more measurements
    analyst    the model stage, and the report that exists when no model answers
    report     the deliverable, as markdown an engineer can read at 3 a.m.

Everything before this stage refuses to guess. This one guesses, and the design is
about making that safe to read: a cause carries citations, a citation carries where it
came from, and a statement supported only by somebody else's ticket can never be
presented as a measurement of this station.

It also carries the detector's grade beside its own. The deterministic grade is
reproducible and the opinion is not, so a disagreement is recorded as a disagreement
rather than by overwriting the number that can be checked.
"""

__all__ = ()
