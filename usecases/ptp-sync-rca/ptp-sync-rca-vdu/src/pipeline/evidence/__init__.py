# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Stage 2: turning a detector's open questions into read-only measurements.

    host         the only module that starts a process; LocalHost or a fixture
    toolserver   the allowlist, the argument check, the scope check, the time bound
    tools        what may be measured, each returning a summary and not a dump
    plan         abstention or rule -> tool call, as a table, with no model in it
    agent        an optional model stage that may add a few calls, fail-open
    collect      running a plan into one EvidenceBundle
    mcp          the same tools in their own process, over MCP, with a scope ceiling

This stage runs on the base station and is the only one that touches the machine. Its
whole design is a refusal: read-only commands, from a fixed list, with validated
arguments, bounded in time, scrubbed on the way out. A stage that can measure anything
is a stage nobody can safely run on a live station.
"""

from . import tools as _tools          # noqa: F401 - see below

# Importing ``tools`` here is the registration: the tools add themselves to the
# toolserver's registry when their module is imported, and an empty registry does not
# fail — it denies every planned call with "not on the allowlist" and produces a record
# that looks like a locked-down station. Whoever uses this stage gets the tools with it.

__all__ = ()
