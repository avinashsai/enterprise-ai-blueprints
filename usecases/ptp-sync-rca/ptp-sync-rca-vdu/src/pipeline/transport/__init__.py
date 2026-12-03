# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Stage 3: getting documents off the station, and keeping them where they land.

    store      one directory per incident; the filename is the identity
    shipper    station side: send now, spool on failure, flush later
    receiver   analyst side: decode, check the schema, write to the store
    http       one small server that can play either role
    wire       the message shape both sides agree on

The design assumption is that the link fails. A base station is behind a link that
drops, a proxy that returns 413, and a maintenance window nobody told the monitor
about, so nothing here treats a successful send as normal: an incident is written down
before it is sent, sending is retryable, and a delivery that arrives twice must land
exactly once. That last property comes from naming — the store's filename is derived
from the document's identity, so a re-delivery overwrites itself instead of
accumulating a second copy of the same fault.
"""

__all__ = ()
