# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""An anomaly-report pipeline for a PTP-synchronised base station.

Four stages, each a package, connected only by the documents in ``contracts``:

    detect     station logs -> Observation        (deterministic, no model)
    evidence   Observation  -> EvidenceBundle     (read-only tools on the station)
    transport  documents    -> one store          (ship, merge, serve detail)
    rca        everything   -> Report             (a model, plus a knowledge base)

Deliberately no re-exports here. The stages import each other's modules by path, so
reading an import tells you which stage a dependency crosses, and a subpackage can be
imported without dragging the other three in. It also keeps the generated guide from
cycling back through the detector it describes.
"""

__all__ = ()
