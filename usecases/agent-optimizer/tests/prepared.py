# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The blueprints with the agent optimizer overlay, prepared once per test process in a temporary directory."""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_optimizer import overlay  # noqa: E402

_ROOT = Path(tempfile.mkdtemp(prefix="ao-overlay-"))
atexit.register(shutil.rmtree, _ROOT, True)
_DIRS = {}


def blueprint_dir(bp):
    """-> the prepared usecases/<bp> directory (deploy.sh, helm-chart/, src/)."""
    if bp not in _DIRS:
        _DIRS[bp] = overlay.prepare(bp, _ROOT / bp)
    return _DIRS[bp]


def src(bp):
    return blueprint_dir(bp) / "src"
