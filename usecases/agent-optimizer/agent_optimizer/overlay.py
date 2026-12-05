# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The blueprint overlay: the agent optimizer's additions to a blueprint, kept in this use case.

The banking-assistant and customer-support-agent folders stay as they are. overlay/<blueprint>/ holds the files the
optimizer adds or replaces (harness loading, the evaluation control listener, the slot chart values and the slot
options of deploy.sh). BASE.json lists every overlay file: for a replaced file the sha256 of the blueprint file it was
made from, for an added file null. prepare() copies the blueprint folder and applies the overlay:
  OUT/usecases/<blueprint>/   the blueprint with the overlay (deploy.sh, helm-chart/, src/)
  OUT/scripts/                the repository's shared scripts, which deploy.sh sources from ../../scripts
A replaced file whose blueprint file has changed, or an added file that the blueprint now has, is refused: the
overlay must then be brought up to date with the blueprint.
  python -m agent_optimizer.overlay BLUEPRINT --out DIR      prints the prepared blueprint directory"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOL_ROOT.parent.parent
OVERLAY = TOOL_ROOT / "overlay"
BLUEPRINTS = ("banking-assistant", "customer-support-agent")
_SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


class OverlayError(Exception):
    pass


def check(blueprint, repo_root=REPO_ROOT):
    """-> the overlay's file list; raises OverlayError when the blueprint no longer matches the overlay's base."""
    if blueprint not in BLUEPRINTS:
        raise OverlayError(f"no overlay for {blueprint!r}")
    base = json.loads((OVERLAY / blueprint / "BASE.json").read_text())["files"]
    bp_dir = Path(repo_root) / "usecases" / blueprint
    bad = []
    for rel, sha in base.items():
        if not (OVERLAY / blueprint / rel).is_file():
            bad.append(f"{rel}: missing in the overlay")
        target = bp_dir / rel
        if sha is None and target.exists():
            bad.append(f"{rel}: the blueprint has this file now")
        elif sha is not None and (not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != sha):
            bad.append(f"{rel}: the blueprint file changed")
    if bad:
        raise OverlayError(f"overlay of {blueprint} does not match the blueprint: " + "; ".join(bad))
    return sorted(base)


def prepare(blueprint, out, repo_root=REPO_ROOT):
    """Copy the blueprint and apply the overlay under OUT (which must not exist). -> OUT/usecases/<blueprint>."""
    files = check(blueprint, repo_root)
    out = Path(out)
    if out.exists():
        raise OverlayError(f"{out} exists (prepare writes a new directory)")
    dst = out / "usecases" / blueprint
    shutil.copytree(Path(repo_root) / "usecases" / blueprint, dst, ignore=_SKIP)
    shutil.copytree(Path(repo_root) / "scripts", out / "scripts", ignore=_SKIP)
    for rel in files:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OVERLAY / blueprint / rel, dst / rel)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agent_optimizer.overlay")
    ap.add_argument("blueprint", choices=BLUEPRINTS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        print(prepare(a.blueprint, a.out))
    except OverlayError as e:
        raise SystemExit(str(e)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
