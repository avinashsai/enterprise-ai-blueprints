# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the blueprint overlay (agent_optimizer/overlay.py):
  - both overlays match this repository's blueprints; prepare() gives the blueprint with every overlay file
    applied byte for byte, and every other blueprint file unchanged
  - a blueprint file that an overlay file replaces has changed -> refused
  - the blueprint now has a file that the overlay adds -> refused
  - prepare() into an existing directory -> refused
Run from usecases/agent-optimizer:  python3 -B tests/test_overlay.py"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT)]
from agent_optimizer import overlay  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:600]}"), flush=True)


def files(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in Path(d).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


def fake_repo(tmp, bp, tag):
    repo = Path(tmp) / f"repo-{bp}-{tag}"
    shutil.copytree(overlay.REPO_ROOT / "usecases" / bp, repo / "usecases" / bp,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(overlay.REPO_ROOT / "scripts", repo / "scripts")
    return repo


def main():
    tmp = tempfile.mkdtemp(prefix="ao-overlay-test-")
    for bp in overlay.BLUEPRINTS:
        base = json.loads((overlay.OVERLAY / bp / "BASE.json").read_text())["files"]
        out = overlay.prepare(bp, Path(tmp) / f"out-{bp}")
        got, orig = files(out), files(overlay.REPO_ROOT / "usecases" / bp)
        ov = {rel: (overlay.OVERLAY / bp / rel).read_bytes() for rel in base}
        same = all(got.get(k) == v for k, v in orig.items() if k not in ov)
        check(f"{bp}: the overlay matches the blueprint; the prepared copy = the blueprint with the {len(ov)} overlay "
              "files, everything else unchanged; the shared scripts are next to it",
              all(got.get(k) == v for k, v in ov.items()) and same and set(got) == set(orig) | set(ov)
              and (out.parent.parent / "scripts" / "toolkit-manager-lib.sh").is_file(), sorted(set(got) ^ set(orig)))

        replaced = next(rel for rel, sha in base.items() if sha is not None)
        repo = fake_repo(tmp, bp, "changed")
        with open(repo / "usecases" / bp / replaced, "a") as f:
            f.write("\n# changed\n")
        try:
            overlay.check(bp, repo)
            err = None
        except overlay.OverlayError as e:
            err = str(e)
        check(f"{bp}: a changed blueprint file under an overlay file is refused", err and replaced in err, err)

        added = next(rel for rel, sha in base.items() if sha is None)
        repo = fake_repo(tmp, bp, "added")
        (repo / "usecases" / bp / added).parent.mkdir(parents=True, exist_ok=True)
        (repo / "usecases" / bp / added).write_text("# the blueprint's own file\n")
        try:
            overlay.check(bp, repo)
            err = None
        except overlay.OverlayError as e:
            err = str(e)
        check(f"{bp}: a blueprint that now has a file the overlay adds is refused", err and added in err, err)

    try:
        overlay.prepare(overlay.BLUEPRINTS[0], Path(tmp) / f"out-{overlay.BLUEPRINTS[0]}")
        err = None
    except overlay.OverlayError as e:
        err = str(e)
    check("prepare into an existing directory is refused", err and "exists" in err, err)
    shutil.rmtree(tmp, ignore_errors=True)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
