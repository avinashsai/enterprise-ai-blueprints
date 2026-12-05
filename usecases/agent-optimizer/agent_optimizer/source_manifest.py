# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A content manifest of the source a driver image (or a slot image) was built from.

  python -m agent_optimizer.source_manifest [--out FILE] [--archive FILE.tgz] LOGICAL=PATH [LOGICAL=PATH ...]

Each LOGICAL=PATH maps a logical source path (as in the repository, e.g. usecases/banking-assistant/src)
to where the files are on this machine (the checkout, or the copy inside an image), so the same source gives the
same manifest on the host and in the image. A PATH may be a file or a directory (walked recursively).
Skipped: __pycache__ directories and *.pyc files (generated at run time).
Output (JSON): {"schema", "files": [[logical path, sha256], ...] sorted, "n_files", "tree_sha256"}; tree_sha256 =
sha256 over the lines "<sha256>  <logical path>\\n" in path order. --archive writes the listed files (logical
paths) to a gzip tar, so a reader can obtain the identified content, not only its digest. Standard library only."""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

SCHEMA = "agent-optimizer-source/1"


def _skip(p):
    return "__pycache__" in p.parts or p.suffix == ".pyc"


def collect(pairs):
    """pairs: [(logical, physical Path)] -> sorted [(logical path, physical Path)]."""
    out = {}
    for logical, phys in pairs:
        phys = Path(phys)
        if not phys.exists():
            raise SystemExit(f"{phys}: does not exist")
        files = [phys] if phys.is_file() else sorted(f for f in phys.rglob("*") if f.is_file())
        for f in files:
            rel = Path(logical) if phys.is_file() else Path(logical) / f.relative_to(phys)
            if _skip(rel):
                continue
            key = rel.as_posix()
            if key in out:
                raise SystemExit(f"{key}: listed twice")
            out[key] = f
    return sorted(out.items())


def manifest(pairs):
    files = [[k, hashlib.sha256(f.read_bytes()).hexdigest()] for k, f in collect(pairs)]
    tree = hashlib.sha256("".join(f"{s}  {k}\n" for k, s in files).encode()).hexdigest()
    return {"schema": SCHEMA, "files": files, "n_files": len(files), "tree_sha256": tree}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="LOGICAL=PATH")
    ap.add_argument("--out")
    ap.add_argument("--archive")
    a = ap.parse_args(argv)
    pairs = []
    for x in a.pairs:
        if "=" not in x:
            raise SystemExit(f"{x}: expected LOGICAL=PATH")
        pairs.append(tuple(x.split("=", 1)))
    m = manifest(pairs)
    text = json.dumps(m, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text)
    if a.archive:
        with tarfile.open(a.archive, "w:gz") as t:
            for k, f in collect(pairs):
                t.add(str(f), arcname=k, recursive=False)
    print(f"{m['n_files']} files, tree {m['tree_sha256']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
