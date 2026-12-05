# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the source identity (agent_optimizer/source_manifest.py, measure.source_identity, the report line).
  - the same content under two physical roots -> the same manifest (a checkout == the copy in an image);
    __pycache__ / *.pyc are skipped
  - one changed byte, an added file or a renamed file -> a different tree hash
  - --archive holds exactly the listed files under their logical paths, byte for byte
  - a path listed twice, a missing path -> refused
  - measure.source_identity: the identity from a manifest; no manifest -> None; the report prints the tree hash,
    or NOT RECORDED
  - the driver CLI (deploy / measure / report) imports the Python standard library only
Run from usecases/agent-optimizer:  python3 -B tests/test_source_manifest.py"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT)]
from agent_optimizer import source_manifest as sm  # noqa: E402
from agent_optimizer import report  # noqa: E402
from agent_optimizer.measure import source_identity  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   {str(detail)[:900]}"), flush=True)


def tree(root):
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("print('a')\n")
    (root / "pkg" / "sub" / "b.json").write_text('{"b": 1}\n')
    (root / "Dockerfile").write_text("FROM x\n")
    return [("src/pkg", root / "pkg"), ("deploy/Dockerfile", root / "Dockerfile")]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ao-src-"))
    host, img = tmp / "host", tmp / "img"
    ph = tree(host)
    shutil.copytree(host, img)
    (img / "pkg" / "__pycache__").mkdir()
    (img / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\0")
    (img / "pkg" / "sub" / "c.pyc").write_bytes(b"\0")
    pi = [("src/pkg", img / "pkg"), ("deploy/Dockerfile", img / "Dockerfile")]
    mh, mi = sm.manifest(ph), sm.manifest(pi)
    check("the same content under two roots -> the same manifest; caches skipped; 3 files",
          mh == mi and mh["n_files"] == 3 and [f[0] for f in mh["files"]]
          == ["deploy/Dockerfile", "src/pkg/a.py", "src/pkg/sub/b.json"], (mh, mi))
    lines = "".join(f"{s}  {k}\n" for k, s in mh["files"])
    check("tree_sha256 = sha256 of the '<sha256>  <path>' lines", mh["tree_sha256"]
          == hashlib.sha256(lines.encode()).hexdigest())

    changed = {}
    (img / "pkg" / "a.py").write_text("print('A')\n")
    changed["byte"] = sm.manifest(pi)["tree_sha256"]
    (img / "pkg" / "a.py").write_text("print('a')\n")
    (img / "pkg" / "new.py").write_text("")
    changed["added"] = sm.manifest(pi)["tree_sha256"]
    (img / "pkg" / "new.py").unlink()
    (img / "pkg" / "sub" / "b.json").rename(img / "pkg" / "sub" / "b2.json")
    changed["renamed"] = sm.manifest(pi)["tree_sha256"]
    (img / "pkg" / "sub" / "b2.json").rename(img / "pkg" / "sub" / "b.json")
    check("a changed byte / an added file / a renamed file -> a different tree hash; restored -> the same",
          all(v != mh["tree_sha256"] for v in changed.values()) and len(set(changed.values())) == 3
          and sm.manifest(pi)["tree_sha256"] == mh["tree_sha256"], changed)

    arc = tmp / "src.tgz"
    out = tmp / "m.json"
    rc = sm.main(["--out", str(out), "--archive", str(arc)] + [f"{k}={v}" for k, v in pi])
    with tarfile.open(arc) as t:
        names = sorted(m.name for m in t.getmembers())
        same = all(hashlib.sha256(t.extractfile(k).read()).hexdigest() == s for k, s in mh["files"])
    check("--archive: exactly the listed files under their logical paths, byte for byte; --out = the manifest",
          rc == 0 and names == [f[0] for f in mh["files"]] and same and json.loads(out.read_text()) == mh, names)

    refused = []
    for pairs in ([("src/pkg", img / "pkg"), ("src/pkg/a.py", img / "pkg" / "a.py")], [("x", tmp / "missing")]):
        try:
            sm.manifest(pairs)
        except SystemExit:
            refused.append(True)
    check("a path listed twice and a missing path are refused", refused == [True, True])

    ident, full = source_identity(out)
    none = source_identity(tmp / "nope.json")
    rep = {"blueprint": "b", "measure_run": "r", "run_kind": "calibration", "images": {}, "levels": {},
           "provenance": {"arms": {}, "deployed": {}}}
    t_with = report.text({**rep, "source": ident})
    t_without = report.text({**rep, "source": None})
    check("source_identity from a manifest (no manifest -> None); the report prints the tree hash or NOT RECORDED",
          ident == {"schema": sm.SCHEMA, "tree_sha256": mh["tree_sha256"], "n_files": 3} and full == mh
          and none == (None, None) and f"driver source: tree {mh['tree_sha256']} (3 files)" in t_with
          and "driver source: NOT RECORDED" in t_without, (ident, t_with[:300]))

    code = ("import sys\n"
            "from agent_optimizer import cli, cluster, kube, measure, report\n"
            "files = [str(getattr(m, '__file__', None) or '') for n, m in list(sys.modules.items()) if n != 'sitecustomize']\n"
            "extra = sorted(f for f in files if 'site-packages' in f or 'dist-packages' in f)\n"
            "assert not extra, extra\n"
            "print('ok')")
    p = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
    check("the driver CLI and its cluster modules import the Python standard library only",
          p.returncode == 0 and p.stdout.strip() == "ok", p.stderr[-600:])

    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
