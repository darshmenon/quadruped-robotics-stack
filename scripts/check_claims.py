#!/usr/bin/env python3
"""Check that the written claims still point at data: exit 1 if anything is stale.

1. docs/RESULTS.md equals what scripts/make_results.py generates from docs/data now.
2. Every docs/data/... path named in README.md, ROADMAP.md and docs/BENCHMARKS.md exists.

    python3 scripts/check_claims.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "ROADMAP.md", "docs/BENCHMARKS.md"]


def cited_paths(root=ROOT, docs=DOCS):
    """{path: [doc, ...]} of docs/data/ files named in the documents."""
    found = {}
    for d in docs:
        p = root / d
        if p.exists():
            for m in set(re.findall(r"docs/data/[A-Za-z0-9_./-]*[A-Za-z0-9_]", p.read_text())):
                found.setdefault(m, []).append(d)
    return found


def problems(root=ROOT, docs=DOCS):
    out = []
    for path, where in sorted(cited_paths(root, docs).items()):
        if not (root / path).exists():
            out.append(f"missing file {path} (cited in {', '.join(where)})")
    with tempfile.TemporaryDirectory() as t:
        gen = Path(t) / "RESULTS.md"
        subprocess.run([sys.executable, str(root / "scripts/make_results.py"), "--data", str(root / "docs/data"),
                        "--out", str(gen)], check=True, capture_output=True)
        cur = root / "docs/RESULTS.md"
        if not cur.exists() or cur.read_text() != gen.read_text():
            out.append("docs/RESULTS.md is out of date: run scripts/make_results.py")
    return out


if __name__ == "__main__":
    bad = problems()
    print("\n".join(bad) if bad else "claims check ok")
    sys.exit(1 if bad else 0)
