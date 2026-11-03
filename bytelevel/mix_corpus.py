"""The English + Python corpus of the chunking experiment (bytelevel/hnet.py, docs/byte_level.md), and two
out-of-domain code sets: tern (a language no tokenizer or model here has seen) and C.

    python -m bytelevel.mix_corpus WIKITEXT103_TRAIN.parquet OUTDIR

OUTDIR/mix.txt: wikitext-103 articles (~16 MB) and the Python 3.12 standard library (no tests; ~8 MB), shuffled
by document (seed 0) and joined by blank lines, so the 95% / 5% train / val cut of bytelevel/exp.py's load()
gives an in-domain val set of the same mix. OUTDIR/ood_tern.txt: 1 MB of the repo's .tern files;
OUTDIR/ood_c.txt: 512 KB of the C runtimes (tern/*.c). Both are shuffled by file and cut on a file boundary.
"""

import random
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEAD = re.compile(r"^ = [^=].* = \n$")


def wiki_articles(parquet, limit):
    import pyarrow.parquet as pq
    out, cur, n = [], [], 0
    for line in pq.read_table(parquet, columns=["text"]).column("text").to_pylist():
        if HEAD.match(line) and cur:
            a = "".join(cur).strip("\n").encode()
            out.append(a)
            n += len(a)
            cur = []
            if n >= limit:
                break
        cur.append(line)
    return out


def py_files(limit):
    root = Path(sys.base_prefix if (Path(sys.base_prefix) / "lib/python3.12").exists() else "/usr") / "lib/python3.12"
    out, n = [], 0
    for f in sorted(root.rglob("*.py")):
        if any(s in f.parts for s in ("test", "tests", "site-packages", "dist-packages", "idle_test")):
            continue
        b = f.read_bytes().strip(b"\n")
        if b and n < limit:
            out.append(b)
            n += len(b)
    return out


def repo_files(pattern, limit, seed):
    files = subprocess.run(["git", "ls-files", pattern], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    random.Random(seed).shuffle(files)
    out, n = [], 0
    for f in files:
        b = (REPO / f).read_bytes().strip(b"\n")
        if n + len(b) > limit:
            continue
        out.append(b)
        n += len(b)
    return b"\n\n".join(out)


def main():
    parquet, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    wiki, py = wiki_articles(parquet, 16 << 20), py_files(8 << 20)
    docs = wiki + py
    random.Random(0).shuffle(docs)
    (outdir / "mix.txt").write_bytes(b"\n\n".join(docs))
    (outdir / "ood_tern.txt").write_bytes(repo_files("*.tern", 1 << 20, 1))
    (outdir / "ood_c.txt").write_bytes(repo_files("tern/*.c", 512 << 10, 2))
    for f in ("mix.txt", "ood_tern.txt", "ood_c.txt"):
        print(f, (outdir / f).stat().st_size)
    print("wiki", sum(map(len, wiki)), "python", sum(map(len, py)), "docs", len(docs))


if __name__ == "__main__":
    main()
