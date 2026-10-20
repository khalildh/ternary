"""A ~100 MB English book corpus from cloned GITenberg repositories (docs/byte_level.md, "Ternary tree heads").

The cloud container that ran the tree-head study could not reach huggingface.co (FineWeb-Edu, TinyStories), but
could clone from github.com; the GITenberg organization keeps one Project Gutenberg book per repository. Clone the
plain-text files of some of them (shallow, sparse), e.g.

    git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/GITenberg/Moby-Dick--Or-The-Whale_2701.git DIR/Moby-Dick--Or-The-Whale_2701
    git -C DIR/... sparse-checkout set --no-cone '/*.txt' && git -C DIR/... checkout

then build the corpus (one text per repository, the Project Gutenberg header and license cut off, books in a fixed
pseudo-random order so the held-out last 5% is a few whole books):

    python -m bytelevel.gutenberg_corpus DIR OUT.txt [--max_mb 100]

The study's corpus is the 201 books of bytelevel/results/factored/gutenberg_books.txt, in that order (101,869,965
bytes; sha256 in bytelevel/results/factored/corpus.json). To rebuild it exactly (cloning needs git, hence Python):

    python -m bytelevel.gutenberg_corpus DIR OUT.txt --list bytelevel/results/factored/gutenberg_books.txt --clone
"""

import argparse, hashlib, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG|End of (the )?Project Gutenberg", re.I)


def book_text(repo):
    """The book's text: <id>-0.txt (UTF-8) if present, else <id>.txt, else <id>-8.txt (Latin-1); None if none."""
    num = repo.name.rsplit("_", 1)[-1]
    for name, enc in ((f"{num}-0.txt", "utf-8"), (f"{num}.txt", "utf-8"), (f"{num}-8.txt", "latin-1")):
        f = repo / name
        if f.is_file():
            raw = f.read_bytes()
            try:
                s = raw.decode(enc)
            except UnicodeDecodeError:
                s = raw.decode("latin-1")
            return strip(s.replace("\r\n", "\n").lstrip("﻿"))
    return None


def strip(s):
    m = START.search(s)
    if m:
        s = s[m.end():]
    m = END.search(s)
    if m:
        s = s[:m.start()]
    return s.strip() + "\n"


def clone(names, dst, jobs=8):
    """Shallow, sparse clones of the GITenberg repositories `names` (their top-level .txt files only) under dst."""
    def one(r):
        d = Path(dst) / r
        if d.exists():
            return
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, timeout=300)
        git("clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", f"https://github.com/GITenberg/{r}.git", str(d))
        git("-C", str(d), "sparse-checkout", "set", "--no-cone", "/*.txt")
        git("-C", str(d), "checkout", "-q")
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, names))


def build(src, max_mb=100.0, names=None):
    """names: the repositories to use, in order (all of them, no size cap); default: every repository under src in
    sha1 order up to max_mb."""
    if names is not None:
        out = [book_text(Path(src) / r) for r in names]
        missing = [r for r, t in zip(names, out) if not t]
        assert not missing, f"missing books: {missing[:5]}"
        return "\n\n".join(out), list(names)
    repos = sorted((p for p in Path(src).iterdir() if p.is_dir()), key=lambda p: hashlib.sha1(p.name.encode()).hexdigest())
    out, n, used = [], 0, []
    for r in repos:
        t = book_text(r)
        if not t or len(t) < 20000:
            continue
        out.append(t)
        used.append(r.name)
        n += len(t.encode("utf-8"))
        if n >= max_mb * 1e6:
            break
    return "\n\n".join(out), used


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--max_mb", type=float, default=100.0)
    ap.add_argument("--list", help="a file of repository names: exactly these books, in this order")
    ap.add_argument("--clone", action="store_true", help="clone the listed repositories into SRC first")
    a = ap.parse_args()
    names = Path(a.list).read_text().split() if a.list else None
    if a.clone:
        clone(names, a.src)
    text, used = build(a.src, a.max_mb, names)
    Path(a.out).write_text(text, encoding="utf-8")
    Path(a.out).with_suffix(".books.txt").write_text("\n".join(used) + "\n")
    print(f"{len(text.encode('utf-8'))} bytes, {len(used)} books")
