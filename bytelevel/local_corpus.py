"""The ~10 MB fallback corpus used when no real corpus is reachable (docs/byte_level.md).

The repo's tracked .md/.txt files plus the README/NEWS/changelog text under /usr/share/doc
(copyright files dropped), with repeated paragraphs removed. English but technical and
repetitive: good enough to rank variants against each other, not to compare with TinyStories.

    python -m bytelevel.local_corpus OUT.txt
"""

import gzip
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sources():
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    for f in files:
        if f.endswith((".md", ".txt")) and "history" not in f:
            yield (REPO / f).read_bytes()
    for f in sorted(Path("/usr/share/doc").rglob("*")):
        n = f.name
        if not f.is_file() or n.startswith("copyright"):
            continue
        try:
            if n.endswith(".gz"):
                yield gzip.open(f).read()
            elif n.endswith((".txt", ".md")) or n.startswith(("README", "NEWS")):
                yield f.read_bytes()
        except OSError:
            pass


def build():
    seen, out = set(), []
    for text in sources():
        for p in text.split(b"\n\n"):
            if p.strip() and p not in seen:
                seen.add(p)
                out.append(p)
    return b"\n\n".join(out)


if __name__ == "__main__":
    data = build()
    Path(sys.argv[1]).write_bytes(data)
    print(f"{len(data)} bytes")
