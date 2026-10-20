"""Theorem checking in the tern front end (tern/tc/front.tern: tparse.parse_with + tern/std/prove.tern's
check_program) against tern/prove.py's check_theorems (docs/selfhost.md, "Theorems").

    uv run python scripts/tprove_corpus.py                  # build tern/tc natively, then compare
    uv run python scripts/tprove_corpus.py --exe "$(uv run python -m tern.ternc --path)" -v

Inputs: every program tests/test_prove.py parses that has a theorem (collected by running those tests with the
parser hooked, so the programs they build by concatenation are included), the ```tern blocks of docs/LANGUAGE.md
and the corpus files with a theorem. For each, the compiled tern/tc/main.tern with `--linked` must print what
`python -m tern.astdump prog --linked` prints, or the same `ERROR <message>` (the prover's verdict: the message
and position of the first theorem that isn't proved). Python's verdict cache is turned off for the timing.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tparse_corpus import PROVER, corpus_files, doc_blocks  # noqa: E402
from tfront_corpus import build, python_front, run_tern  # noqa: E402

THEOREM = re.compile(r"^\s*theorem\s+\w+\s*\(", re.M)


def test_prove_programs():
    """The sources tests/test_prove.py hands to the parser that hold a theorem, in order of first use."""
    import pytest

    from tern import parser as P
    seen = []

    class Hook:
        def pytest_sessionstart(self, session):
            init, program = P.Parser.__init__, P.Parser.program

            def new_init(self, src, *a, **k):
                self._src = src
                init(self, src, *a, **k)

            def new_program(self):
                try:
                    return program(self)
                finally:
                    src = getattr(self, "_src", None)
                    if getattr(self, "theorems", None) and src not in seen:
                        seen.append(src)
            P.Parser.__init__, P.Parser.program = new_init, new_program

    pytest.main(["-q", "-n0", "-p", "no:cacheprovider", str(ROOT / "tests" / "test_prove.py")], plugins=[Hook()])
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--exe", help="a compiled tern/tc/main.tern (default: build one)")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ["TERN_PROOF_CACHE"] = "off"
    tmp = Path(tempfile.mkdtemp(prefix="tprove_"))
    exe = args.exe or build(tmp)
    items = []
    for i, src in enumerate(test_prove_programs()):
        path = tmp / f"prove{i}.tern"
        path.write_text(src)
        items.append((f"test_prove.py #{i}", str(path), "test_prove.py"))
    for i, (name, tags, src) in enumerate(doc_blocks()):
        if THEOREM.search(src):
            path = tmp / f"block{i}.tern"
            path.write_text(src)
            items.append((name, str(path), "LANGUAGE.md"))
    for f in corpus_files():
        if THEOREM.search((ROOT / f).read_text()):
            items.append((f, f, "corpus files"))
    t0 = time.time()
    want = [python_front(Path(p).read_text() if Path(p).is_absolute() else (ROOT / p).read_text(), p)
            for _, p, _ in items]
    t_py = time.time() - t0
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        got = list(ex.map(lambda it: run_tern(exe, it[1]), items))
    t_tern = time.time() - t0
    bad = 0
    for cat in ("test_prove.py", "LANGUAGE.md", "corpus files"):
        same = rejected = differ = 0
        for (name, path, c), g, w in zip(items, got, want):
            if c != cat:
                continue
            if g == w:
                same += 1
                rejected += w.startswith("ERROR") and bool(PROVER.search(w.split(": ", 1)[-1]))
            else:
                differ += 1
                print(f"DIFF {name} ({path}): tern {g.strip()[:300]!r} / py {w.strip()[:300]!r}")
        print(f"{cat}: {same + differ} programs with theorems: {same} same ({rejected} of them rejected by the prover), "
              f"{differ} differing")
        bad += differ
    print(f"python load_program (prover cache off): {t_py:.1f} s in one process; tern: {t_tern:.1f} s with "
          f"{args.jobs} processes")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
