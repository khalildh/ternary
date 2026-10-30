"""data/next-pile2 (phase0/next_pile2.py): the recall generators' length range, the new converters, the seen-document
filter, replay."""

import re

import pytest

from tests.test_next_pile import docs_of, interp, texts  # noqa: F401  (texts: the module fixture)


@pytest.mark.parametrize("mode,lo,hi", [("passkey", 300, 600), ("mqar", 3000, 3500), ("bookqa", 2000, 2400)])
def test_recall_length_range(tmp_path, texts, mode, lo, hi):  # noqa: F811
    src = texts / ("books.txt" if mode == "bookqa" else "filler.txt")
    out = tmp_path / f"{mode}.txt"
    st = interp(mode, out, 40_000, 5, src, lo, hi)
    docs = docs_of(out)
    assert st["docs"] == len(docs) >= 3
    bpt = 4.3 if mode == "bookqa" else 4.6
    low = 0.5 if mode == "mqar" else 0.75     # (mqar: the filler is the length less twice the list)
    for d in docs:     # the filler / passage is drawn to lo..hi tokens' bytes; the question adds a little
        n = len(d.encode())
        assert low * lo * bpt <= n <= 1.6 * hi * bpt + 3000, (n, lo, hi)
    if mode == "passkey":
        assert all(re.search(r"\n\nWhat is the (pass key|secret code)", d) for d in docs)


def test_recall_bad_range(tmp_path, texts):  # noqa: F811
    import subprocess
    import sys
    from tests.test_next_pile import MAIN
    from ternary.paths import ROOT
    r = subprocess.run([sys.executable, "-m", "tern", str(MAIN), "passkey", str(tmp_path / "x.txt"), "1000", "1",
                        str(texts / "filler.txt"), "500", "100"], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.returncode != 0 and "length range" in r.stdout + r.stderr
