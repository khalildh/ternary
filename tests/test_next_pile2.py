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


# ---------------------------------------------------------------- converters, filters, hashes

import gzip  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402

from phase0 import next_pile2_build as NB  # noqa: E402
from phase0 import next_pile2_io as NI  # noqa: E402
from phase0 import next_pile2_text as NT  # noqa: E402


def write_jsonl(path, rows, gz=False):
    op = gzip.open if gz else open
    with op(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_prm800k(tmp_path, monkeypatch):
    step = lambda *cs, ch=None, human=None: dict(completions=[dict(text=t, rating=r) for t, r in cs],  # noqa: E731
                                                 chosen_completion=ch, human_completion=human)
    rows = [dict(question=dict(problem="What is 2+3?"), label=dict(finish_reason="solution", steps=[
                 step(("2+3 = 6.", -1), ("2+3 = 5.", 1), ch=1), step(("# Answer\n\n5", 1), ch=0)])),
            dict(question=dict(problem="Held out?"), label=dict(finish_reason="solution", steps=[
                 step(("x", -1), ("y", 1), ch=1)])),
            dict(question=dict(problem="No slip"), label=dict(finish_reason="solution", steps=[step(("a", 1), ch=0)])),
            dict(question=dict(problem="Gave up"), label=dict(finish_reason="give_up", steps=[
                 step(("x", -1), ("y", 1), ch=1)]))]
    f = tmp_path / "prm.jsonl"
    write_jsonl(f, rows)
    monkeypatch.setattr(NT, "raw_files", lambda name: [f])
    monkeypatch.setattr(NT, "math500", lambda: {"Held out?"})
    docs = list(NT.prm800k())
    assert docs == ["<|user|>What is 2+3?<|end|><|assistant|>2+3 = 6.\nCheck: this step is wrong. Redo.\n2+3 = 5.\n"
                    "# Answer\n\n5<|end|>"]


def test_commits_and_stack_edu(tmp_path, monkeypatch):
    f = tmp_path / "c.jsonl"
    write_jsonl(f, [dict(old_contents="x = 1\n", new_contents="x = 2\n", message="Bump x", new_file="a.py"),
                    dict(old_contents="same", new_contents="same", message="noop", new_file="b.py")])
    g = tmp_path / "s.json.gz"
    write_jsonl(g, [dict(text="y" * n, metadata=dict(repo_name="r", path=f"/f{n}.py", language="Python"))
                    for n in (500, 40_000, 600, 50_000)], gz=True)
    monkeypatch.setattr(NT, "raw_files", lambda name: [f] if name == "commits" else [g])
    monkeypatch.setattr(NT, "stack_files", lambda: [g])
    (c,) = NT.commits()
    assert c == "File a.py, before:\n```python\nx = 1\n```\n\nCommit message: Bump x\n\nFile a.py, after:\n```python\nx = 2\n```"
    docs = list(NT.stack_edu(long_bytes=40_000, short_bytes=10 ** 6))
    assert [d.split("\n")[0] for d in docs] == ["File: r/f500.py (Python)", "File: r/f40000.py (Python)",
                                                "File: r/f600.py (Python)"]


def test_unsampled_is_the_complement(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from phase0.pile_v5 import parquet_rows
    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"x": list(range(3000))}), p, row_group_size=700)
    a = [r["x"] for r in parquet_rows(p, ["x"], 0.3, 7)]
    b = [r["x"] for r in NT.unsampled(p, ["x"], 0.3, 7)]
    assert sorted(a + b) == list(range(3000)) and not set(a) & set(b) and 700 < len(a) < 1100


def test_filter_eval_overlap_and_duplicates():
    item = "the quick brown fox jumps over the lazy dog while seven small birds sing a merry song"
    g = np.unique(NI.gram_hashes(NI.fast_word_ids(item)))          # 5 sequences of 13 words
    ev = (g, np.zeros(len(g), np.int32), np.array([len(g)]))
    f = NI.Filter(exclude={NI.hkey("old doc")}, grams=ev)
    assert not f("old doc")
    assert not f("Intro. The Quick brown fox jumps over the lazy dog, while seven small birds sing a! More.")  # 3 of 5
    assert f("the quick brown fox jumps over the lazy dog while seven small birds sing")   # 2 of 5: kept
    assert not f("the quick brown fox jumps over the lazy dog while seven small birds sing")   # a duplicate
    assert f("the quick brown fox jumps over the lazy dog while seven small")       # 12 words: no 13-gram
    assert f.stats == dict(kept=2, excluded=2, eval_overlap=1)


def test_doc_hashes_deinject():
    rng = np.random.default_rng(0)
    docs = [np.r_[rng.integers(17, 1000, n), 0].astype(np.uint32) for n in (5, 9, 300)]
    arr = np.concatenate(docs)
    s, e = NB.M.doc_bounds(arr)
    h = NB.doc_hashes(arr, s, e, chunk=8)
    assert len(set(h.tolist())) == 3
    inj = docs[2].copy()
    inj = np.r_[inj[:10], 555, 9, inj[10:100], 777, 9, inj[100:]].astype(np.uint32)
    arr2 = np.concatenate([docs[0], inj])
    s2, e2 = NB.M.doc_bounds(arr2)
    h2 = NB.doc_hashes(arr2, s2, e2, strip_back=True)
    assert h2[0] == h[0] and h2[1] == h[2]
    assert NB.doc_hashes(arr2, s2, e2)[1] != h[2]
    assert NB.member(np.sort(h), h2).all() and not NB.member(np.sort(h[:1]), h2[1:]).any()


def test_pick_whole_documents_once():
    s = np.arange(0, 1000, 10)
    ents = [NB.Entry("a", None, "text", True, s[:50], s[:50] + 10), NB.Entry("a", None, "text", True, s[50:],
                                                                              s[50:] + 10)]
    out = NB.pick(ents, 305, np.random.default_rng(1))
    got = np.concatenate([x.s for x in out])
    assert len(got) == 31 and len(set(got.tolist())) == 31
    assert all(np.isin(o.s, x.s).all() for o, x in zip(out, ents))


def test_book_dedup():
    from phase0.next_pile2_books import BookDedup
    r = random.Random(1)
    words = [f"w{i}" for i in range(3000)]
    book = lambda: " ".join(r.choice(words) for _ in range(20000))  # noqa: E731
    gut = book()
    ocr = " ".join(w if r.random() > 0.02 else "xx" for w in gut.split())          # another scan, 2 % word errors
    from phase0.next_pile2_books import sample
    d = BookDedup(ref=sample(gut))
    other = book()
    assert d(other) and not d(ocr) and not d(other)
    assert d.dups == 2 and d.shares[0] < 0.05 and d.shares[1] > 0.5
