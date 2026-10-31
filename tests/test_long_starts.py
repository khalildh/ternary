"""examples/long_starts.tern, the long-context phase's window sampler (docs/long_context_phase.md §1 item 1), on a
synthetic data dir: long windows inside documents of > T tokens with the Gutenberg cap, recall windows at the start
of recall documents of <= T tokens, the kinds' exact counts, the same seed giving the same file, the recall rule (no
window starts inside a recall document other than at its first token), and the compiled program equal to the
interpreter."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "long_starts.tern"
T = 64


def doc(rng, n):
    return np.concatenate([rng.integers(1, 177147, n - 1), [0]]).astype(np.uint32)


def make_data(d):
    """train.bin of shuffled documents (passkey / mqar of 20-64 tokens, gutenberg of 400-800, web of 10-300) and the
    sources' token files tok/train.<source>.bin (one passkey document that train.bin does not use)."""
    rng = np.random.default_rng(3)
    src = {"passkey": [doc(rng, int(rng.integers(20, T + 1))) for _ in range(12)],
           "mqar": [doc(rng, int(rng.integers(20, T + 1))) for _ in range(8)] + [doc(rng, 90)],
           "gutenberg": [doc(rng, int(rng.integers(400, 800))) for _ in range(8)]}
    web = [doc(rng, int(rng.integers(10, 300))) for _ in range(60)]
    (d / "tok").mkdir(parents=True)
    for name in ("meta.json", "tok/meta.json"):
        (d / name).write_text(json.dumps({"dtype": "uint32"}))
    for s, docs in src.items():
        np.concatenate(docs + ([doc(rng, 30)] if s == "passkey" else [])).tofile(d / "tok" / f"train.{s}.bin")
    docs = [(s, x) for s, xs in src.items() for x in xs] + [("web", x) for x in web]
    order = rng.permutation(len(docs))
    docs = [docs[i] for i in order] + [("web", doc(rng, 200))]    # (a last web document: every window fits)
    np.concatenate([x for _, x in docs]).tofile(d / "train.bin")
    out, p = [], 0
    for s, x in docs:
        out.append((s, p, len(x)))
        p += len(x)
    return out


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT,
                       env=dict(os.environ, TERN_THREADS="2"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def sample(cmd, d, tag, *opts, steps=200, B=2, seed=5):
    out = d / f"{tag}.npy"
    run(cmd + [str(d), str(T), str(B), str(steps), str(seed), *opts, f"out={out}"])
    return np.load(out), json.loads((d / f"{tag}.json").read_text())


RECALL = ("passkey", "mqar", "bookqa")


def violations(st, docs):
    """Windows starting inside a recall document (of any length) but not at its first token: they would hold the
    document's question without its planted key."""
    return [int(x) for x in st for s, p, n in docs if s in RECALL and p < x < p + n]


def check(cmd, d, docs):
    long_docs = [(s, p, n) for s, p, n in docs if n >= T + 1]
    recall = {p: (s, n) for s, p, n in docs if s in ("passkey", "mqar", "bookqa") and n <= T}

    def inside(x):
        for s, p, n in long_docs:
            if p <= x and x + T + 1 <= p + n:
                return s
        return None

    # all long, Gutenberg capped at 0.25 (their natural share is larger)
    st, sm = sample(cmd, d, "long", "long=1", "recall=0", "cap=gutenberg:0.25")
    assert len(st) == 400 and st.dtype == np.int64
    src = [inside(int(x)) for x in st]
    assert None not in src
    assert violations(st, docs) == []           # (not the 90-token mqar document: recall documents are not long ones)
    assert sm["gutenberg_capped"] is True and sm["gutenberg_natural_share"] > 0.25
    assert src.count("gutenberg") == sm["long_sources"]["gutenberg"] == 100
    assert sm["kinds"] == {"long": 400, "recall": 0, "mix": 0}
    # uncapped: the books at their natural share (weight = length - T)
    st, sm = sample(cmd, d, "long_nocap", "long=1", "recall=0", steps=1000)
    nat = sm["gutenberg_natural_share"]
    assert sm["gutenberg_capped"] is False
    assert abs(sm["long_sources"]["gutenberg"] / 2000 - nat) < 0.05
    # all recall: document starts of passkey / mqar documents of <= T tokens (not the 90-token mqar one), all used
    # before any repeats
    st, sm = sample(cmd, d, "recall", "long=0", "recall=1")
    assert all(int(x) in recall for x in st)
    assert sm["pool"]["recall_docs"] == len(recall) == 20
    assert sm["distinct_docs"]["recall"] == 20 and sm["max_repeat"]["recall"] == 20
    assert sm["recall_sources"]["passkey"] + sm["recall_sources"]["mqar"] == 400
    assert len(set(int(x) for x in st[:20])) == 20
    # recall_min: only the documents of >= 40 tokens
    st, sm = sample(cmd, d, "recall40", "long=0", "recall=1", "recall_min=40")
    assert all(recall[int(x)][1] >= 40 for x in st)
    # the default shares: exact counts; same seed same file, another seed another
    st, sm = sample(cmd, d, "mix", "long=0.55", "recall=0.10", "cap=gutenberg:0.25")
    assert sm["kinds"] == {"long": 220, "recall": 40, "mix": 140}
    assert violations(st, docs) == [] and sm["shares"]["recall_whole"] == 1 and sm["mix_redrawn"] > 0
    assert sm["pool"]["recall_docs_over_T_left_out"] == 1
    total = sum(n for _, _, n in docs)
    assert st.min() >= 0 and st.max() + T + 1 <= total
    st2, _ = sample(cmd, d, "mix2", "long=0.55", "recall=0.10", "cap=gutenberg:0.25")
    assert np.array_equal(st, st2)
    st3, _ = sample(cmd, d, "mix3", "long=0.55", "recall=0.10", "cap=gutenberg:0.25", seed=6)
    assert not np.array_equal(st, st3)
    return st


def test_long_starts(tmp_path):
    d = tmp_path / "data"
    docs = make_data(d)
    a = check([sys.executable, "-m", "tern", str(PROG)], d, docs)
    if not target.RUNS_COMPILED:
        pytest.skip("the compiled program: needs a native target")
    exe = tmp_path / "long_starts"
    build(PROG.read_text(), exe, PROG)
    b = check([str(exe)], d, docs)
    assert np.array_equal(a, b)


def test_long_starts_docsrc(tmp_path):
    """With train.docsrc.bin / docsrc.txt (data/next-pile2): the books group (replay:gutenberg, books1929) and the
    _long recall sources classed as the token-file matching classes Gutenberg and the recall sources: the same file."""
    d = tmp_path / "data"
    docs = make_data(d)
    cmd = [sys.executable, "-m", "tern", str(PROG)]
    opts = ["long=0.55", "recall=0.10"]
    a, _ = sample(cmd, d, "hash", *opts, "cap=gutenberg:0.25")
    names = ["web", "passkey_long", "mqar", "books1929", "replay:gutenberg"]
    k = 0
    lab = []
    for s, _, _ in docs:
        if s == "gutenberg":
            lab.append(3 + k % 2)
            k += 1
        else:
            lab.append({"web": 0, "passkey": 1, "mqar": 2}[s])
    np.array(lab, np.uint32).tofile(d / "train.docsrc.bin")
    (d / "docsrc.txt").write_text("\n".join(names) + "\n")
    for f in (d / "tok").glob("train.*.bin"):
        f.unlink()                                   # (the classes come from docsrc alone)
    b, sm = sample(cmd, d, "docsrc", *opts, "cap=books:0.25")
    assert np.array_equal(a, b)
    assert sm["long_sources"]["gutenberg"] == 55
    c, _ = sample(cmd, d, "docsrc_g", *opts, "cap=gutenberg:0.25")     # books=gutenberg: only replay:gutenberg
    assert not np.array_equal(a, c)


def test_long_starts_recall_whole(tmp_path):
    """recall_whole=0 (the files of before the rule): long and mix windows start part-way into recall documents; the
    default rule leaves none, with the kinds' counts unchanged."""
    d = tmp_path / "data"
    docs = make_data(d)
    cmd = [sys.executable, "-m", "tern", str(PROG)]
    old, so = sample(cmd, d, "old", "long=0.3", "recall=0.1", "recall_whole=0", steps=500)
    new, sn = sample(cmd, d, "new", "long=0.3", "recall=0.1", steps=500)
    assert len(violations(old, docs)) > 0
    assert violations(new, docs) == []
    assert so["kinds"] == sn["kinds"] == {"long": 300, "recall": 100, "mix": 600}
    assert so["mix_redrawn"] == 0 and so["pool"]["recall_docs_over_T_left_out"] == 0
