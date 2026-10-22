"""examples/cooc_groups.tern (left-context sketches of a token file) and phase0/cooc_groups.py (the two-level head's
groups from them, and the model-free class-bigram score): the interpreter and the compiled program write the same
sketches; tokens used after the same token get parallel sketches; families of tokens that share a context land in one
group; the score ranks a map by how well its groups share contexts."""

import json
import subprocess
import sys

import numpy as np
import pytest

from phase0 import cooc_groups as CG
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

SRC = ROOT / "examples" / "cooc_groups.tern"
native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the compiler target")
V = CG.V
MARKS = [20, 21, 22, 23]           # family j's tokens always follow MARKS[j]


def families():
    base = 1000
    return [np.arange(base + j * CG.S, base + (j + 1) * CG.S) for j in range(len(MARKS))]


def corpus(tmp_path, n_pairs=6000, seed=0):
    r = np.random.default_rng(seed)
    fam = families()
    out = []
    for _ in range(n_pairs):
        j = int(r.integers(len(MARKS)))
        out += [MARKS[j], int(r.choice(fam[j]))]
        if r.random() < 0.05:
            out.append(0)
    d = tmp_path / "tok"
    d.mkdir()
    np.asarray(out, np.uint32).tofile(d / "train.bin")
    (d / "meta.json").write_text(json.dumps({"dtype": "uint32"}))
    return d / "train.bin", np.asarray(out)


def sketches(prefix, k, L):
    return np.load(f"{prefix}.x.npy").reshape(V, L, k), np.load(f"{prefix}.n.npy")


@native
def test_sketches_interpreter_equals_compiled(tmp_path):
    path, ids = corpus(tmp_path, n_pairs=800)
    k, L = 16, 2
    exe = tmp_path / "cooc"
    build(SRC.read_text(), str(exe), str(SRC))
    subprocess.run([str(exe), str(path), str(V), str(tmp_path / "c"), str(k), "2", str(L)], check=True,
                   capture_output=True)
    subprocess.run([sys.executable, "-m", "tern", str(SRC), str(path), str(V), str(tmp_path / "i"), str(k), "2",
                    str(L)], check=True, capture_output=True, cwd=ROOT)
    xc, nc = sketches(tmp_path / "c", k, L)
    xi, ni = sketches(tmp_path / "i", k, L)
    assert (xc == xi).all() and (nc == ni).all()
    assert (nc == np.bincount(ids, minlength=V)).all()
    # a family's tokens follow one marker only: their block 1 is n_t times the same vector (w(m) R_1[m])
    per = []
    for f in families():
        seen = f[nc[f] > 0]
        v = xc[seen, 0] // nc[seen][:, None]
        assert (xc[seen, 0] == v * nc[seen][:, None]).all() and (v == v[0]).all() and v[0].any()
        assert np.count_nonzero(v[0]) <= 2                       # S = 2 coordinates
        per.append(v[0])
    assert not (per[0] == per[1]).all()


@native
def test_families_land_in_one_group_and_score(tmp_path):
    path, ids = corpus(tmp_path, n_pairs=20000)
    k = 64
    exe = tmp_path / "cooc"
    build(SRC.read_text(), str(exe), str(SRC))
    n_train = len(ids) * 9 // 10
    subprocess.run([str(exe), str(path), str(V), str(tmp_path / "c"), str(k), "4", "1", "0", str(n_train)],
                   check=True, capture_output=True)
    out = tmp_path / "g.npy"
    CG.main(["cluster", str(tmp_path / "c"), "--out", str(out), "--k", str(k), "--iters", "5"])
    g = np.load(out)
    assert (np.bincount(g, minlength=CG.NG) == CG.S).all() and (g[:17] == 0).all()
    n = np.bincount(ids[:n_train], minlength=V)
    for f in families():
        f = f[n[f] > 0]
        assert np.bincount(g[f]).max() >= 0.97 * len(f)          # (group 0 holds 712 free slots, not 729)
    js = tmp_path / "score.json"
    CG.main(["score", str(path), str(out), "--train", str(n_train), "--dist", "1", "--json", str(js)])
    rep = json.loads(js.read_text())["1"]
    assert rep["g.npy"]["total"] < rep["random"]["total"] - 1.0
