"""scripts/research_lsa/lsa_hybrid.py (docs/latent_sparse_attention.md): the masked integer attention is IH.attend's
when nothing is masked, and the LSA flat selection keeps its sinks, window and budget."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "research_lsa"))

import lsa_hybrid as L  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402


def _qkv(T=96, H=2, DH=8, seed=0):
    rng = np.random.default_rng(seed)
    c = IH.Cfg(64, H * DH, 1, H, 4, 4, 1, T, 45)
    q = rng.integers(-3000, 3000, (T, H * DH)).astype(np.int64)
    k = IH.kv_quant(rng.integers(-3000, 3000, (T, H * DH)).astype(np.int64), c)
    v = IH.kv_quant(rng.integers(-3000, 3000, (T, H * DH)).astype(np.int64), c)
    return c, q, k, v


def test_attend_keep_is_attend():
    c, q, k, v = _qkv()
    o, _ = L.attend_keep(q, k, v, c, None)
    assert np.array_equal(o, IH.attend(q, k, v, c))
    o2, rec = L.attend_keep(q, k, v, c, np.ones((c.T, c.T), bool))
    assert np.array_equal(o2, o) and np.allclose(rec, 1.0)


def test_masked_recall_below_one():
    c, q, k, v = _qkv()
    keep = L.base_keep(c.T, 2, 16)
    _, rec = L.attend_keep(q, k, v, c, keep)
    assert rec[:18].min() == 1.0 and rec[40:].max() < 1.0


def test_select_lsa_budget():
    rng = np.random.default_rng(1)
    T, d = 256, 16
    ik = L.rownorm(rng.standard_normal((T, d)))
    iq = L.rownorm(rng.standard_normal((T, d)))
    a = argparse.Namespace(sink=4, window=64, pool=4, bucket=8, cap=16, top_k=32, top_p=8, cluster="ward")
    keep = L.select_lsa(iq, ik, a)
    base = L.base_keep(T, a.sink, a.window)
    assert (keep >= base).all()                                   # the sinks and the window are always read
    assert not np.triu(keep, 1).any()                             # causal
    extra = (keep & ~base).sum(1)
    assert extra.max() <= a.top_k and extra[2 * a.window:].min() > 0  # within budget; used once a closed block is out of the window


def test_ward_buckets_partition():
    rng = np.random.default_rng(2)
    keys = L.rownorm(rng.standard_normal((128, 8)))
    cent, members, nb = L.build_buckets(keys, 4, 8, 16, 64)
    assert nb == 8 and len(members) == 16
    allm = np.sort(np.concatenate(members))
    assert np.array_equal(allm, np.arange(128))                   # every key in exactly one bucket
    assert max(len(m) for m in members) <= 16 and all(len(m) % 4 == 0 for m in members)
    assert np.allclose(np.linalg.norm(cent, axis=1), 1)
