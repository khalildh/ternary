"""htm/: the series, the HTM pieces with float / int / ternary synapses, the metrics, and the
tern spatial pooler against the Python one."""


import numpy as np
import pytest

from htm.check_tern import check
from htm.core import HTM, ScalarEncoder, SpatialPooler, TemporalMemory
from htm.run import evaluate
from htm.series import KINDS, MOTIF, make_series

from tern import target

native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def test_series_labels():
    s = make_series(0, n=12000, burn_in=2000, change_at=8000)
    assert len(s.x) == len(s.label) == 12000
    assert {k for *_, k in s.events} <= set(KINDS) and len(s.events) >= 8
    for a, b, k in s.events:
        assert a >= 2000 and not (8000 <= a < 9000)
        assert (s.label[a:b] == 1).all()
    spikes = [(a, b) for a, b, k in s.events if k == "spike"]
    for a, b in spikes:
        assert s.x[a:b].max() > 1.0  # out of the normal range


def test_encoder():
    enc = ScalarEncoder()
    a, b, c = enc.encode(0.1), enc.encode(0.11), enc.encode(0.9)
    assert a.sum() == enc.w and (a & b).sum() > enc.w * 0.8 and (a & c).sum() == 0


def test_spatial_pooler_learning_rule():
    sp = SpatialPooler(6, columns=2, k=1, potential=1.0, mode="ternary", seed=0)
    sp.w[:] = 0
    sp.acc[:] = 0
    x = np.array([1, 1, 1, 0, 0, 0], np.int8)
    sp.prio[:] = [1, 0]  # column 0 wins the tie
    sp.learn(x, np.array([0]))
    assert sp.acc[0].tolist() == [5, 5, 5, -1, -1, -1]
    sp.learn(x, np.array([0]))
    assert sp.w[0].tolist() == [1, 1, 1, 0, 0, 0] and sp.acc[0].tolist() == [0, 0, 0, -2, -2, -2]
    for _ in range(8):
        sp.learn(x, np.array([0]))
    assert sp.w[0].tolist() == [1, 1, 1, -1, -1, -1]  # inactive inputs became inhibitory
    assert sp.overlap(np.array([0, 0, 0, 1, 1, 1], np.int8))[0] == -3
    sp_int = SpatialPooler(6, columns=2, k=1, potential=1.0, mode="int", seed=0)
    sp_int.w[:] = 0
    sp_int.acc[:] = 0
    for _ in range(10):
        sp_int.learn(x, np.array([0]))
    assert sp_int.w[0].min() == 0  # int: never below 0


@pytest.mark.parametrize("mode", ["float", "int", "ternary"])
def test_temporal_memory_learns_a_sequence(mode):
    rng = np.random.default_rng(0)
    patterns = [np.sort(rng.choice(256, 10, replace=False)) for _ in range(6)]
    tm = TemporalMemory(256, cells=4, act_th=6, min_th=4, max_new=10, mode=mode)
    raws = [tm.step(patterns[i % 6]) for i in range(6 * 40)]
    # without resets, HTM relearns a repeating sequence in the context of its previous pass: a
    # burst travels through it for a few passes, then only an occasional one is left
    assert np.mean(raws[:6]) > 0.9 and np.mean(raws[-60:]) < 0.1


def test_inhibitory_synapses_only_in_ternary_tm():
    # learn A B C D, then the world changes to A B X D: the segments that predict C after A B
    # are now always wrong; in ternary mode their synapses go past 0 to -1 (vetoes)
    rng = np.random.default_rng(1)
    A, B, C, D, X = (np.sort(rng.choice(256, 10, replace=False)) for _ in range(5))
    counts = {}
    for mode in ("int", "ternary"):
        tm = TemporalMemory(256, cells=4, act_th=6, min_th=4, max_new=10, mode=mode, pred_dec_prob=1.0)
        for i in range(60):
            for p in (A, B, C if i < 30 else X, D):
                tm.step(p)
        counts[mode] = tm.stats()["inhibitory"]
    assert counts["int"] == 0 and counts["ternary"] > 0


def test_evaluate_perfect_and_blind_detectors():
    s = make_series(0, n=9000, burn_in=1500, change_at=6000)
    perfect = (s.label == 1).astype(float)
    r = evaluate(perfect + 1e-9 * np.arange(len(perfect)), s, 1500)
    assert r["auroc"] == 1.0 and r["recall"] == 1.0
    r = evaluate(np.zeros(len(s.x)), s, 1500)
    assert r["auroc"] == 0.5 and r["recall"] == 0.0


def test_htm_runs_all_modes():
    s = make_series(0, n=400, noise=0.0)
    for sp_mode, tm_mode in [("float", "float"), ("int", "int"), ("int", "ternary"), ("ternary", "ternary")]:
        h = HTM(sp_mode, tm_mode, columns=256, k=10)
        out = [h.step(v) for v in s.x]
        assert all(0 <= r <= 1 and 0 <= l <= 1 for r, l in out)


@pytest.mark.parametrize("mode", ["int", "ternary"])
def test_tern_spatial_pooler_bit_exact(mode, tmp_path):
    r = check(mode, columns=64, k=4, steps=40, seed=3, out_dir=tmp_path)
    assert r["same_winners"] and r["same_trits"] and r["same_acc"]


@native
def test_tern_spatial_pooler_compiled(tmp_path):
    r = check("ternary", columns=128, k=6, steps=60, seed=4, out_dir=tmp_path, compiled=True)
    assert r["same_winners"] and r["same_trits"] and r["same_acc"]


@pytest.mark.parametrize("modes", [("int", "int"), ("ternary", "ternary")])
def test_tern_htm_bit_exact(modes, tmp_path):
    """examples/htm.tern, the whole detector with learning, against htm.core.HTM: past 100 steps
    so the likelihood is live, with enough columns active for segments to predict."""
    from htm.check_tern import check_full

    r = check_full(*modes, steps=110, seed=2, out_dir=tmp_path, columns=128, k=10, cells=4)
    assert r["same_raw"] and r["same_lik"] and r["same_synapses"] and r["same_sp"]
    assert r["segments"] > 0 and r["mean_raw"] < 1.0


@native
def test_tern_htm_compiled(tmp_path):
    from htm.check_tern import check_full

    r = check_full("ternary", "ternary", 130, 3, tmp_path, columns=256, k=20, cells=4, compiled=True)
    assert r["segments"] > 0 and r["inhibitory"] > 0
    assert r["same_raw"] and r["same_lik"] and r["same_synapses"] and r["same_sp"]


def test_emeans_law_and_defaults():
    from htm.core import emeans_law

    B, a = emeans_law(20000, 1024)
    assert B == 525 and abs(a - 0.1106) < 1e-3  # e-means' default law: n = steps, k = columns
    assert emeans_law(20000, 1024, batch=1)[0] == 1 and emeans_law(20000, 1024, batch=1)[1] < 1e-3
    # the default pooler is untouched by the new options
    a, b = SpatialPooler(170, 64, 4, seed=1), SpatialPooler(170, 64, 4, seed=1, learn="hebb", boost=0.0)
    xs = [ScalarEncoder().encode(v) for v in make_series(1, n=50).x]
    assert all(np.array_equal(a.step(x), b.step(x)) for x in xs) and np.array_equal(a.w, b.w)


@pytest.mark.parametrize("mode", ["float", "int", "ternary"])
def test_emeans_pooler_moves_centroids(mode):
    """A winner's centroid S / N moves toward its inputs; a loser's stays put. Per step and per batch."""
    x = np.array([1, 1, 1, 0, 0, 0], np.int8)
    for batch in (1, 4):
        sp = SpatialPooler(6, columns=2, k=1, potential=1.0, mode=mode, seed=0, learn="emeans", batch=batch,
                           alpha=0.25, n_hint=100)
        sp.prio[:] = [1, 0]
        sp.S = sp.S * 0 + (sp.N[:, None] // 2 if mode != "float" else sp.N[:, None] / 2)  # every centroid at 0.5
        c1 = (sp.S[1] / sp.N[1]).copy()
        for _ in range(40):
            sp.learn(x, np.array([0]))
            sp.t += 1
        c0 = sp.S[0] / sp.N[0]
        assert (c0[:3] > 0.95).all() and (c0[3:] < 0.05).all(), c0
        assert np.allclose(sp.S[1] / sp.N[1], c1, atol=1e-3)
        if mode != "float":
            assert sp.w[0].tolist() == [1, 1, 1] + ([-1] * 3 if mode == "ternary" else [0] * 3)


def test_nab_scorer():
    from htm.nab import nab_score

    wins = [(100, 119), (300, 339)]
    perfect = np.zeros(500)
    perfect[[100, 300]] = 1
    assert abs(nab_score([(perfect, wins)])["score"] - 100) < 1e-9
    assert nab_score([(np.zeros(500), wins)])["score"] == 0
    late = np.zeros(500)
    late[[119, 339]] = 1  # detected at the windows' last rows: worth less than at their starts
    r = nab_score([(late, wins)])
    assert r["tp"] == 2 and 50 < r["score"] < 100


@pytest.mark.parametrize("mode,batch", [("int", 16), ("ternary", 1)])
def test_tern_htm_emeans_bit_exact(mode, batch, tmp_path):
    """examples/htm.tern with the e-means pooler (integer S / N, alpha = 2^-shift) against Python."""
    from htm.check_tern import check_full

    sp_kw = dict(learn="emeans", batch=batch, n_hint=110)
    r = check_full(mode, mode, steps=110, seed=2, out_dir=tmp_path, columns=128, k=10, cells=4, sp_kw=sp_kw)
    assert r["same_raw"] and r["same_lik"] and r["same_synapses"] and r["same_sp"]
    assert r["segments"] > 0 and r["mean_raw"] < 1.0


@native
def test_tern_htm_emeans_compiled(tmp_path):
    from htm.check_tern import check_full

    sp_kw = dict(learn="emeans", batch="auto", n_hint=130)
    r = check_full("ternary", "ternary", 130, 3, tmp_path, columns=256, k=20, cells=4, compiled=True, sp_kw=sp_kw)
    assert r["same_raw"] and r["same_lik"] and r["same_synapses"] and r["same_sp"]
