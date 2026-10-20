"""Chained memories for text (triadic/text_chain.py, triadic/deep_temporal.py, README section 63)."""

import numpy as np

from triadic import deep_temporal as DT
from triadic import text_chain as T


def test_backoff_chain_is_a_distribution_and_matches_its_target_probs():
    rng = np.random.default_rng(0)
    V = 12
    x = rng.integers(0, V, 3000)
    cls = rng.integers(0, 3, V)
    levels = T.build(x, cls, T.LEVELS)
    xt = rng.integers(0, V, 200)
    for chain in T.CHAINS.values():
        D = T.dists(levels, chain, xt, cls, 150)
        assert np.allclose(D.sum(1), 1.0)
        assert np.allclose(T.target_probs(levels, chain, xt, cls)[:150], D[np.arange(150), xt[2:152]])


def test_classes_group_words_with_the_same_neighbours():
    """two words that always occur in the same contexts land in one class; a word with other contexts does not"""
    rng = np.random.default_rng(1)
    seq = []
    for _ in range(3000):
        seq += [0, int(rng.choice([1, 2])), 3, 4, 5]                  # 1 and 2 are interchangeable
    x = np.array(seq)
    cls = T.word_classes(x, 6, 4, seed=0)
    assert cls[1] == cls[2] and cls[1] != cls[0]


def test_topic_rows_are_distributions():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 10, 2000)
    tp = T.Topic(x, 10, 5)
    D = tp.dists(x, 100)
    assert np.allclose(D.sum(1), 1.0, atol=1e-5)


def test_deep_temporal_memory_learns_a_long_random_sequence():
    """Overmann's claim for his tool: it learns long random sequences; the port reaches it by the third pass"""
    rng = np.random.default_rng(0)
    seq = rng.integers(0, 10, 300)
    codes = DT.sdr_table(10, 300, 5, 1)
    dec = DT.decoder(codes, 300)
    D = DT.DeepTemporal(300, 5, 0)
    for _ in range(3):
        hits, pred = 0, -1
        for w in seq:
            hits += pred == w
            pred = dec(D(codes[w]))
    assert hits / len(seq) > 0.95


def test_delta_cube_recalls_and_borrowed_codes_share_positions():
    """section 3's delta cube recalls its pairs; dense codes from correlated rows overlap, random ones barely"""
    from triadic import text_borrow as B
    rng = np.random.default_rng(0)
    n, p, V = 200, 20, 40
    ctx, tgt = B.random_codes(V, n, p, 1), B.random_codes(V, n, 5, 2)
    cube = B.Cube(n, p)
    pairs = [(int(a), int(b), int(c)) for a, b, c in rng.integers(0, V, (60, 3))]
    for _ in range(3):
        for a, b, c in pairs:
            idx, w = cube.rows((ctx[0][a], ctx[1][a]), (ctx[0][b], ctx[1][b]))
            z = np.zeros(n, np.float32)
            z[tgt[0][c]] = tgt[1][c]
            cube.write(idx, w, z, cube.read(idx, w))
    Z = B.dense(*tgt, n)
    last = {(a, b): c for a, b, c in pairs}
    ok = [int(np.argmax(Z @ cube.read(*cube.rows((ctx[0][a], ctx[1][a]), (ctx[0][b], ctx[1][b]))))) == c
          for (a, b), c in last.items()]
    assert np.mean(ok) > 0.95
    base = rng.normal(0, 1, 64)
    E = np.vstack([base + 0.3 * rng.normal(0, 1, (2, 64)), rng.normal(0, 1, (50, 64))]).astype(np.float32)
    D = B.dense(*B.borrowed_codes(E, 300, 60, 0), 300)        # rows 0, 1 alike; 2.. unrelated
    assert D[0] @ D[1] > 3 * np.abs(D[0] @ D[2:].T).mean()


def test_confidence_rules():
    from triadic.text_dual_borrow import confidence, zs
    flat = zs(np.zeros(50))
    sharp = zs(np.r_[10.0, np.zeros(49)])
    tie = zs(np.r_[10.0, 10.0, np.zeros(48)])
    assert confidence(flat, "peak") == 0 and confidence(sharp, "peak") > 5
    assert confidence(sharp, "gap") > 5 and confidence(tie, "gap") < 1e-6 and confidence(tie, "fixed") == 1.0
