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
