import numpy as np

from phase2.ties_merge import merge, ties_delta, trim, trit_stats

W = "l.weight"
S = "l.scale"


def params(codes, scale=1.0):
    return {W: np.array(codes, np.float32), S: np.array([scale], np.float32)}


def test_trim_keeps_top_fraction():
    d = np.array([0.1, -3.0, 0.5, 2.0])
    assert trim(d, 0.5).tolist() == [0.0, -3.0, 0.0, 2.0]
    assert trim(d, 1.0) is d


def test_ties_delta_elects_by_sum_and_averages_agreeing():
    a = np.array([1.0, 1.0, 2.0, 1.0, 0.0])
    b = np.array([1.0, -1.0, -1.0, 3.0, 0.0])
    # agree; tie -> 0; sum elects +, keeps a's 2; both +, mean 2; nobody moved
    assert ties_delta([a, b]).tolist() == [1.0, 0.0, 2.0, 2.0, 0.0]


def test_ties_delta_count_vote():
    a, b, c = np.array([2.0]), np.array([-1.0]), np.array([-1.0])
    assert ties_delta([a, b, c], "sum").tolist() == [0.0]  # 2 - 1 - 1: no sign elected
    assert ties_delta([a, b, c], "count").tolist() == [-1.0]  # two forks against one


def test_trit_ties_merges_disjoint_moves_and_keeps_base_on_conflict():
    base = params([0, 0, 1, -1, 0, 1])
    a = params([1, 0, 0, -1, 1, -1])
    b = params([0, -1, 1, 1, -1, -1])
    m = merge(base, [a, b], {W}, "ties")
    # a only; b only; a only; b only (delta +2); conflict -> base; both agree
    assert m[W].tolist() == [1, -1, 0, 1, 0, -1]


def test_trit_merges_stay_ternary():
    rng = np.random.default_rng(0)
    base, *forks = (params(rng.integers(-1, 2, 64), rng.uniform(0.5, 2)) for _ in range(4))
    for method in ("avg", "task", "ties"):
        m = merge(base, forks, {W}, method)
        assert set(np.unique(m[W])) <= {-1.0, 0.0, 1.0}, method
        assert m[S].shape == (1,)


def test_avg_requantizes_dequantized_mean():
    a = params([1, 1, 0, -1], 2.0)
    b = params([1, -1, 0, -1], 2.0)
    m = merge(a, [a, b], {W}, "avg")  # mean weights [2, 0, 0, -2], absmean 1
    assert m[W].tolist() == [1, 0, 0, -1]
    assert np.allclose(m[S], 1.0)


def test_trit_stats():
    base = params([0, 0, 0, 0])
    a, b = params([1, 1, 0, 0]), params([1, -1, 1, 0])
    s = trit_stats(base, [a, b], {W})
    assert s["moved"] == [0.5, 0.75] and s["both_moved"] == 0.5 and s["conflict"] == 0.25


def test_split_trit_and_float_methods():
    base = {**params([0, 0], 1.0), "e": np.array([0.0, 0.0])}
    a = {**params([1, 0], 2.0), "e": np.array([1.0, 0.0])}
    b = {**params([0, -1], 4.0), "e": np.array([0.0, 3.0])}
    m = merge(base, [a, b], {W}, "ties/a")
    assert m[W].tolist() == [1, -1] and m[S].tolist() == [2.0] and m["e"].tolist() == [1.0, 0.0]
    m = merge(base, [a, b], {W}, "a/ties@1")
    assert m[W].tolist() == [1, 0] and m[S].tolist() == [3.0] and m["e"].tolist() == [1.0, 3.0]
    m = merge(base, [a, b], {W}, "base/avg")
    assert m[W].tolist() == [0, 0] and m[S].tolist() == [3.0]
