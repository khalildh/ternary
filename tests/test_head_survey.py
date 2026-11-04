"""lens/head_survey.py: the detectors on planted attention patterns, the classifier, and the CLI on a tiny model."""

import json

import numpy as np
import pytest

from lens import head_survey as HS
from lens import inspector as I
from test_chat import tiny_tokenizer
from test_dla import hybrid_ckpt
from test_int_forward import random_float_model
from tern import intref as R
from tern import intref_hybrid_decode as HD

T, V = 64, 50


def onehot(tgt):
    P = np.zeros((len(tgt), len(tgt)))
    P[np.arange(len(tgt)), tgt] = 1
    return P


def norm_rows(W):
    W = W * np.tril(np.ones(W.shape))
    return W / W.sum(-1, keepdims=True)


class Planted:
    """A fake model: layer 0's heads have planted behaviors (by name below), layer 1 is uniform except head 7, which
    is a random softmax."""
    NAMES = ["sink", "prev", "self", "offset3", "induction", "window8", "set56", "content"]
    L, H, V, max_len = 2, 8, V, T
    info = {"model": "planted"}

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def attention(self, ids):
        ids = np.asarray(ids)
        T_ = len(ids)
        q = np.arange(T_)
        same, ind, _ = HS.recent_same(ids)
        member = np.zeros(V, bool)
        member[[5, 6]] = True
        st, _ = HS.recent_in_set(ids, member)
        win = (q[:, None] - q[None, :] >= 0) & (q[:, None] - q[None, :] < 8)
        w = np.where(ids < 10, 8.0, 1.0)
        l0 = np.stack([onehot(np.zeros(T_, int)), onehot(np.maximum(q - 1, 0)), np.eye(T_),
                       onehot(np.where(q >= 3, q - 3, 0)), onehot(ind), norm_rows(win.astype(float)),
                       onehot(st), norm_rows(np.broadcast_to(w, (T_, T_)).copy())])
        uni = norm_rows(np.ones((T_, T_)))
        rnd = norm_rows(np.exp(self.rng.normal(0, 3, (T_, T_))))
        return [l0, np.stack([uni] * 7 + [rnd])]


def corpus(path, n=6000, seed=0):
    """Random tokens with repeated segments (so induction differs from prev / same-token)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        seg = list(rng.integers(0, V, rng.integers(8, 20)))
        out += seg + list(rng.integers(0, V, rng.integers(0, 6))) + seg
    np.asarray(out[:n], np.uint16).tofile(path)
    return path


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    d = tmp_path_factory.mktemp("hs")
    corpus(d / "valid.bin")
    return HS.survey(Planted(), d, seqs=40, cal=12)


def heads(rep, layer):
    return {e["head"]: e for e in rep["heads"] if e["layer"] == layer}


def test_detectors_unit():
    ids = [3, 4, 3, 5, 4, 3]
    same, ind, d = HS.recent_same(ids)
    assert d.tolist() == [False, False, True, False, True, True]
    assert same[d].tolist() == [0, 1, 2] and ind[d].tolist() == [1, 2, 3]
    m = np.zeros(10, bool)
    m[5] = True
    t, d = HS.recent_in_set(ids, m)
    assert d.tolist() == [False] * 3 + [True] * 3 and t[d].tolist() == [3, 3, 3]
    # a fixed blend by offset is recovered from its per-offset sums
    f = np.array([4.0, 2, 1, 0.5] + [0.1] * 12)
    Tn = len(f)
    P = np.zeros((Tn, Tn))
    for qq in range(Tn):
        P[qq, :qq + 1] = f[qq - np.arange(qq + 1)]
        P[qq] /= P[qq].sum()
    g = HS.Geometry(Tn, 1, 8)
    prof = np.bincount(g.toff, weights=P[1:][g.tq, g.tk], minlength=Tn)
    fit = HS.fit_blend(prof, 1, 0)
    assert np.allclose(fit / fit[0], f / f[0], rtol=1e-6)
    # k-means and the token set
    x = np.array([0.0, 0.01, 2.0, 2.02, -1.0])
    cen, lab = HS.kmeans1d(x, np.ones(5), 3)
    assert len(set(lab[:2])) == 1 and len(set(lab[2:4])) == 1 and len(set(lab)) == 3
    mass, u = np.ones(20), np.ones(20)
    mass[[3, 7]] = 50
    ids_, cov, base = HS.token_set(mass, u, cov=0.8)
    assert sorted(ids_) == [3, 7] and cov == pytest.approx(100 / 118) and base == pytest.approx(0.1)


def test_planted_rules(planted):
    h = heads(planted, 0)
    want = {0: "rule:sink", 1: "rule:prev", 2: "rule:self", 3: "rule:offset-3", 4: "rule:induction", 6: "rule:set"}
    for k, label in want.items():
        assert h[k]["label"] == label, (k, h[k]["label"], h[k]["rules"])
        assert h[k]["best_fid"] == pytest.approx(1.0) and h[k]["best_mass"] == pytest.approx(1.0)
        assert h[k]["sharp99"] == 1 and h[k]["eff"]["mean"] == pytest.approx(1) and h[k]["n90"]["mean"] == 1
    assert h[3]["rules"]["offset"]["k"] == 3
    # the induction head is not the previous-token or the same-token head
    assert h[4]["rules"]["prev"]["fid"] < 0.5 and h[4]["rules"]["same"]["fid"] < 0.5
    assert 0.2 < h[4]["rules"]["induction"]["coverage"] < 1
    # the token set head: its set is {5, 6}
    ts = h[6]["token_set"]
    assert sorted(m["id"] for m in ts["members"]) == [5, 6] and ts["coverage"] == pytest.approx(1)
    assert sorted(m["id"] for m in h[6]["rule_set"]["members"]) == [5, 6]
    assert ts["lift"] > 5
    # the sink head is positional too (offset+sink), the prev head too (rules win)
    assert h[0]["positional"]["tv_offset_sink"] < 1e-6 and h[1]["positional"]["score"] > 0.99


def test_mostly_sink_is_not_a_far_offset():
    """A head on position 0 but at every 20th query (there: the previous token) is a sink head, not offset-(T - 1):
    the offset is the k with the most hits, not the best share of its few queries (docs/tfs_lens.md)."""
    class MostlySink:
        L, H, V, max_len = 1, 1, V, T
        info = {"model": "mostly-sink"}

        def attention(self, ids):
            q = np.arange(len(ids))
            return [onehot(np.where(q % 20 == 0, np.maximum(q - 1, 0), 0))[None]]

    rng = np.random.default_rng(0)
    m = MostlySink()
    S = HS.Survey(1, 1, V, T)
    W = [rng.integers(0, V, T) for _ in range(6)]
    S.calibrate((w, m.attention(w)) for w in W[:2])
    for w in W[2:]:
        S.add(w, m.attention(w))
    h = S.report()["heads"][0]
    assert h["label"] == "rule:sink", (h["label"], h["rules"]["offset"])
    assert h["best_fid"] == pytest.approx(60 / 63)


def test_planted_blends_and_content(planted):
    h, h1 = heads(planted, 0), heads(planted, 1)
    w = h[5]                                         # uniform over the last 8 positions
    assert w["label"] == "fixed-blend" and w["positional"]["score"] > 0.99
    assert w["eff"]["mean"] == pytest.approx(np.mean(np.minimum(np.arange(2, T + 1), 8)))
    assert w["best_fid"] == pytest.approx(1) and w["best_mass"] < 0.7   # argmax ties: a rule would not harden
    assert w["sharp90"] == 0
    c = h[7]                                         # weights 8 : 1 by key token class
    assert c["category"] == "content" and c["classes"]["estimate"] == 2, c["classes"]
    assert c["positional"]["score"] < 0.8
    for k in range(7):
        assert h1[k]["label"] == "fixed-blend" and h1[k]["positional"]["score"] > 0.99
    assert h1[7]["label"] == "opaque" and h1[7]["classes"]["estimate"] is None
    s = planted["summary"]
    assert s["counts"] == {"rule": 6, "fixed-blend": 8, "content": 1, "opaque": 1}
    assert s["by_layer"][0] == {"rule": 6, "fixed-blend": 1, "content": 1, "opaque": 0}
    assert s["rules"] == {"sink": 1, "prev": 1, "self": 1, "offset-3": 1, "induction": 1, "set": 1}
    json.dumps(planted)
    md = HS.markdown(planted)
    assert md.count("\n| 0 | ") == 8 + 1 and "rule:induction" in md       # 8 head rows + the by-layer row


def test_thresholds_are_parameters(tmp_path):
    corpus(tmp_path / "valid.bin")
    rep = HS.survey(Planted(), tmp_path, seqs=6, cal=4, thr={"positional": 1.01, "class_tv": 0.0})
    h = heads(rep, 0)
    assert h[5]["category"] == "opaque" and rep["thresholds"]["positional"] == 1.01


def test_hybrid_attention_is_the_trace(tmp_path):
    d = hybrid_ckpt(tmp_path)
    m = HS.HybridModel(d)
    ids = list(np.random.default_rng(0).integers(0, 70, 16))
    cfg, par = HD.load_params(str(d))
    tr = I.trace_hybrid(cfg, par, ids)
    a = m.attention(ids)
    assert len(a) == 2 and all(np.array_equal(x, y) for x, y in zip(a, tr.attn))
    assert all(x.shape == (2, 16, 16) for x in a)


def test_cli_hybrid(tmp_path, capsys):
    d = hybrid_ckpt(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    np.random.default_rng(1).integers(0, 70, 4000).astype(np.uint16).tofile(data / "valid.bin")
    tiny_tokenizer(data / "tokenizer.json")
    HS.main(["--model", str(d), "--data", str(data), "--seqs", "6", "--cal", "4", "--out",
             str(tmp_path / "out" / "rep.json"), "--thr", "rule_fid=0.8"])
    assert "4 heads:" in capsys.readouterr().out
    rep = json.loads((tmp_path / "out" / "rep.json").read_text())
    md = (tmp_path / "out" / "rep.md").read_text()
    assert rep["windows"] == 6 and rep["seq_len"] == 16 and len(rep["heads"]) == 4
    assert rep["thresholds"]["rule_fid"] == 0.8 and rep["tokenizer"].endswith("tokenizer.json")
    assert sum(rep["summary"]["counts"].values()) == 4 and "| L | H | label |" in md
    assert rep["queries_per_head"] == 6 * 15


def test_int_model(tmp_path):
    p = tmp_path / "m.npz"
    np.savez(p, **R.quantize_model(random_float_model(4, vocab=37)))
    np.random.default_rng(2).integers(0, 37, 2000).astype(np.uint16).tofile(tmp_path / "t.bin")
    rep = HS.survey(p, tmp_path / "t.bin", seqs=3, seq_len=12, cal=2)
    assert len(rep["heads"]) == rep["layers"] * rep["heads_per_layer"] and rep["seq_len"] == 12
