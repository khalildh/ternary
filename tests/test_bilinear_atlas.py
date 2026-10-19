"""bilinear/atlas.py and bilinear/concept.py (docs/bilinear.md "Token atlas", "Concept map") on tiny random hybrids:
the stored fields are M_v's (norms, singular values, pairs, the channel and its projection), subsets agree with the
full atlas, the summaries and the word query run, and a tc-mlp transcoder's concept map matches direct SVDs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bilinear import atlas as AT
from bilinear import concept as CO
from bilinear import core as BC
from test_dla import hybrid_ckpt
from test_tc_inspector import tc_params

ROOT = Path(__file__).resolve().parent.parent


class Tok:
    """A stand-in tokenizer: token i is "t{i}"; text "t5" (or "5") encodes to [5]."""

    def encode(self, s):
        return [int(s.strip().lstrip("t"))]

    def decode(self, ids):
        return "".join(f"t{i}" for i in ids)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("atl")
    ck = hybrid_ckpt(d)
    m = BC.Model.load(ck, tokenizer=False)
    V = m.cfg.V
    wins = AT.sample_windows(V, data="/nonexistent", n=3, T=12)
    counts = (np.arange(V) % 7 * 10, np.arange(V) % 3)
    AT.build(m, d / "atlas", windows=wins, counts=counts, ckpt=ck, log=lambda *a: None)
    return m, ck, d, wins, counts


def test_fields(built):
    m, ck, d, wins, _ = built
    at = AT.Atlas(d / "atlas")
    ma, mb, G, _, _ = AT.code_stats(m, wins)
    U = AT.directions(m, at.ids)
    assert at.A.shape == (m.NL, m.cfg.V, 2, m.F) and at.A.dtype == np.float16 and at.s.shape == (m.NL, m.cfg.V, 4)
    for j, l in enumerate(at.layers):
        for v in (0, 7, 41):
            M = BC.M_u(m, l, U[v].astype(np.float64))
            S = np.linalg.svd(M, compute_uv=False)
            assert at.fro[j, v] == pytest.approx(np.linalg.norm(M), rel=1e-4)
            assert np.allclose(at.s[j, v], S[:4], rtol=1e-4, atol=1e-7)
            a, b = at.A[j, v, 0].astype(np.float64), at.B[j, v, 0].astype(np.float64)
            assert a @ ma[l] >= -1e-3                                        # the sign convention
            assert a @ M @ b == pytest.approx(S[0], rel=2e-3)                 # float16 directions
            g = ma[l] @ M @ mb[l]
            assert at.chan[j, v] == pytest.approx(g, rel=1e-4, abs=1e-7)
            assert at.mean_w[j, v] == pytest.approx(m.sqd * (M * G[l]).sum(), rel=1e-4, abs=1e-7)
            fp2 = np.linalg.norm(M) ** 2 - np.linalg.norm(ma[l] @ M) ** 2 - np.linalg.norm(M @ mb[l]) ** 2 + g ** 2
            assert at.fro_p[j, v] ** 2 == pytest.approx(fp2, rel=1e-3, abs=1e-8)
            Pa, Pb = np.eye(m.F) - np.outer(ma[l], ma[l]), np.eye(m.F) - np.outer(mb[l], mb[l])
            assert at.s1_p[j, v] == pytest.approx(np.linalg.svd(Pa @ M @ Pb, compute_uv=False)[0], rel=1e-4)
    p = at.profile()
    assert np.allclose(p.sum(1), 1) and p.shape == (m.cfg.V, m.NL)
    assert np.all(at.channel_share() <= 1 + 1e-5)
    s = at.sim(0, 5)
    assert s[5] == pytest.approx(1, abs=2e-3) and np.all(np.abs(s) <= 1 + 2e-3)


def test_subset_matches(built, tmp_path):
    m, ck, d, wins, counts = built
    ids = [3, 9, 40]
    AT.build(m, tmp_path / "sub", ids=ids, layers=[1], windows=wins, counts=counts, log=lambda *a: None)
    full, sub = AT.Atlas(d / "atlas"), AT.Atlas(tmp_path / "sub")
    assert list(sub.ids) == ids and sub.layers == [1]
    for k in AT.FIELDS:
        assert np.allclose(np.asarray(getattr(sub, k)[0], np.float64), np.asarray(getattr(full, k)[1, ids], np.float64))
    assert list(sub.meta["counts"]) == list(counts[0][ids])


def test_summary_and_word(built):
    m, ck, d, _, _ = built
    at = AT.Atlas(d / "atlas")
    pieces = [f"t{i}" for i in at.ids]
    s = AT.summarize(at, pieces, AT.directions(m, at.ids), {"g": [1, 2, 3, 4], "tiny": [5]})
    assert set(s["by_kind"]) and len(s["least_written"]) == 15 and "tiny" not in s["groups"]
    g = s["groups"]["g"]
    assert len(g["per_layer"]) == m.NL and -1 <= g["u_cos_within"] <= 1
    assert sum(v["n"] for v in s["by_freq"].values()) == m.cfg.V
    json.dumps(s)
    r = AT.word(d / "atlas", "t7", ckpt=str(ck), tok=Tok(), n=4)
    assert r["id"] == 7 and len(r["layers"]) == m.NL and abs(sum(r["profile"]) - 1) < 1e-9
    L = r["layers"][1]
    assert len(L["pairs"]) == 2 and len(L["pairs"][0]["a+"]) == 4 and len(L["neighbors"]) == 4
    assert all(o["id"] != 7 for o in L["neighbors"]) and "u_cos" in L["neighbors"][0]
    assert L["push"] == pytest.approx(float(at.s[1, 7, 0]) * m.sqd)
    with pytest.raises(KeyError):
        AT.word(d / "atlas", 999, ckpt=str(ck), tok=Tok(), labels=False)


def test_kinds():
    assert [AT.token_kind(p, i) for p, i in [("<|x|>", 0), (" Paris", 100), (" the", 101), ("ing", 102), (" 12", 103),
                                              (" ,", 104), ("\n", 105), ("x2", 106)]] == \
        ["special", "word_cap", "word", "subword", "digits", "punct", "whitespace", "mixed"]
    k = AT.kinds(["a", " b", " c"], np.array([20, 21, 22]), np.array([100, 100, 0]), np.array([0, 0, 50]))
    assert k[2] == "code" and k[0] != "code"
    assert AT.freq_bucket(0) == "0" and AT.freq_bucket(5) == "1e0" and AT.freq_bucket(1234) == "1e3"


def test_concept_map(built, tmp_path):
    from chat import dictionaries as Dm
    m, ck, d, wins, _ = built
    p, cfg = tc_params("mlp", 24, 4, seed=1)
    tc = tmp_path / "tc"
    tc.mkdir()
    path = Dm.write_transcoder(tc / "l1-mlp.npz", p, cfg, {"layer": 1, "checkpoint": str(ck)})
    p2, cfg2 = tc_params("sparse", 6, 2, seed=2)
    Dm.write_transcoder(tc / "l1-sparse.npz", p2, cfg2, {"layer": 1, "checkpoint": str(ck)})
    found = CO.find_dictionaries(tmp_path)
    assert {Path(f["path"]).name for f in found} == {"l1-mlp.npz", "l1-sparse.npz"}
    assert all(f["checkpoint"] == str(ck) for f in found) and CO.same_weights(ck, ck)
    r = CO.concept_map(m, path, wins, tmp_path / "out", n_show=3, log=lambda *a: None)
    assert r["layer"] == 1 and r["n"] == 24 and len(r["features"]) == min(3, r["live"])
    z = np.load(tmp_path / "out" / "l1-mlp.npz")
    W = p["W_dec"] / np.linalg.norm(p["W_dec"], axis=1, keepdims=True)
    for g in (0, 5):
        for l in range(m.NL):
            S = np.linalg.svd(BC.M_u(m, l, W[g].astype(np.float64)), compute_uv=False)
            assert z["push"][g, l] == pytest.approx(S[0] * m.sqd, rel=1e-4)
    d1 = CO.load(path, ck)
    cnt, where, best = CO.usage(m, d1, wins)
    assert z["uses"].tolist() == cnt.tolist() and cnt.sum() <= 4 * sum(len(w) - 1 for w in wins)
    f = r["features"][0]
    assert len(f["pair0"]["a_reading_features"]) == 3 and abs(f["pair0"]["a_reading_features"][0][1]) <= 1 + 1e-9
    assert CO.concept_map(m, tc / "l1-sparse.npz", wins)["skipped"]


def test_cli_atlas(built, tmp_path):
    m, ck, d, _, _ = built
    out = tmp_path / "a"
    r = subprocess.run([sys.executable, "-m", "bilinear", "atlas", str(ck), "--ids", "1,2,3,4,5", "--layers", "0",
                        "--windows", "2", "--window-len", "8", "--out", str(out)], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "full atlas" in r.stdout and (out / "summary.json").exists()
    assert AT.Atlas(out).A.shape == (1, 5, 2, m.F)
