"""Attribution graphs (chat/attribution.py, docs/attribution.md) on tiny random models: every target's direct
contributions sum to its value (exact), the replacement reproduces the trace, an exact transcoder has replacement score
1, pruning respects its caps, the output is JSON."""

import json

import numpy as np
import pytest
from test_int_forward import random_float_model

from lens import attribution as A
from chat.engine import HybridRefBackend, RefBackend
from tern import intref as R
from tern import intref_hybrid as IH


class TC:
    """A transcoder of the contract chat/dictionaries.py follows: TopK(ReLU((x - pre_bias) W_enc + b_enc))."""

    def __init__(self, W_enc, b_enc, W_dec, b_dec, pre_bias, k):
        self.W_enc, self.b_enc, self.W_dec, self.b_dec, self.pre_bias, self.k = W_enc, b_enc, W_dec, b_dec, pre_bias, k

    def encode(self, x):
        a = np.maximum((x - self.pre_bias) @ self.W_enc + self.b_enc, 0)
        np.put_along_axis(a, np.argsort(-a, axis=-1, kind="stable")[:, self.k:], 0, -1)
        return a

    def decode(self, a):
        return a @ self.W_dec + self.b_dec


class TritTC(TC):
    """sae/model.py's trit / trit2 kinds (select="token", scale="ls") in the contract: the k largest |pre| kept as
    their signs z (trit2: |z| = 2 where |pre| > 1.5 x the row's mean selected |pre|), the per-token least-squares
    scale s = max(<D^T z, x - b_dec> / |D^T z|^2, 0); encode returns the signed activations s z, decode a W_dec + b_dec
    (pre_bias = b_dec, as the SAE centers on its decoder bias)."""

    def __init__(self, W_dec, b_dec, k, b_enc=None, two=False):
        super().__init__(W_dec.T.copy(), np.zeros(len(W_dec)) if b_enc is None else b_enc, W_dec, b_dec, b_dec, k)
        self.two = two

    def encode(self, x):
        xc = x - self.b_dec
        pre = xc @ self.W_enc + self.b_enc
        mask = np.zeros(pre.shape)
        np.put_along_axis(mask, np.argsort(-np.abs(pre), axis=-1, kind="stable")[:, :self.k], 1, -1)
        z = np.where(pre >= 0, 1.0, -1.0) * mask
        if self.two:
            t = (np.abs(pre) * mask).sum(-1, keepdims=True) / mask.sum(-1, keepdims=True) + 1e-6
            z = z * np.where(np.abs(pre) * mask > 1.5 * t, 2.0, 1.0)
        u = z @ self.W_dec
        s = np.maximum((u * xc).sum(-1, keepdims=True) / ((u * u).sum(-1, keepdims=True) + 1e-8), 0)
        return s * z


def trit_tc(mid, out, m=64, k=6, seed=0, two=False):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(m, mid.shape[1]))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    return TritTC(W, out.mean(0), k, rng.normal(0, 0.01, m), two)


def fit(mid, out, F=96, k=8, seed=0):
    """Random encoder, least-squares decoder on the trace itself (b_dec: the mean output)."""
    rng = np.random.default_rng(seed)
    D = mid.shape[1]
    tc = TC(rng.normal(0, D ** -0.5, (D, F)), rng.normal(0, 0.05, F), None, out.mean(0), mid.mean(0), k)
    tc.W_dec = np.linalg.lstsq(tc.encode(mid), out - tc.b_dec, rcond=None)[0]
    return tc


def exact(mid, out):
    """A transcoder exact on this trace: feature t fires at position t only (T <= D), decoding position t's output."""
    T, D = mid.shape
    tc = TC(np.linalg.pinv(mid), np.zeros(T), None, np.zeros(D), np.zeros(D), 1)
    a = tc.encode(mid)
    assert np.array_equal(np.argmax(a, 1), np.arange(T)) and (a > 0).sum() == T
    tc.W_dec = out / np.diag(a)[:, None]
    return tc


def tcs_of(lin, make=fit):
    return {l: make(lin.mid[l], lin.x[l + 1] - lin.mid[l]) for l in range(lin.n_layers)}


IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 44, 2, 9]


@pytest.fixture(scope="module")
def intmodel(tmp_path_factory):
    p = tmp_path_factory.mktemp("attr") / "m.npz"
    np.savez(p, **R.quantize_model(random_float_model(3)))
    return p


@pytest.fixture(scope="module", params=[1, 4], ids=["kvq1", "kvq4"])
def hybrid(tmp_path_factory, request):
    """A random hybrid checkpoint as tests/test_hybrid_decode.py's (V D NL H F KVQ B T = 70 32 2 2 6 kvq 1 16)."""
    d = tmp_path_factory.mktemp("hyb")
    cfgv = [70, 32, 2, 2, 6, request.param, 1, 16]
    V, D, NL, _, F = cfgv[:5]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(d / "cfg.npy", np.array(cfgv, dtype=np.int64))
    s = d / "step_00001"
    s.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(s / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(s / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(s / f"{n}.npy", par[n].astype(np.int64))
    return HybridRefBackend(s)


def check_exact(lin, tcs, atol=1e-9):
    """Every target's direct contributions sum to its value; the replacement's residual stream is the trace's."""
    target = int(np.argmax(lin.trace.logits[-1]))
    at = A.Attribution(lin, tcs, target)
    assert len(at.feat_rows) == at.nF > 0                     # every feature's row computed (tiny model)
    w = lin.readout(target, at.pos)
    assert abs(at.rows[0].sum() - w @ lin.x[-1][at.pos]) < atol * max(1, abs(at.values[0]))
    fr = at.feat_rows
    assert np.allclose(at.values[1:] + at.f_const[fr], at.f_act[fr], rtol=0, atol=atol)
    # the sources at their actual values reproduce the trace through the frozen linear model
    ffn = [lin.x[l + 1] - lin.mid[l] for l in range(lin.n_layers)]
    xs, mids = lin.replay(ffn)
    assert all(np.allclose(a, b, rtol=0, atol=1e-9) for a, b in zip(xs + mids, lin.x + lin.mid))
    # the features and errors decompose each FFN output exactly
    for l in range(lin.n_layers):
        sel = at.f_layer == l
        dec = np.zeros_like(ffn[l])
        np.add.at(dec, at.f_pos[sel], at.f_act[sel, None] * tcs[l].W_dec[at.f_feat[sel]])
        assert np.allclose(dec + at.err_ffn[l], ffn[l], rtol=0, atol=1e-9)
    return at


def test_int_contributions_are_exact(intmodel):
    b = RefBackend(intmodel)
    lin = A.linearize(b, IDS)
    assert np.array_equal(np.rint(lin.trace.logits * 65536).astype(np.int64), R.forward_seq(b.M, IDS))
    check_exact(lin, tcs_of(lin))
    # approximations: the attention's frozen linear map vs the integer attention (int8 inputs, rounding): ~1%
    for l, r in enumerate(lin.attn_res):
        assert np.linalg.norm(r) < 0.03 * np.linalg.norm(lin.mid[l] - lin.x[l])
    # the linear readout vs the integer head: the final norm's int8 quantization is off by at most half a unit a
    # per element (q = round(v 127 / m)), so a logit by at most a / 2 ||E_v||_1, plus the head's rounding
    xi = np.rint(lin.x[-1] * 65536).astype(np.int64)
    _, a = R.inorm(xi, b.M["norm"])
    unit = a / 2.0 ** 24
    bound = 0.5 * unit[:, None] * np.abs(lin.E).sum(1)[None, :] + 2.0 ** -15
    gap = np.abs(lin.logits() - lin.trace.logits)
    assert np.all(gap <= bound * 1.01) and gap.max() > 0


def test_hybrid_contributions_are_exact(hybrid):
    lin = A.linearize(hybrid, IDS)
    from tern import intref_hybrid_decode as HD
    assert np.array_equal(np.rint(lin.trace.logits * 65536).astype(np.int64),
                          HD.train_logits(hybrid.cfg, hybrid.par, IDS))
    check_exact(lin, tcs_of(lin, lambda m, o: fit(m, o, F=48, k=6)))
    for l, r in enumerate(lin.attn_res):
        assert np.linalg.norm(r) < 0.05 * np.linalg.norm(lin.mid[l] - lin.x[l])
    assert np.abs(lin.logits() - lin.trace.logits).max() < 0.05 * np.abs(lin.trace.logits).max()


def test_exact_transcoder_scores_one(intmodel):
    exact_scores_one(RefBackend(intmodel))


def test_exact_transcoder_scores_one_hybrid(hybrid):
    exact_scores_one(hybrid)


def exact_scores_one(b):
    lin = A.linearize(b, IDS)
    tcs = tcs_of(lin, exact)
    target = int(np.argmax(lin.trace.logits[-1]))
    # without the attention gaps (the linearized model itself) the errors are 0: replacement and completeness 1
    at = A.Attribution(lin, tcs, target, attn_res=False)
    repl, compl = at.scores()
    assert abs(repl - 1) < 1e-9 and abs(compl - 1) < 1e-9
    # its target is the linearized model's: the trace replayed without the gaps
    xs, _ = lin.replay([lin.x[l + 1] - lin.mid[l] for l in range(lin.n_layers)], attn_res=False)
    assert abs(at.rows[0].sum() - lin.readout(target, at.pos) @ xs[-1][at.pos]) < 1e-9
    # with them, only the attention's rounding is error
    repl, _ = A.Attribution(lin, tcs, target).scores()
    assert 0.9 < repl < 1
    g = A.graph_of(lin, fit_all(lin))
    assert g["replacement_score"] < repl


def fit_all(lin):
    return tcs_of(lin, lambda m, o: fit(m, o, F=48, k=4))


def test_graph_json_and_pruning(intmodel):
    b = RefBackend(intmodel)
    lin = A.linearize(b, IDS)
    tcs = tcs_of(lin)
    pieces = lambda ids: [f"<{i}>" for i in ids]
    g = A.graph(b, IDS + [4, 4], tcs, pos=len(IDS) - 1, pieces=pieces, max_nodes=30)
    g2 = json.loads(json.dumps(g))
    assert g2 == g
    assert g["pos"] == len(IDS) - 1 and g["tokens"] == IDS + [4, 4] and g["n_layers"] == 2
    top = int(np.argmax(lin.trace.logits[-1]))
    assert g["target"]["id"] == top and abs(g["target"]["logit"] - lin.trace.logits[-1, top]) < 1e-12
    assert 0 < g["target"]["prob"] <= 1 and 0 < g["replacement_score"] < 1 and 0 < g["completeness"] <= 1
    ids = [n["id"] for n in g["nodes"]]
    assert len(ids) == len(set(ids)) <= 30
    types = {n["type"] for n in g["nodes"]}
    assert {"embedding", "logit", "feature"} <= types
    emb = [n for n in g["nodes"] if n["type"] == "embedding"]
    assert len(emb) == len(IDS) and emb[0]["label"] == "tok '<0>'" and all(n["layer"] == -1 for n in emb)
    logit = [n for n in g["nodes"] if n["type"] == "logit"]
    assert len(logit) == 1 and logit[0]["layer"] == 2 and logit[0]["pos"] == len(IDS) - 1
    assert all(n["pos"] <= g["pos"] for n in g["nodes"])
    for n in g["nodes"]:
        if n["type"] == "feature":
            assert n["activation"] > 0 and 0 <= n["layer"] < 2 and n["feature"] is not None
    known = set(ids)
    assert g["edges"] and all(e["source"] in known and e["target"] in known for e in g["edges"])
    layer = {n["id"]: n["layer"] for n in g["nodes"]}
    assert all(layer[e["source"]] <= layer[e["target"]] for e in g["edges"])
    # tighter thresholds keep fewer nodes and edges; the full graph's edges into the logit sum to its value
    small = A.graph(b, IDS, tcs, node_threshold=0.3, edge_threshold=0.5, max_nodes=200)
    big = A.graph(b, IDS, tcs, node_threshold=1.0, edge_threshold=1.0, max_nodes=10_000)
    assert len(small["nodes"]) <= len(big["nodes"]) and len(small["edges"]) < len(big["edges"])
    into = sum(e["weight"] for e in big["edges"] if e["target"].startswith("logit"))
    assert abs(into - big["stats"]["linear_value"]) < 1e-9
    # another target, an earlier position
    g3 = A.graph(b, IDS, tcs, pos=4, target=7)
    assert g3["target"]["id"] == 7 and g3["pos"] == 4 and all(n["pos"] <= 4 for n in g3["nodes"])
    with pytest.raises(IndexError):
        A.graph(b, IDS, tcs, pos=len(IDS))


def test_missing_transcoder_and_feature_cap(intmodel):
    """A layer without a transcoder: its whole FFN output is the error node; a feature-row cap leaves the rest as
    sources: the logit's total stays exact."""
    lin = A.linearize(RefBackend(intmodel), IDS)
    tcs = {1: fit(lin.mid[1], lin.x[2] - lin.mid[1])}
    target = int(np.argmax(lin.trace.logits[-1]))
    at = A.Attribution(lin, tcs, target, max_feature_nodes=5)
    assert len(at.feat_rows) == 5 and (at.f_layer == 1).all()
    assert abs(at.rows[0].sum() - lin.readout(target, at.pos) @ lin.x[-1][at.pos]) < 1e-9
    assert np.allclose(at.err_ffn[0], lin.x[1] - lin.mid[0])


def test_no_layers(tmp_path):
    """A model without layers: the logit is the embeddings' through the frozen final norm."""
    p = tmp_path / "m0.npz"
    np.savez(p, **R.quantize_model(random_float_model(1, layers=0)))
    b = RefBackend(p)
    g = A.graph(b, IDS, {}, node_threshold=1.0, edge_threshold=1.0)
    assert {n["type"] for n in g["nodes"]} == {"embedding", "logit"} and g["replacement_score"] == 1.0
    into = [e for e in g["edges"] if e["target"].startswith("logit")]
    assert [e["source"] for e in into] == [f"emb.{len(IDS) - 1}"]
    assert abs(into[0]["weight"] - g["stats"]["linear_value"]) < 1e-9 and abs(g["stats"]["head_gap"]) < 0.05


def test_attention_vjp_is_the_transpose(intmodel, hybrid):
    """The backward pass is the forward map's transpose: <G, A x> == <A^T G, x>."""
    rng = np.random.default_rng(0)
    for b in (RefBackend(intmodel), hybrid):
        lin = A.linearize(b, IDS)
        for layer in lin.layers:
            x, G = rng.normal(size=lin.x[0].shape), rng.normal(size=(2,) + lin.x[0].shape)
            lhs = (G * layer.forward(x)[None]).sum((1, 2))
            rhs = (layer.vjp(G) * x[None]).sum((1, 2))
            assert np.allclose(lhs, rhs, rtol=1e-10)


@pytest.mark.parametrize("two", [False, True], ids=["trit", "trit2"])
def test_signed_codes(intmodel, hybrid, two):
    """Ternary-code transcoders (sae/model.py's trit kinds): features are active with either sign; the frozen gate
    c = s z / pre (the active set, the signs and the per-token scale fixed) keeps every target's total exact."""
    both = False
    for b in (RefBackend(intmodel), hybrid):
        lin = A.linearize(b, IDS)
        tcs = tcs_of(lin, lambda m, o: trit_tc(m, o, two=two))
        at = check_exact(lin, tcs)
        assert (at.f_act < 0).any() and (at.f_act > 0).any() and (at.f_gain > 0).all()
        assert np.allclose(at.f_gain * at.f_pre, at.f_act, rtol=1e-12, atol=0)
        if two:                                            # some row has both levels: |s z| = s and 2 s
            a = np.abs(np.concatenate([tcs[l].encode(lin.mid[l]) for l in tcs]))
            both |= any(np.isclose(r[r > 0].max(), 2 * r[r > 0].min()) for r in a if (r > 0).any())
        g = json.loads(json.dumps(A.graph_of(lin, tcs, node_threshold=1.0, edge_threshold=1.0, max_nodes=10_000)))
        feats = [n for n in g["nodes"] if n["type"] == "feature"]
        assert any(n["activation"] < 0 for n in feats) and all(np.sign(n["activation"]) == np.sign(n["pre"]) for n in feats)
        into = sum(e["weight"] for e in g["edges"] if e["target"].startswith("logit"))
        assert abs(into - g["stats"]["linear_value"]) < 1e-9
    assert both or not two


def test_trit_stand_in_is_sae_model():
    """The stand-in's codes are sae/model.py's (needs MLX: skipped without it)."""
    try:
        import mlx.core as mx
    except ImportError as e:                               # not installed, or no libmlx (Linux)
        pytest.skip(f"no MLX: {e}")
    from sae import model as SM
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 16))
    for kind in ("trit", "trit2"):
        cfg = SM.Config(d=16, m=48, k=5, kind=kind)
        p = SM.init_params(cfg, mean=x.mean(0), seed=2)
        p["b_enc"] = mx.array(rng.normal(0, 0.01, 48).astype(np.float32))
        tc = TritTC(np.array(p["W_dec"], np.float64), np.array(p["b_dec"], np.float64), 5,
                    np.array(p["b_enc"], np.float64), two=kind == "trit2")
        f = SM.forward(p, cfg, mx.array(x.astype(np.float32)))
        a = tc.encode(x)
        assert np.allclose(a, np.array(f["z"]) * np.array(f["s"]), atol=1e-4)
        assert np.allclose(tc.decode(a), np.array(f["x_hat"]), atol=1e-4)
