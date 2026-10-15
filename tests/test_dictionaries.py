"""Sparse dictionaries of the integer models' activations (chat/dictionaries.py, docs/dictionaries.md), the chat
harness's adapter over sae/: splicing the identity reproduces the clean logits exactly (the integer transformer and
the integer hybrid, every site), files are sae/model.py's format (sae.model.load reads them; sae/train.py outputs
load here), every sae/ code (topk, trit, trit2, binary; BatchTopK, gain, pre_norm, one-sided, learned scale) encodes
and decodes (with MLX: exactly sae.model's forward), the numpy trainer explains most of the variance, find(),
dashboards (both polarities of a ternary code) and the CLI (train; add an sae/ file)."""

import json

import numpy as np
import pytest
from test_chat import tiny_tokenizer
from test_int_forward import random_float_model

from chat import dictionaries as SD
from chat.engine import HybridRefBackend, RefBackend
from tern import intref as R
from tern import intref_hybrid as IH

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4, 4, 20, 33, 2, 8, 17]
needs_mlx = pytest.mark.skipif(not SD.mlx_available(), reason="sae/model.py needs MLX")


@pytest.fixture(scope="module")
def int_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("int") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37)))
    return path


@pytest.fixture(scope="module")
def hybrid_ckpt(tmp_path_factory):
    """A hybrid checkpoint as tests/test_hybrid_decode.py builds it (V 70, D 32, 2 layers, 2 heads, F 6, ternary K/V)."""
    run = tmp_path_factory.mktemp("hyb")
    cfgv = [70, 32, 2, 2, 6, 1, 1, 16]
    V, D, NL, _, F = cfgv[:5]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


def windows(n, T, V, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, V, T).tolist() for _ in range(n)]


def sae_file(path, d, m, k, kind="trit", seed=0, norm=0.5, layer=1, site="resid", **opt):
    """An SAE as sae.model.save writes it (random parameters in sae/'s normalized units; the options' buffers)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(m, d)).astype(np.float32)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    p = {"W_dec": W, "W_enc": (W.T * rng.uniform(0.5, 2, m)).astype(np.float32),
         "b_enc": rng.normal(0, 0.1, m).astype(np.float32), "b_dec": rng.normal(0, 0.3, d).astype(np.float32)}
    cfg = {"d": d, "m": m, "k": k, "kind": kind, "scale": opt.get("scale", "ls"), "k_aux": d // 2,
           "aux_coef": 1 / 32, "norm": norm, "select": opt.get("select", "token"), "gain": bool(opt.get("gain")),
           "pre_norm": bool(opt.get("pre_norm")), "matryoshka": []}
    if cfg["scale"] == "learned":
        p["w_s"], p["b_s"] = rng.normal(0, 0.1, d).astype(np.float32), np.array([0.5], np.float32)
    if opt.get("gain"):
        p["log_g"] = rng.normal(0, 0.02, m).astype(np.float32)
    if opt.get("pre_norm"):
        p["rms"] = rng.uniform(0.5, 2, m).astype(np.float32)
    if opt.get("select") == "batch":
        p["theta"] = np.array(0.8, np.float32)
    if opt.get("one_sided"):
        p["one_sided"] = (rng.random(m) < 0.3).astype(np.float32)
    extra = dict(acts="runs/acts/x", layer=layer, site=site, steps=10)
    np.savez(path, **p, config=np.frombuffer(json.dumps(dict(cfg, **extra)).encode(), dtype=np.uint8))
    return path


@pytest.mark.parametrize("which", ["int", "hybrid"])
def test_identity_splice_is_clean(which, int_model, hybrid_ckpt):
    b = RefBackend(int_model) if which == "int" else HybridRefBackend(hybrid_ckpt)
    tr = SD.trace(b, IDS)
    for site in SD.all_sites(SD.n_layers(b)) + ["mid.0", "mid.1"]:
        got = SD.spliced_logits(b, IDS, site, lambda inp, out: out, with_target=True) if site.startswith("ffn") \
            else SD.spliced_logits(b, IDS, site, lambda a: a)
        assert np.array_equal(got, tr.logits), site
    # an intervention changes the logits
    zero = SD.spliced_logits(b, IDS, "ffn.0", lambda inp: np.zeros_like(inp))
    assert not np.array_equal(zero, tr.logits)
    assert not np.array_equal(SD.spliced_logits(b, IDS, "mid.1", lambda a: a * 0.5), tr.logits)
    U = SD.unembed(b)
    assert U.shape == (b.info["vocab"], b.info["dim"])
    assert np.allclose(SD.trace(b, [3]).x[0][0], U[3], atol=2e-5)      # the embedding in real units


VARIANTS = [dict(kind="topk"), dict(kind="topk", select="batch"), dict(kind="trit"),
            dict(kind="trit", gain=True, pre_norm=True, one_sided=True), dict(kind="trit", scale="learned"),
            dict(kind="trit2"), dict(kind="binary", gain=True), dict(kind="trit", select="batch")]


@pytest.mark.parametrize("v", VARIANTS, ids=lambda v: "-".join(f"{k}={x}" for k, x in v.items()))
def test_sae_formats(v, tmp_path):
    """Every sae/ kind in sae/'s file format: real-unit acts whose linear decode is the reconstruction, exactly k
    nonzeros (token select), the codes' levels; the contract's folded W_enc / b_enc / pre_bias give the pre-activation."""
    d_, m, k = 16, 48, 5
    path = sae_file(tmp_path / "x.npz", d_, m, k, **v)
    d = SD.Dictionary.load(path)
    assert (d.site, d.kind, d.code, d.layer, d.F, d.d_in, d.d_out, d.k) == ("resid.1", "sae", v["kind"], 1, m, 16, 16, k)
    x = np.random.default_rng(1).normal(0, 2, (40, d_)).astype(np.float32)
    acts, z = d.encode(x), d.levels(x)
    assert np.allclose(d.decode(acts), d(x), atol=1e-5)
    assert np.allclose(np.linalg.norm(d.W_dec, axis=1), 1, atol=1e-5)
    a2, g = d.gate(x)                                   # acts = gate * pre: no offset outside the folded encoder
    assert np.array_equal(a2, acts) and np.allclose(g * d.pre(x), acts, rtol=1e-4, atol=1e-5)
    nz =(acts != 0).sum(1)
    if v.get("select") != "batch":
        assert np.all((z != 0).sum(1) <= k) and (v["kind"] == "topk" or np.all((z != 0).sum(1) == k))
    assert np.array_equal(acts != 0, z != 0) or v["kind"] != "topk" and np.all(nz <= (z != 0).sum(1))
    lv = set(np.unique(z[z != 0]).tolist())
    want = {"trit": {-1.0, 1.0}, "trit2": {-2.0, -1.0, 1.0, 2.0}, "binary": {1.0}}.get(v["kind"])
    if want:
        assert lv <= want
    # the folded encoder: pre(x) = sae/'s pre-activation (after pre_norm) / norm
    P = d.p
    pre = ((x * 0.5 - P["b_dec"]) @ P["W_enc"] + P["b_enc"]) / ((P["rms"] + 1e-6) if "rms" in P else 1)
    assert np.allclose(d.pre(x), pre / 0.5, rtol=1e-4, atol=1e-4)
    if v["kind"] == "topk" and v.get("select") != "batch":
        assert np.allclose(acts, SD.topk_relu(d.pre(x), k), atol=1e-5)
    # sae/'s meta, our save / load
    assert d.meta["config"]["kind"] == v["kind"] and d.meta["site"] == "resid.1"
    d.meta = {"metrics": {"fvu": 0.5}}
    q = d.save(tmp_path / "resid.1.npz")
    e = SD.Dictionary.load(q)
    assert e.code == v["kind"] and np.array_equal(e.encode(x), acts) and e.meta["metrics"]["fvu"] == 0.5
    assert SD.read_config(q)["kind"] == v["kind"] and SD.read_config(q)["site"] == "resid"
    if SD.mlx_available():
        _check_against_sae_model(q, x, acts, z)


def _check_against_sae_model(path, x, acts, z):
    """With MLX: sae.model.load reads the file and its forward gives the same codes and reconstruction."""
    from sae import model as SM
    p, cfg, _ = SM.load(path)
    d = SD.Dictionary.load(path)
    assert np.allclose(SM.reconstruct(p, cfg, x), d(x), atol=1e-4)
    import mlx.core as mx
    f = SM.forward(p, cfg, mx.array(x * cfg.norm))
    assert np.allclose(np.array(f["z"]), z, atol=1e-5)


@needs_mlx
def test_train_with_sae(int_model):
    """With MLX the SAEs train in sae/train.py (any code); the result is an sae/ model."""
    b = RefBackend(int_model)
    X, Y = SD.collect(b, windows(12, 24, 37), ["resid.1"])["resid.1"]
    for code in ("topk", "trit"):
        d = SD.train(X, Y, "sae", F=128, k=8, steps=200, batch=128, lr=3e-3, site="resid.1", code=code,
                     trainer="sae")
        assert d.code == code and d.cfg["trainer"] == "sae/train.py" and SD.fvu(d, X, Y) < 0.6


def test_numpy_train_encode_save_find(int_model, tmp_path):
    b = RefBackend(int_model)
    data = SD.collect(b, windows(12, 24, 37), ["resid.1", "ffn.0"])
    X, Y = data["resid.1"]
    assert X.shape == (12 * 24, 64) and np.array_equal(X, Y)
    kw = dict(F=128, k=8, steps=300, lr=3e-3, batch=128, seed=0, site="resid.1", trainer="numpy")
    d = SD.train(X, Y, "sae", **kw)
    assert SD.fvu(d, X, Y) < 0.3
    acts = d.encode(X)
    assert np.all((acts > 0).sum(1) == 8) and np.all(acts >= 0)
    assert np.allclose(np.linalg.norm(d.W_dec, axis=1), 1, atol=1e-4)
    assert np.allclose(d.pre_bias, d.b_dec) and d.cfg["kind"] == "topk"            # an sae/ topk SAE
    d2 = SD.train(X, Y, "sae", **kw)
    assert np.array_equal(d.W_enc, d2.W_enc) and np.array_equal(d.W_dec, d2.W_dec)       # deterministic per seed
    with pytest.raises(ValueError):
        SD.train(X, Y, "sae", **dict(kw, code="trit"))                              # trit needs sae/train.py
    Xt, Yt = data["ffn.0"]
    t = SD.train(Xt, Yt, "transcoder", **dict(kw, site="ffn.0"))
    assert t.kind == "transcoder" and SD.fvu(t, Xt, Yt) < 0.5
    assert np.allclose(t.pre_bias, Xt.mean(0), atol=1e-4)
    # save / load / find
    assert SD.find(int_model) == {}
    d.meta = {"tokens_trained": 1, "metrics": {}}
    p = d.save(SD.dict_dir(int_model) / "resid.1.npz")
    t.save(SD.dict_dir(int_model) / "ffn.0.npz")
    sae_file(SD.dict_dir(int_model) / "l1-mid-trit.npz", 64, 32, 4, layer=1, site="mid")   # named by its config
    sae_file(SD.dict_dir(int_model) / "l0-ffn_in.npz", 64, 32, 4, layer=0, site="ffn_in")   # not a site here
    assert SD.find(int_model) == {"ffn.0": SD.dict_dir(int_model) / "ffn.0.npz", "resid.1": p,
                                  "mid.1": SD.dict_dir(int_model) / "l1-mid-trit.npz"}
    e = SD.Dictionary.load(p)
    assert (e.site, e.kind, e.layer, e.k, e.F, e.d_in, e.d_out) == ("resid.1", "sae", 1, 8, 128, 64, 64)
    assert np.array_equal(e.encode(X), acts) and e.meta["F"] == 128 and e.meta["tokens_trained"] == 1
    tt = SD.Dictionary.load(SD.dict_dir(int_model) / "ffn.0.npz")
    assert tt.kind == "transcoder" and np.allclose(tt(Xt), t(Xt))
    m = SD.evaluate(b, d, windows(2, 24, 37, seed=1))
    assert set(m) >= {"fvu", "l0", "dead_frac", "delta_nll"} and m["l0"] == 8 and np.isfinite(m["delta_nll"])
    feats = SD.dashboards(b, d, windows(3, 24, 37, seed=2))
    assert len(feats) == d.F and feats is d.meta["features"]
    f = max(feats, key=lambda f: f["density"])
    assert len(f["top_logits"]) == len(f["bottom_logits"]) == 10 and f["top_logits"][0][1] >= f["bottom_logits"][0][1]
    assert 1 <= len(f["examples"]) <= 8 and f["top_tokens"][0][1] >= 1 and "neg_examples" not in f
    for ex in f["examples"]:
        assert len(ex["ids"]) == len(ex["acts"]) <= 24 and ex["acts"][ex["max_pos"]] > 0
    tops = [ex["acts"][ex["max_pos"]] for ex in f["examples"]]
    assert tops == sorted(tops, reverse=True) and abs(tops[0] - f["max_act"]) < 1e-4
    eff = d.W_dec.astype(np.float64) @ SD.unembed(b).T
    for f in feats[:5]:
        want = np.argsort(-eff[f["id"]], kind="stable")[:10]
        assert [t for t, _ in f["top_logits"]] == want.tolist()
        assert np.allclose([v for _, v in f["bottom_logits"]], np.sort(eff[f["id"]])[:10], atol=1e-4)
    assert abs(sum(f_["density"] for f_ in feats) - 8) < 1e-9          # k latents per token


def test_hybrid_transcoder_and_trit(hybrid_ckpt, tmp_path):
    b = HybridRefBackend(hybrid_ckpt)
    w = windows(6, 16, 70)
    X, Y = SD.collect(b, w, ["ffn.1"])["ffn.1"]
    t = SD.train(X, Y, "transcoder", F=64, k=8, steps=200, lr=3e-3, batch=64, site="ffn.1")
    m = SD.evaluate(b, t, w[:2])
    assert m["fvu"] < 1 and np.isfinite(m["delta_nll"])
    feats = SD.dashboards(b, t, w[:3])
    assert len(feats) == 64 and all(len(f["top_logits"]) == 10 for f in feats)
    t.meta["metrics"] = m
    t.save(SD.dict_dir(hybrid_ckpt) / "ffn.1.npz")
    assert SD.dict_dir(hybrid_ckpt) == hybrid_ckpt / "dictionaries" and list(SD.find(hybrid_ckpt)) == ["ffn.1"]
    # a ternary SAE: both polarities in the dashboards, spliced through the hybrid
    tri = SD.Dictionary.load(sae_file(tmp_path / "t.npz", 32, 40, 4, layer=0, norm=0.3))
    assert tri.signed and tri.site == "resid.0"
    m = SD.evaluate(b, tri, w[:2])
    assert m["l0"] == 4 and np.isfinite(m["delta_nll"])
    feats = SD.dashboards(b, tri, w)
    assert all("neg_examples" in f and 0 <= f["neg_density"] <= f["density"] for f in feats)
    f = max(feats, key=lambda f: f["neg_density"])
    assert f["neg_examples"] and all(ex["acts"][ex["max_pos"]] < 0 for ex in f["neg_examples"])


def test_cli(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    model = tmp_path / "m" / "model.npz"
    model.parent.mkdir()
    np.savez(model, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    text = tmp_path / "t.txt"
    text.write_text("Once upon a time there was a little cat. The cat liked to play in the sun. " * 12)
    src = ["--model", str(model), "--tokenizer", str(tmp_path / "tok.json"), "--text", str(text), "--windows", "8",
           "--len", "32"]
    SD.main(["train", *src, "--sites", "resid.0,ffn.1", "--width", "64", "--k", "4", "--steps", "60", "--batch", "64",
             "--trainer", "numpy"])
    # an sae/train.py output (a trit SAE of the residual after layer 1), added under its site
    s = sae_file(tmp_path / "l1-trit.npz", 64, 48, 4, layer=1)
    (tmp_path / "l1-trit.npz.metrics.json").write_text(json.dumps({"fvu": 0.2, "l0": 4, "dead": 0.1}))
    SD.main(["add", *src, "--sae", str(s)])
    found = SD.find(model)
    assert set(found) == {"resid.0", "ffn.1", "resid.1"} and found["resid.1"].resolve() == s.resolve()
    for site, kind, F in (("resid.0", "sae", 64), ("ffn.1", "transcoder", 64), ("resid.1", "sae", 48)):
        j = json.loads(found[site].with_suffix(".json").read_text())
        assert (j["site"], j["kind"], j["layer"], j["F"], j["d_in"]) == (site, kind, int(site[-1]), F, 64)
        assert set(j["metrics"]) == {"fvu", "l0", "dead_frac", "delta_nll"} and len(j["features"]) == F
        assert SD.Dictionary.load(found[site]).kind == kind
    j = json.loads(found["resid.1"].with_suffix(".json").read_text())
    assert j["code"] == "trit" and j["source"] == str(s) and "neg_examples" in j["features"][0]
    assert json.loads(found["resid.0"].with_suffix(".json").read_text())["tokens_trained"] == 60 * 64
