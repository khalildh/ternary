"""Sparse dictionaries of the integer models' activations (chat/dictionaries.py, docs/dictionaries.md): splicing the
identity reproduces the clean logits exactly (the integer transformer and the integer hybrid), TopK training explains
most of the variance, encode keeps k latents, files round-trip, dashboards and the CLI."""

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


@pytest.mark.parametrize("which", ["int", "hybrid"])
def test_identity_splice_is_clean(which, int_model, hybrid_ckpt):
    b = RefBackend(int_model) if which == "int" else HybridRefBackend(hybrid_ckpt)
    tr = SD.trace(b, IDS)
    for site in SD.all_sites(SD.n_layers(b)):
        got = SD.spliced_logits(b, IDS, site, lambda a: a) if site.startswith("resid") else \
            SD.spliced_logits(b, IDS, site, lambda inp, out: out, with_target=True)
        assert np.array_equal(got, tr.logits), site
    # an intervention changes the logits
    zero = SD.spliced_logits(b, IDS, "ffn.0", lambda inp: np.zeros_like(inp))
    assert not np.array_equal(zero, tr.logits)
    U = SD.unembed(b)
    assert U.shape == (b.info["vocab"], b.info["dim"])
    assert np.allclose(SD.trace(b, [3]).x[0][0], U[3], atol=2e-5)      # the embedding in real units


def test_train_encode_save_find(int_model, tmp_path):
    b = RefBackend(int_model)
    data = SD.collect(b, windows(12, 24, 37), ["resid.1", "ffn.0"])
    X, Y = data["resid.1"]
    assert X.shape == (12 * 24, 64) and np.array_equal(X, Y)
    d = SD.train(X, Y, "sae", F=128, k=8, steps=300, lr=3e-3, batch=128, seed=0, site="resid.1")
    assert SD.fvu(d, X, Y) < 0.3
    acts = d.encode(X)
    assert np.all((acts > 0).sum(1) == 8) and np.all(acts >= 0)
    assert np.allclose(np.linalg.norm(d.W_dec, axis=1), 1, atol=1e-4)
    d2 = SD.train(X, Y, "sae", F=128, k=8, steps=300, lr=3e-3, batch=128, seed=0, site="resid.1")
    assert np.array_equal(d.W_enc, d2.W_enc) and np.array_equal(d.W_dec, d2.W_dec)       # deterministic per seed
    Xt, Yt = data["ffn.0"]
    t = SD.train(Xt, Yt, "transcoder", F=128, k=8, steps=300, lr=3e-3, batch=128, site="ffn.0")
    assert t.kind == "transcoder" and SD.fvu(t, Xt, Yt) < 0.5
    assert np.allclose(t.pre_bias, Xt.mean(0), atol=1e-4)
    # save / load / find
    assert SD.find(int_model) == {}
    d.meta = {"tokens_trained": 1, "metrics": {}}
    p = d.save(SD.dict_dir(int_model) / "resid.1.npz")
    t.save(SD.dict_dir(int_model) / "ffn.0.npz")
    assert SD.find(int_model) == {"ffn.0": SD.dict_dir(int_model) / "ffn.0.npz", "resid.1": p}
    e = SD.Dictionary.load(p)
    assert (e.site, e.kind, e.layer, e.k, e.F, e.d_in, e.d_out) == ("resid.1", "sae", 1, 8, 128, 64, 64)
    assert np.array_equal(e.encode(X), acts) and e.meta["F"] == 128 and e.meta["tokens_trained"] == 1
    m = SD.evaluate(b, d, windows(2, 24, 37, seed=1))
    assert set(m) >= {"fvu", "l0", "dead_frac", "delta_nll"} and m["l0"] == 8 and np.isfinite(m["delta_nll"])
    feats = SD.dashboards(b, d, windows(3, 24, 37, seed=2))
    assert len(feats) == d.F and feats is d.meta["features"]
    f = max(feats, key=lambda f: f["density"])
    assert len(f["top_logits"]) == len(f["bottom_logits"]) == 10 and f["top_logits"][0][1] >= f["bottom_logits"][0][1]
    assert 1 <= len(f["examples"]) <= 8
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


def test_hybrid_transcoder(hybrid_ckpt):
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


def test_cli(int_model, tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    model = tmp_path / "m" / "model.npz"
    model.parent.mkdir()
    np.savez(model, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    text = tmp_path / "t.txt"
    text.write_text("Once upon a time there was a little cat. The cat liked to play in the sun. " * 12)
    SD.main(["train", "--model", str(model), "--tokenizer", str(tmp_path / "tok.json"), "--text", str(text),
             "--sites", "resid.0,ffn.1", "--width", "64", "--k", "4", "--windows", "8", "--len", "32",
             "--steps", "60", "--batch", "64"])
    found = SD.find(model)
    assert set(found) == {"resid.0", "ffn.1"}
    for site, kind in (("resid.0", "sae"), ("ffn.1", "transcoder")):
        j = json.loads(found[site].with_suffix(".json").read_text())
        assert (j["site"], j["kind"], j["layer"], j["F"], j["k"], j["d_in"]) == (site, kind, int(site[-1]), 64, 4, 64)
        assert set(j["metrics"]) == {"fvu", "l0", "dead_frac", "delta_nll"} and j["tokens_trained"] == 60 * 64
        assert len(j["features"]) == 64 and SD.Dictionary.load(found[site]).kind == kind
