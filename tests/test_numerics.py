"""The inspector's integer-numerics diagnostics (chat/numerics.py, docs/chat.md Inspector): the instrumented forward
passes compute the references' logits bit for bit (the integer transformer, the integer hybrid), inflated weights and
gains clip where expected, the quantization error of an input already on the int8 grid is 0, and the endpoint
serves a trace's numerics."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_chat import post, tiny_tokenizer
from test_hybrid_decode import (  # noqa: F401 - the hybrid checkpoints (a fixture)
    PROMPT,
    ckpt,
)
from test_int_forward import random_float_model

from lens import inspector as I
from lens import numerics as N
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 2, 11, 4, 4, 19, 8]


def site(out, name, layer):
    return next(s for s in out["sites"] if s["name"] == name and s["layer"] == layer)


def int_model(seed=4, **inflate):
    m = R.quantize_model(random_float_model(seed, vocab=37))
    for k, f in inflate.items():
        m[k] = (np.asarray(m[k]) * f).astype(np.asarray(m[k]).dtype)
    return R.IntModel(m)


@pytest.mark.parametrize("seed", [1, 4])
def test_int_logits_exact(seed):
    M = int_model(seed)
    lg, P = N.forward_int(M, IDS)
    assert np.array_equal(lg, R.forward_seq(M, IDS))
    out = N._stats_json(P, IDS)
    # per layer: 17 sites (gains of 4 norms, 7 linears, 2 ropes, attention, silu*up, 2 residuals) + embed, gain, logits
    assert len(out["sites"]) == 17 * M.n_layers + 3 and len(out["quant"]) == 4 * M.n_layers + 1
    assert all(len(s["clipped"]) == len(s["headroom_bits"]) == len(IDS) for s in out["sites"])
    assert out["summary"]["total_clipped"] == 0 and out["summary"]["worst_headroom_bits"] > 0
    assert all(0 < e < 0.05 for q in out["quant"] for e in q["rel_err"]) and out["kv"] is None
    assert [s["layer"] for s in out["softmax"]] == list(range(M.n_layers))


def test_int_inflated_clips_where_expected():
    """q's scale x 20 saturates q (int16) and its RoPE, not k; the attention scores grow so large that Q15
    probabilities underflow to 0. The instrumented forward still equals the reference (clipping included)."""
    base = N._stats_json(N.forward_int(int_model(), IDS)[1], IDS)
    M = int_model(**{"layers.0.q.scale": 20})
    lg, P = N.forward_int(M, IDS)
    assert np.array_equal(lg, R.forward_seq(M, IDS))
    out = N._stats_json(P, IDS)
    q, k = site(out, "q", 0), site(out, "k", 0)
    assert sum(q["clipped"]) > 0 and min(q["headroom_bits"]) < 0 and sum(k["clipped"]) == 0
    assert sum(site(out, "q.rope", 0)["clipped"]) > 0 and sum(site(out, "q", 1)["clipped"]) == 0
    s = out["summary"]
    assert s["total_clipped"] == sum(c["clipped"] for c in s["clipped_sites"]) > 0
    assert {"name": "q", "layer": 0} in [{k: c[k] for k in ("name", "layer")} for c in s["clipped_sites"]]
    assert s["worst_headroom_bits"] < 0
    assert sum(out["softmax"][0]["zero"]) > sum(base["softmax"][0]["zero"])
    # the residual: an embedding scale x 2^16 saturates the embedding (int32) at that token's positions only
    M = int_model(**{"embed.scale": np.where(np.arange(37) == 7, 1 << 16, 1)})
    lg, P = N.forward_int(M, IDS)
    assert np.array_equal(lg, R.forward_seq(M, IDS))
    e = site(N._stats_json(P, IDS), "embed", None)
    assert [c > 0 for c in e["clipped"]] == [t == 7 for t in IDS]


def test_quant_error_on_the_grid():
    """inorm's int8 quantization of a vector already on the int8 grid loses nothing; off the grid it does; the crest
    factor of a one-hot vector is sqrt(n)."""
    rng = np.random.default_rng(0)
    n = 64
    k = rng.integers(-127, 128, (3, n))
    k[:, 0] = 127
    x = k * 512                                                  # Q16, on the grid of max / 127
    g = np.full(n, 1 << 16)                                      # gains 1.0: v = x
    P = N.Probe(3)
    P.q(x, R.inorm(x, g)[0], 127, "grid", 0)
    xo = x + rng.integers(-200, 200, x.shape)
    P.q(xo, R.inorm(xo, g)[0], 127, "off", 0)
    hot = np.zeros((3, n), np.int64)
    hot[:, 5] = 1 << 16
    P.q(hot, IH.quant(hot)[0], 127, "hot", 0)
    grid, off, h = P.quant
    assert grid["rel_err"] == [0, 0, 0] and grid["zero_frac"] == [0, 0, 0]
    assert all(e > 0 for e in off["rel_err"])
    assert h["rel_err"] == [0, 0, 0] and np.allclose(h["crest"], np.sqrt(n), atol=1e-4)


def test_hybrid_logits_exact_and_kv(ckpt):  # noqa: F811
    b = HybridRefBackend(ckpt)
    lg, P = N.forward_hybrid(b.cfg, b.par, PROMPT)
    dec = HD.Decoder(b.cfg, b.par)
    assert np.array_equal(lg, np.stack([dec.step([t])[0] for t in PROMPT]))
    out = N.numerics(b, PROMPT)
    assert out["kind"] == "hybrid" and out["summary"]["total_clipped"] == 0
    names = {(q["name"], q["layer"]) for q in out["quant"]}
    assert {("codes.x", 0), ("codes.y", 1), ("attn.quant", 0), ("gf", None)} <= names
    assert all(q["levels"] == b.cfg.CQ for q in out["quant"] if q["kind"] == "codes")
    kv = out["kv"]
    L = b.cfg.KVQ
    assert kv["kind"] == ("ternary" if L == 1 else "levels") and len(kv["layers"]) == b.cfg.NL
    for Ly in kv["layers"]:
        for z in ("k", "v"):
            d = Ly[z]
            assert len(d["hist"]) == 2 * L + 1 and sum(d["hist"]) == len(PROMPT) * b.cfg.D
            assert np.array(d["scale"]).shape == (len(PROMPT), b.cfg.H)
            assert all(0 < e < 1 for e in d["rel_err"]) and all(0 <= f < 1 for f in d["zero_frac"])
    # the gains x 1024: q, k, v (and their RoPE) saturate at QKV_MAX; the logits stay the trace's
    par = dict(b.par)
    par["0.ga"] = par["0.ga"] * 1024
    lg, P = N.forward_hybrid(b.cfg, par, PROMPT)
    assert np.array_equal(lg, np.rint(I.trace_hybrid(b.cfg, par, PROMPT).logits * 65536).astype(np.int64))
    out = N._stats_json(P, PROMPT)
    for n in ("q", "k", "v", "q.rope"):
        s = site(out, n, 0)
        assert sum(s["clipped"]) > 0 and s["limit_bits"] == 20
    assert sum(site(out, "xy", 0)["clipped"]) == 0 and site(out, "xy", 0)["limit_bits"] == 24


def test_endpoint(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        s = json.loads(post(base + "/api/inspect", {"text": "the cat sat in the sun"}))
        n = json.loads(urllib.request.urlopen(f"{base}/api/inspect/numerics?trace={s['trace']}").read())
        assert n["T"] == len(s["tokens"]) and n["kind"] == "int" and n["kv"] is None
        assert {"total_clipped", "worst_headroom_bits", "worst_quant_site"} <= set(n["summary"])
        assert n == N.numerics(chat.backend, s["tokens"])
        assert chat.trace(s["trace"]).numerics is not None                      # cached on the trace
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"{base}/api/inspect/numerics?trace=nope")
        assert e.value.code == 400
    finally:
        httpd.shutdown()
