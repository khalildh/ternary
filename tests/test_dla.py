"""Direct logit attribution in the chat inspector (chat/dla.py, docs/chat.md Inspector): the parts add up to the
linearized logit, the linearization's error stays within its proven bound (the final int8 quantization), the heads
add up to their layer's attention, for the integer transformer and the integer hybrid; the HTTP endpoint serves it.

Tolerances: the parts are the trace's exact residual differences, so they sum to the total up to float64 rounding
(1e-9). The error actual - total comes from the head's int8 quantization of the normed state: each int8 entry is at
most half a step (plus the gain product's rounding) from its linear value, so |error| <= `bound` = that half step
times sum |E_target| times the unit, plus the head's own roundings: 2-10% of the logits' spread at these
sizes; the error measured is about a tenth of that. A layer's heads differ from its attention part only by o_proj's
output rounding: half a Q16 step per entry, read through the frozen norm."""

import json
import threading
import urllib.request

import numpy as np
import pytest

from lens import dla as DLA
from lens import inspector as I
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R
from tern import intref_hybrid as IH

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 2]


def check(b, tr, pos, target=None):
    d = DLA.dla(b, tr, pos, target)
    main = [p for p in d["parts"] if p["kind"] != "head"]
    assert [p["kind"] for p in main] == ["embed"] + ["attn", "ffn"] * tr.n_layers
    assert abs(sum(p["value"] for p in main) - d["total"]) < 1e-9
    assert abs(sum(p["diff"] for p in main) - d["diff"]["total"]) < 1e-9
    assert d["actual"] == pytest.approx(float(tr.logits[pos, d["target"]["id"]]))
    assert abs(d["error"]) <= d["bound"], d
    spread = float(tr.logits[pos].std())
    assert d["bound"] < 0.15 * spread and abs(d["error"]) < 0.05 * spread
    assert abs(d["diff"]["error"]) < 0.1 * spread
    # heads: o_proj's output rounding, at most half a Q16 step per entry through the frozen norm
    _, (E8, es, g) = DLA.components(b, tr, pos)
    w = np.abs(np.asarray(E8[d["target"]["id"]], np.float64) * es[d["target"]["id"]] / 2.0 ** 32 *
               np.asarray(g, np.float64) * d["norm_scale"] / 65536.0).sum()
    heads = [p for p in d["parts"] if p["kind"] == "head"]
    assert len(heads) == tr.n_layers * tr.attn[0].shape[0]
    for p in main:
        if p["kind"] == "attn":
            hs = sum(h["value"] for h in heads if h["layer"] == p["layer"])
            assert abs(p["value"] - hs - p["heads_error"]) < 1e-9
            assert abs(p["heads_error"]) <= w * 2.0 ** -17 + 1e-9
    return d


def test_dla_int(tmp_path):
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(4, vocab=37)))
    b = RefBackend(tmp_path / "m.npz")
    tr = I.trace(b, IDS)
    for t in range(len(IDS)):
        d = check(b, tr, t)
        assert d["target"]["id"] == int(np.argmax(tr.logits[t])) and d["target"]["rank"] == 0
        assert d["next"] == (None if t == len(IDS) - 1 else {**d["next"], "id": IDS[t + 1]})
    check(b, tr, 4, target=IDS[5])
    # the heads' vectors are o_proj's accumulator split by column block: their sum is the attention's update up to
    # its rounding (half a Q16 step per entry)
    parts, _ = DLA.components(b, tr, 6)
    for l in range(tr.n_layers):
        hv = sum(v for _, L, k, _, v in parts if k == "head" and L == l)
        assert np.abs(hv - (tr.mid[l][6] - tr.x[l][6])).max() <= 2.0 ** -17 + 1e-12
    with pytest.raises(IndexError):
        DLA.dla(b, tr, len(IDS))
    with pytest.raises(ValueError):
        DLA.dla(b, tr, 0, target=37)


def hybrid_ckpt(path, kvq=1, V=70, cq=127):
    """A random hybrid checkpoint as tests/test_hybrid_decode.py builds it."""
    cfgv = [V, 32, 2, 2, 6, kvq, 1, 16] + ([cq] if cq != 127 else [])
    _, D, NL, _, F = cfgv[:5]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(path / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = path / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.mark.parametrize("kvq,V,cq", [(1, 70, 127), (4, 300, 45)])
def test_dla_hybrid(tmp_path, kvq, V, cq):
    b = HybridRefBackend(hybrid_ckpt(tmp_path, kvq, V, cq))
    ids = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]
    tr = I.trace(b, ids)
    for t in (0, 4, len(ids) - 1):
        check(b, tr, t)
    check(b, tr, 3, target=ids[4])
    parts, _ = DLA.components(b, tr, 7)
    for l in range(tr.n_layers):
        hv = sum(v for _, L, k, _, v in parts if k == "head" and L == l)
        assert np.abs(hv - (tr.mid[l][7] - tr.x[l][7])).max() <= 2.0 ** -17 + 1e-12


def test_server_dla(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    httpd = serve(Chat(RefBackend(tmp_path / "m.npz"), tok), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda path: json.loads(urllib.request.urlopen(base + path).read())          # noqa: E731
    try:
        s = json.loads(post(base + "/api/inspect", {"text": "the cat liked to play"}))
        T = len(s["tokens"])
        d = get(f"/api/inspect/dla?trace={s['trace']}&pos=2")
        assert d["pos"] == 2 and d["next"]["id"] == s["tokens"][3]
        assert d["target"]["id"] == s["positions"][2]["top"][0][0]
        assert d["target"]["piece"] == s["pieces"][str(d["target"]["id"])]
        assert len(d["parts"]) == 1 + 2 * (2 + s["heads"]) and abs(d["error"]) <= d["bound"]
        d2 = get(f"/api/inspect/dla?trace={s['trace']}&pos=2&target={s['tokens'][3]}")
        assert d2["target"]["id"] == s["tokens"][3] and d2["target"]["logit"] == d["next"]["logit"]
        assert get(f"/api/inspect/dla?trace={s['trace']}&pos={T - 1}")["next"] is None
        for bad in ("/api/inspect/dla?trace=nope&pos=0", f"/api/inspect/dla?trace={s['trace']}&pos={T}",
                    f"/api/inspect/dla?trace={s['trace']}&pos=0&target={tok.vocab + 99}",
                    f"/api/inspect/dla?trace={s['trace']}&pos=x"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 400
    finally:
        httpd.shutdown()
