"""Causal interventions (chat/patching.py, docs/chat.md Inspector): the hookable forward with no edits is the integer
reference bit for bit (the integer transformer and the integer hybrid, one row or a batch, started mid-way from a
recorded residual); patching identities (everything clean = clean, the last residual at the last position = the clean
prediction); ablating nothing is the identity; the endpoints."""

import json
import threading
import urllib.error

import numpy as np
import pytest

from chat import patching as P
from chat.engine import HybridRefBackend, RefBackend
from ternary.tokens import BOS
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_hybrid_decode import ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model
from tern import intref as R
from tern import intref_hybrid_decode as HD

CLEAN = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4]
CORRUPT = [0, 5, 9, 3, 7, 2, 1, 30, 18, 4]


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("pm") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


def want_logits(b, ids):
    if isinstance(b, RefBackend):
        return R.forward_seq(b.M, ids)
    return HD.train_logits(b.cfg, b.par, ids)


def test_no_hook_is_the_reference_int(int_backend):
    check_no_hook_is_the_reference(int_backend)


def test_no_hook_is_the_reference_hybrid(ckpt):  # noqa: F811
    check_no_hook_is_the_reference(HybridRefBackend(ckpt))


def check_no_hook_is_the_reference(b):
    ref = P.reference(b)
    rows = [CLEAN, CORRUPT, CLEAN[::-1]]
    want = [want_logits(b, r) for r in rows]
    lg, rec = ref.forward(np.array(rows), record=True)
    for k in range(3):
        assert np.array_equal(lg[k], want[k])
    assert set(rec) == {"embed"} | {f"{l}.{s}" for l in range(ref.n_layers) for s in ("heads", "attn", "mid", "ffn",
                                                                                         "resid")}
    # the sites add up: mid = resid_in + attn, resid = mid + ffn (no saturation in a small model)
    for l in range(ref.n_layers):
        x = rec["embed"] if l == 0 else rec[f"{l - 1}.resid"]
        assert np.array_equal(rec[f"{l}.mid"], x + rec[f"{l}.attn"])
        assert np.array_equal(rec[f"{l}.resid"], rec[f"{l}.mid"] + rec[f"{l}.ffn"])
    # starting at a layer from the recorded residual entering it; only some positions' logits
    for l in range(1, ref.n_layers):
        part, _ = ref.forward(np.array(rows), start=l, x0=rec[f"{l - 1}.resid"], want=[2, len(CLEAN) - 1])
        assert np.array_equal(part, lg[:, [2, len(CLEAN) - 1]])


def test_patching_identities_int(int_backend):
    check_patching_identities(int_backend)


def test_patching_identities_hybrid(ckpt):  # noqa: F811
    check_patching_identities(HybridRefBackend(ckpt))


def check_patching_identities(b):
    ref = P.reference(b)
    T, NL = len(CLEAN), ref.n_layers
    lc, rc = P.run(ref, CLEAN, record=True)
    lx, _ = P.run(ref, CORRUPT)
    assert not np.array_equal(lc, lx)
    every = lambda key: {key: [(0, np.arange(T), slice(None), rc[key])]}             # noqa: E731
    # everything patched (the embedding, or a whole residual) -> the clean run from there on
    assert np.array_equal(P.run(ref, CORRUPT, every("embed"))[0], lc)
    for l in range(NL):
        assert np.array_equal(P.run(ref, CORRUPT, every(f"{l}.resid"))[0], lc)
        assert np.array_equal(P.run(ref, CORRUPT, every(f"{l}.mid"))[0], lc)
    # the last residual at the last position -> the clean prediction there, the rest unchanged
    key = f"{NL - 1}.resid"
    lg, _ = P.run(ref, CORRUPT, {key: [(0, np.array([T - 1]), slice(None), rc[key][T - 1:])]})
    assert np.array_equal(lg[-1], lc[-1]) and np.array_equal(lg[:-1], lx[:-1])
    # all heads zero = the attention block zero (the int8 quantization of a zero vector is zero)
    zero = lambda key: {key: [(0, np.arange(T), slice(None), np.zeros((T, ref.dim), np.int64))]}  # noqa: E731
    assert np.array_equal(P.run(ref, CLEAN, zero("0.heads"))[0], P.run(ref, CLEAN, zero("0.attn"))[0])

    s = P.patch_sweep(b, CLEAN, CORRUPT)
    m = s["maps"]
    assert s["answer"] == int(np.argmax(lc[-1])) and s["answer"] != s["wrong"] and not s["degenerate"]
    assert len(m["resid"]["data"]) == NL + 1 and all(len(r) == T for r in m["resid"]["data"])
    assert m["resid"]["data"][-1] == [0.0] * (T - 1) + [1.0]             # the head reads one position
    assert all(len(r) == T for k in ("attn", "ffn") for r in m[k]["data"]) and len(m["attn"]["data"]) == NL
    assert np.array(m["head"]["data"]).shape == (NL, ref.n_heads)
    for row in m["resid"]["data"][:-1]:                                     # where the tokens agree, nothing moves
        assert row[0] == 0.0 and row[1] == 0.0
    # one entry of each map against a plain forward with that one edit
    def metric(edits):
        lg, _ = P.run(ref, CORRUPT, edits)
        ld = lambda z: (z[s["answer"]] - z[s["wrong"]]) / 65536                 # noqa: E731
        return round(float((ld(lg[-1]) - s["corrupt_ld"]) / (s["clean_ld"] - s["corrupt_ld"])), 5)
    t, l = 5, NL - 2
    one = lambda key: {key: [(0, np.array([t]), slice(None), rc[key][t:t + 1])]}   # noqa: E731
    assert m["resid"]["data"][l + 1][t] == metric(one(f"{l}.resid"))
    assert m["attn"]["data"][l][t] == metric(one(f"{l}.attn"))
    assert m["ffn"]["data"][l][t] == metric(one(f"{l}.ffn"))
    hd = ref.head_dim
    assert m["head"]["data"][l][1] == metric({f"{l}.heads": [(0, np.arange(T), slice(hd, 2 * hd),
                                                               rc[f"{l}.heads"][:, hd:2 * hd])]})
    # clean into clean: nothing to restore
    assert P.patch_sweep(b, CLEAN, CLEAN, kinds=("ffn",))["degenerate"]
    with pytest.raises(ValueError, match="same number"):
        P.patch_sweep(b, CLEAN, CORRUPT[:-1])


def test_ablate_and_patchscope_int(int_backend):
    check_ablate_and_patchscope(int_backend)


def test_ablate_and_patchscope_hybrid(ckpt):  # noqa: F811
    check_ablate_and_patchscope(HybridRefBackend(ckpt))


def check_ablate_and_patchscope(b):
    ref = P.reference(b)
    base = want_logits(b, CLEAN)
    none = P.ablate(b, CLEAN, "1.ffn", positions=[])
    assert not none["changed"] and none["delta_logp"] == 0 and none["new"] == none["base"]
    assert none["target"] == int(np.argmax(base[-1])) and none["positions"] == []
    a = P.ablate(b, CLEAN, f"{ref.n_layers - 1}.ffn", positions=[4], pos=4)
    assert a["changed"] and a["target"] == CLEAN[5] and a["kl"] >= 0
    assert all(d == 0 for i, d in enumerate(a["next_delta"][:-1]) if i != 4)  # the last layer: position 4 alone
    h = P.ablate(b, CLEAN, "0.head.1", mode="mean")
    assert h["site"] == "0.head.1" and h["positions"] == "all" and h["changed"]
    attn = P.ablate(b, CLEAN, {"block": "attn", "layer": 0})
    heads = [P.ablate(b, CLEAN, f"0.head.{k}") for k in range(ref.n_heads)]
    assert attn["site"] == "0.attn" and all(x["base"] == attn["base"] for x in heads)
    # the mean of a constant site is that constant
    assert np.array_equal(P.round_mean(np.full((5, 3), -7), 0), [-7] * 3)
    assert list(P.round_mean(np.array([[1], [2]]), 0)) == [2] and list(P.round_mean(np.array([[-1], [-2]]), 0)) == [-1]
    for bad in ("x.attn", "9.attn", "0.head.99", "0.foo"):
        with pytest.raises(ValueError):
            P.ablate(b, CLEAN, bad)
    # Patchscopes: writing the target's own residual into itself changes nothing
    tgt = [0, 3, 3, 9, 3, 3, 9, 3]
    same = P.patchscope(b, tgt, 1, 3, tgt, 3, n=4)
    assert same["tokens"] == same["plain"] and len(same["tokens"]) == 4
    sc = P.patchscope(b, CLEAN, 0, -1, tgt, 6, target_layer=1, n=3)
    assert sc["pos"] == len(CLEAN) - 1 and sc["target_layer"] == 1 and len(sc["tokens"]) == 3
    emb = P.patchscope(b, CLEAN, -1, 2, tgt, 6, n=2)
    assert emb["layer"] == -1 and len(emb["plain"]) == 2


def test_server_patch(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        a = json.loads(post(base + "/api/patch/ablate", {"text": "the cat liked to play", "site": "1.head.0",
                                                          "pos": 2, "mode": "mean"}))
        assert a["tokens"] == [BOS] + tok.encode("the cat liked to play") and a["pos"] == 2
        assert str(a["target"]) in a["pieces"] and len(a["new"]["top"]) == 5
        s = json.loads(post(base + "/api/patch/sweep", {"clean": "the cat liked the sun", "corrupt": "the cat liked to sun",
                                                         "answer": None, "kinds": ["resid", "head"]}))
        assert set(s["maps"]) == {"resid", "head"} and s["forwards"] > 2
        assert str(s["answer"]) in s["pieces"]
        ans = tok.encode(" sun")
        s2 = json.loads(post(base + "/api/patch/sweep", {"clean": [BOS, 5, 6, 7], "corrupt": [BOS, 5, 9, 7],
                                                          "answer": " sun" if len(ans) == 1 else f"#{ans[0]}",
                                                          "wrong": "#3", "kinds": ["ffn"]}))
        assert s2["answer"] == ans[0] and s2["wrong"] == 3
        sc = json.loads(post(base + "/api/patch/scope", {"src": "the cat liked to play", "layer": 1, "pos": 2,
                                                          "target": "cat -> cat; sun -> sun; {x} ->", "n": 3}))
        assert len(sc["tokens"]) == 3 and isinstance(sc["text"], str) and sc["target"][0] == BOS
        assert sc["target"][sc["target_pos"]] == tok.encode(" x")[-1]
        for path, body, msg in [("/api/patch/sweep", {"clean": "the cat", "corrupt": "the cat liked"}, "same number"),
                                ("/api/patch/ablate", {"text": "the cat", "site": "7.attn"}, "layer 7"),
                                ("/api/patch/scope", {"src": "the cat", "target": "no placeholder"}, "{x}"),
                                ("/api/patch/sweep", {"clean": "the cat", "corrupt": "the sun", "answer": "the cat"},
                                 "one token")]:
            with pytest.raises(urllib.error.HTTPError) as e:
                post(base + path, body)
            assert e.value.code == 400 and msg in json.loads(e.value.read())["error"]
    finally:
        httpd.shutdown()
