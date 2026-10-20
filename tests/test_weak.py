"""Weak-activation ablation (chat/weak.py): the hidden-unit hook leaves the reference bit for bit; p = 0 is the
identity; removing every activation at a layer is chat/patching.py's FFN ablation; the masks; the curves on a toy; the
flip list on a constructed near-tie; the endpoint."""

import json
import threading
import urllib.error

import numpy as np
import pytest

from lens import patching as P
from lens import weak as Wk
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_hybrid_decode import ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model
from tern import intref as R
from tern import intref_hybrid_decode as HD

CTX = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4, 9, 3]


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("wk") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


def backends(int_backend, ckpt):  # noqa: F811
    return [int_backend, HybridRefBackend(ckpt)]


def want(b, ids):
    return R.forward_seq(b.M, ids) if isinstance(b, RefBackend) else HD.train_logits(b.cfg, b.par, ids)


def test_hidden_hook_is_the_reference(int_backend, ckpt):  # noqa: F811
    for b in backends(int_backend, ckpt):
        ref = Wk.reference(b)
        lg, rec = ref.forward(np.array([CTX, CTX[::-1]]), record=True)
        assert np.array_equal(lg[0], want(b, CTX)) and np.array_equal(lg[1], want(b, CTX[::-1]))
        assert rec["0.hidden"].shape == (2, len(CTX), Wk.n_units(ref))
        # an identity hook, and stop: nothing changes
        lg2, _ = ref.forward(np.array([CTX]), hidden=lambda l, g, a: g)
        assert np.array_equal(lg2[0], lg[0])
        none, rec2 = ref.forward(np.array([CTX]), record={"1.hidden"}, stop=1)
        assert none is None and set(rec2) == {"1.hidden"} and np.array_equal(rec2["1.hidden"][0], rec["1.hidden"][0])
        if ref.kind == "int":
            assert np.array_equal(rec["0.act"], rec["0.hidden"])
        else:                                           # the codes' strengths: the sign of the code, |c| ordered
            a, c = rec["0.act"], rec["0.hidden"]
            assert np.all((np.sign(a) == np.sign(c)) | (a == 0)) and np.abs(a).max() <= 65536


def test_p0_identity_and_p100_is_the_ffn_ablation(int_backend, ckpt):  # noqa: F811
    for b in backends(int_backend, ckpt):
        ref = Wk.reference(b)
        base = want(b, CTX)
        for mode in Wk.MODES:
            _, lg = Wk._run(ref, [CTX], [("weak", 0.0), ("strong", 0.0)], mode, "all", keep=True)
            assert np.array_equal(lg[0][0], base) and np.array_equal(lg[0][1], base)
        for l in range(ref.n_layers):
            _, lg = Wk._run(ref, [CTX], [("weak", 100.0)], "layer", [l], keep=True)
            zero = {f"{l}.ffn": [(0, np.arange(len(CTX)), slice(None), np.zeros((len(CTX), ref.dim), np.int64))]}
            assert np.array_equal(lg[0][0], P.run(ref, CTX, zero)[0])
            assert not np.array_equal(lg[0][0], base)
        s = Wk.sweep(ref, [CTX], ps=[0, 100], layers=[0])
        assert s["weak"][0]["loss"] == s["base"]["loss"] and s["weak"][0]["kl"] == 0 and s["weak"][0]["zeroed"] == 0
        assert s["weak"][1]["zeroed"] == 1 and s["weak"][1]["mass"] == 1 and s["strong"][1]["mass"] == 1


def test_masks():
    a = np.array([[1, -8, 0], [4, 2, -3], [-6, 5, 7]])
    w = Wk.weak_mask(a, 50, "layer")                      # the 4 (of 9, rounded) weakest |a|: 0, 1, 2, -3
    assert w.sum() == 4 and set(np.abs(a[w]).tolist()) == {0, 1, 2, 3}
    assert not Wk.weak_mask(a, 0, "layer").any() and Wk.weak_mask(a, 100, "layer").all()
    u = Wk.weak_mask(a, 50, "unit")                       # per column: below half its max |a| (6, 8, 7)
    assert u.tolist() == [[True, False, True], [False, True, True], [False, False, False]]
    s = Wk.strong_mask(a, 14)                             # 8 + 7 = 15 is closer to 14 than 8
    assert s.sum() == 2 and set(np.abs(a[s]).tolist()) == {8, 7}
    assert not Wk.strong_mask(a, 0).any() and Wk.strong_mask(a, 10 ** 9).all()
    with pytest.raises(ValueError):
        Wk.weak_mask(a, 50, "rank")


def test_curves_on_a_toy(int_backend):
    """Removing more of the activations moves the model further: zeroed share and mass grow with p, the KL from the
    base grows (at most one inversion), and removing everything is the furthest of the weak removals."""
    ref = Wk.reference(int_backend)
    rng = np.random.default_rng(0)
    windows = [[0] + rng.integers(1, 37, 23).tolist() for _ in range(4)]
    ps = [25, 50, 75, 90, 95, 99, 100]
    for mode in ("layer",):
        s = Wk.sweep(ref, windows, ps, mode, "all")
        for kind in ("weak", "strong"):
            z = [r["zeroed"] for r in s[kind]]
            m = [r["mass"] for r in s[kind]]
            assert all(b >= a for a, b in zip(m, m[1:])), (kind, m)
            if kind == "weak":
                assert all(b > a for a, b in zip(z, z[1:]))
            kl = [r["kl"] for r in s[kind]]
            assert sum(b < a for a, b in zip(kl, kl[1:])) <= 1 and kl[0] < kl[-1]
            if kind == "weak":
                assert kl[-1] == max(kl)
        # the weak removal's mass is matched by the strong one's, with far fewer activations
        for w_, st in zip(s["weak"][:-1], s["strong"][:-1]):
            assert abs(w_["mass"] - st["mass"]) < 0.05 and st["zeroed"] <= w_["zeroed"]
        # the essay's asymmetry: removing the weakest quarter costs less than removing the same mass from the top
        assert s["weak"][0]["kl"] < s["strong"][0]["kl"]
    u = Wk.sweep(ref, windows[:1], [25, 75], "unit", [1])
    assert u["layers"] == [1] and u["weak"][0]["zeroed"] <= u["weak"][1]["zeroed"]


def test_flips_on_a_constructed_near_tie(int_backend):
    ref = Wk.reference(int_backend)
    V, ids = 37, [0, 3, 4, 5]
    Q = 65536
    base = np.zeros((4, V), np.int64)
    new = np.zeros((4, V), np.int64)
    base[0, [7, 8]] = [3 * Q, 1 * Q]; new[0, [7, 8]] = [3 * Q, 1 * Q]           # noqa: E702 - no flip
    base[1, [4, 9]] = [2 * Q + Q // 10, 2 * Q]; new[1, [4, 9]] = [2 * Q, 2 * Q + Q // 10]   # noqa: E702 near-tie
    base[2, [5, 6]] = [6 * Q, 1 * Q]; new[2, [5, 6]] = [0, 1 * Q]               # noqa: E702 - a clear flip
    base[3, 1] = Q; new[3, 2] = Q                                                # noqa: E702 - the last position
    f = Wk.flips(ref, ids, 75, logits=np.stack([base, new]))
    assert f["n_flips"] == 3 and f["n_near_tie"] == 1 and f["positions"] == 4
    a, b, c = f["flips"]
    assert (a["pos"], a["old"], a["new"], a["near_tie"], a["old_correct"], a["new_correct"]) == (1, 4, 9, True, True, False)
    assert a["margin"] == pytest.approx(0.1, abs=1e-4) and a["next"] == 4
    assert (b["pos"], b["old"], b["new"], b["near_tie"], b["old_correct"]) == (2, 5, 6, False, True)
    assert b["margin"] == pytest.approx(5, abs=1e-4) and b["old_logp"][1] < b["old_logp"][0]
    assert (c["pos"], c["next"], c["old_correct"]) == (3, None, False)
    assert f["base_near_tie"] == pytest.approx(1 / 4)       # margins 2, 0.1, 5, 1: one below 1
    # a real run: the flips are where the top-1s differ
    _, lg = Wk._run(ref, [CTX], [("none", 0.0), ("weak", 95.0)], "layer", "all", keep=True)
    g = Wk.flips(ref, CTX, 95)
    diff = np.flatnonzero(lg[0][0].argmax(-1) != lg[0][1].argmax(-1)).tolist()
    assert [x["pos"] for x in g["flips"]] == diff


def test_weak_ablation_and_endpoint(tmp_path, ckpt):  # noqa: F811
    out = Wk.weak_ablation(HybridRefBackend(ckpt), CTX, 75, "unit", [0])
    assert out["kind"] == "hybrid" and out["units"] == 12 and len(out["weak"]) == len(Wk.PS) and out["p"] == 75
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        r = json.loads(post(base + "/api/patch/weak", {"text": "the cat liked to play in the sun", "p": 90}))
        assert r["mode"] == "layer" and r["layers"] == [0, 1] and r["ps"] == list(map(float, Wk.PS))
        assert r["base"]["kl"] == 0 and len(r["strong"]) == 6 and r["p"] == 90.0
        assert all(str(f[k]) in r["pieces"] for f in r["flips"] for k in ("old", "new"))
        r2 = json.loads(post(base + "/api/patch/weak", {"ids": r["ids"], "p": 50, "mode": "unit", "layers": [1],
                                                         "ps": [50, 99]}))
        assert r2["layers"] == [1] and len(r2["weak"]) == 2
        for body, msg in (({"text": "the cat", "layers": [5]}, "layer 5"), ({"text": "the cat", "mode": "x"}, "mode"),
                          ({"text": "the cat", "p": 150}, "percentage")):
            with pytest.raises(urllib.error.HTTPError) as e:
                post(base + "/api/patch/weak", body)
            assert e.value.code == 400 and msg in json.loads(e.value.read())["error"]
    finally:
        httpd.shutdown()
