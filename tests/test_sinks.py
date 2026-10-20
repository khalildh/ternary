"""lens/sinks.py: attention sinks, previous-token heads and massive activations of an inspector trace."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from lens import inspector as I
from lens import sinks as S
from chat.engine import RefBackend
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R


def synthetic(T=10, D=16, seed=0, huge=None):
    """A 2-layer trace: layer 0 head 0 a perfect sink, head 1 a perfect previous-token head, head 2 self, head 3
    uniform over the past; layer 1 uniform everywhere. huge = (layer, dim, pos, value) planted in x[layer + 1]."""
    rng = np.random.default_rng(seed)
    uni = np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]
    sink = np.zeros((T, T)); sink[:, 0] = 1
    prev = np.zeros((T, T)); prev[0, 0] = 1; prev[np.arange(1, T), np.arange(T - 1)] = 1
    attn = [np.stack([sink, prev, np.eye(T), uni]), np.stack([uni] * 4)]
    x = [rng.normal(size=(T, D)) for _ in range(3)]
    if huge:
        l, d, t, v = huge
        x[l + 1][t, d] = v
    z = np.zeros((T, 4))
    return I.Trace(list(range(T)), x, x[1:], attn, [z, z], [z, z], z, "test")


def test_head_kinds():
    T = 10
    out = S.sinks(synthetic(T))
    h = {(e["layer"], e["head"]): e for e in out["heads"]}
    assert len(out["heads"]) == 8 and out["heads_per_layer"] == 4 and out["n_layers"] == 2
    assert h[0, 0]["kind"] == "sink" and h[0, 0]["sink"] == 1
    assert h[0, 0]["dist"] == pytest.approx(np.mean(np.arange(1, T)))
    assert h[0, 1]["kind"] == "previous-token" and h[0, 1]["prev"] == 1 and h[0, 1]["dist"] == pytest.approx(1)
    assert h[0, 1]["sink"] == pytest.approx(1 / (T - 1))           # q = 1: the previous token is position 0
    assert h[0, 2]["kind"] == "self" and h[0, 2]["self"] == 1 and h[0, 2]["dist"] == 0
    assert h[0, 3]["kind"] == "mixed" and h[0, 3]["sink"] < 0.5
    assert all(h[1, k]["kind"] == "mixed" for k in range(4))
    # the threshold is a parameter: the uniform head's share on position 0 is mean(1/(q+1)) over q >= 1
    s3 = h[0, 3]["sink"]
    assert s3 == pytest.approx(np.mean(1 / np.arange(2, T + 1)))
    assert S.sinks(synthetic(T), sink=s3 - 1e-6)["heads"][3]["kind"] == "sink"
    json.dumps(out)


def test_one_position():
    out = S.sinks(synthetic(1))
    assert all(e["kind"] == "mixed" and e["sink"] is None for e in out["heads"])
    assert out["pos0_norm_ratio"] == [None, None]
    json.dumps(out)


def test_massive_activation():
    T, D = 12, 16
    tr = synthetic(T, D, huge=(1, 5, 0, 1000.0))
    tr.x[2][7, 5] = -600.0                                          # a second carrier, over half the largest
    out = S.sinks(tr, top=3)
    m = out["massive"][1]
    assert m["layer"] == 1 and len(m["dims"]) == 3
    d = m["dims"][0]
    assert d["dim"] == 5 and d["max_abs"] == 1000 and d["positions"] == [0, 7]
    assert d["ratio"] == pytest.approx(1000 / np.median(np.abs(tr.x[2])))
    assert d["ratio"] > 500 and m["dims"][1]["ratio"] < 10
    assert out["massive"][0]["dims"][0]["ratio"] < 10
    # position 0 carries it: its norm is far above the others' median after layer 1, not after layer 0
    r = out["pos0_norm_ratio"]
    assert r[1] > 100 and r[0] < 3
    n = np.linalg.norm(tr.x[2], axis=-1)
    assert r[1] == pytest.approx(n[0] / np.median(n[1:]))


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37)))
    return path


def test_random_model(model):
    b = RefBackend(model)
    ids = [0, 5, 9, 3, 7, 7, 1, 30, 2, 11]
    tr = I.trace(b, ids)
    out = S.sinks(tr, top=4)
    L, H = b.M.n_layers, b.M.n_heads
    assert len(out["heads"]) == L * H and len(out["massive"]) == L and len(out["pos0_norm_ratio"]) == L
    for e in out["heads"]:
        assert e["kind"] in ("sink", "previous-token", "self", "mixed")
        assert -1e-6 <= e["sink"] <= 1 + 1e-6 and 0 <= e["dist"] <= len(ids) - 1
    for m in out["massive"]:
        assert len(m["dims"]) == 4 and all(d["ratio"] >= 1 and d["positions"] for d in m["dims"])
        assert [d["max_abs"] for d in m["dims"]] == sorted((d["max_abs"] for d in m["dims"]), reverse=True)
    json.dumps(out)


def test_server_sinks(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    httpd = serve(Chat(RefBackend(tmp_path / "m.npz"), tok), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        s = json.loads(post(base + "/api/inspect", {"text": "the cat sat in the sun"}))
        out = json.loads(urllib.request.urlopen(base + f"/api/inspect/sinks?trace={s['trace']}&top=3").read())
        assert out["T"] == len(s["tokens"]) and len(out["heads"]) == s["n_layers"] * s["heads"]
        assert all(len(m["dims"]) == 3 for m in out["massive"])
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/inspect/sinks?trace=nope")
        assert e.value.code == 400
    finally:
        httpd.shutdown()
