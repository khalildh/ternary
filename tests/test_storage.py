import struct

import numpy as np
import pytest

from tern import storage
from tern.interp import Interpreter
from tern.runtime import TernError
from tern.tensors import load_trits
from ternary.paths import RUNS

CHECKPOINT = RUNS / "ternary-bitnet" / "model.safetensors"


def rand_trits(rng, shape):
    return rng.integers(-1, 2, size=shape).astype(np.int8)


# ------------------------------------------------------------ packing


def test_digit_order():
    # first trit is the least significant base-3 digit (digit = trit + 1)
    assert storage.pack([0, 0, 0, 0, 0]) == bytes([121])
    assert storage.pack([-1] * 5) == bytes([0])
    assert storage.pack([1] * 5) == bytes([242])
    assert storage.pack([1, -1, -1, -1, -1]) == bytes([2])
    assert storage.pack([-1, -1, -1, -1, 1]) == bytes([162])
    # byte - 121 is the balanced value read little-endian: + - 0 + 0 -> 1 - 3 + 27 = 25
    assert storage.pack([1, -1, 0, 1, 0])[0] - 121 == 25
    # short tail padded with 0-trits
    assert storage.pack([1]) == bytes([2 + 3 + 9 + 27 + 81])


def test_all_243_bytes_roundtrip():
    b = bytes(range(243))
    trits = storage.unpack(b, (243 * 5,))
    assert storage.pack(trits) == b


@pytest.mark.parametrize("seed", range(40))
def test_pack_roundtrip_random_shapes(seed):
    rng = np.random.default_rng(seed)
    ndim = int(rng.integers(0, 4))
    shape = tuple(int(s) for s in rng.integers(0, 23, size=ndim))
    t = rand_trits(rng, shape)
    data = storage.pack(t)
    assert len(data) == -(-t.size // 5)
    back = storage.unpack(data, shape)
    assert back.dtype == np.int8 and back.shape == t.shape and np.array_equal(back, t)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 768 * 3 + 1, 100_003])
def test_pack_roundtrip_lengths(n):
    t = rand_trits(np.random.default_rng(n), (n,))
    assert np.array_equal(storage.unpack(storage.pack(t), (n,)), t)


def test_pack_rejects_and_unpack_validates():
    with pytest.raises(ValueError):
        storage.pack([0, 2])
    with pytest.raises(ValueError):
        storage.unpack(bytes([243]), (5,))
    with pytest.raises(ValueError):
        storage.unpack(bytes([121, 121]), (5,))  # wrong length
    with pytest.raises(ValueError):
        storage.unpack(bytes([0]), (3,))  # nonzero padding


# ------------------------------------------------------------ files


@pytest.mark.parametrize("seed", range(10))
def test_container_roundtrip(seed, tmp_path):
    rng = np.random.default_rng(100 + seed)
    tensors = {}
    for i in range(int(rng.integers(1, 6))):
        shape = tuple(int(s) for s in rng.integers(1, 40, size=int(rng.integers(1, 4))))
        scale = float(np.float32(rng.random())) if rng.random() < 0.7 else None
        tensors[f"layers.{i}.proj"] = (rand_trits(rng, shape), scale)
    path = tmp_path / "m.t5"
    storage.save(path, tensors)
    back = storage.load(path)
    assert list(back) == list(tensors)
    for k, (c, s) in tensors.items():
        assert np.array_equal(back[k][0], c) and back[k][0].shape == c.shape
        assert back[k][1] == s


def test_header_layout():
    data = storage.dumps({"w": (np.ones((2, 3), np.int8), 0.5)})
    assert data[:4] == b"TRT5"
    assert struct.unpack_from("<HHI", data, 4) == (1, 0, 1)
    assert struct.unpack_from("<H", data, 12) == (1,) and data[14:15] == b"w"
    assert struct.unpack_from("<BB2Qf Q", data, 15) == (2, 1, 2, 3, 0.5, 2)
    assert len(data) == 15 + 2 + 16 + 4 + 8 + 2


def test_bad_files():
    good = storage.dumps({"a": np.zeros(7, np.int8)})
    for bad in (b"NOPE" + good[4:], good[:-1], good + b"\0", good[:4] + b"\x02" + good[5:]):
        with pytest.raises(ValueError):
            storage.loads(bad)


# ------------------------------------------------------------ interpreter


def test_load_trits_t5_and_save_trits(tmp_path):
    rng = np.random.default_rng(7)
    w = rand_trits(rng, (13, 37))
    np.save(tmp_path / "w.npy", w)
    src = tmp_path / "w.npy"
    out = tmp_path / "w.t5"
    Interpreter().run(f'save_trits("{out}", load_trits("{src}"))')
    assert np.array_equal(storage.load(out)[""][0], w)
    assert load_trits(str(out)).rows == load_trits(str(src)).rows
    Interpreter().run(f'save_trits("{tmp_path / "s.t5"}", load_trits("{out}"), 0.25)')
    assert storage.load(tmp_path / "s.t5")[""][1] == 0.25

    # magic detection without the extension, and named entries in a container
    storage.save(tmp_path / "noext", {"": w})
    assert load_trits(str(tmp_path / "noext")).rows == load_trits(str(src)).rows
    storage.save(tmp_path / "m.t5", {"a": w, "b": (-w, 2.0)})
    assert load_trits(str(tmp_path / "m.t5#b")).rows == [(n, p) for p, n in load_trits(str(src)).rows]
    with pytest.raises(TernError):
        load_trits(str(tmp_path / "m.t5"))
    with pytest.raises(TernError):
        load_trits(str(tmp_path / "m.t5#c"))
    with pytest.raises(TernError):
        Interpreter().run(f'save_trits("{tmp_path / "x.t5"}", 3)')


# ------------------------------------------------------------ real checkpoint


@pytest.mark.real_checkpoint
@pytest.mark.skipif(not CHECKPOINT.exists(), reason="trained checkpoint not available")
def test_checkpoint_layers_roundtrip():
    import json

    from phase0.export_t5 import bitlinear_codes
    from phase0.model import ModelConfig, Transformer, ternary_codes

    config = json.loads((CHECKPOINT.parent / "config.json").read_text())
    model = Transformer(ModelConfig(**config["model"]))
    model.load_weights(str(CHECKPOINT))
    layers = bitlinear_codes(model)
    assert len(layers) == 7 * config["model"]["n_layers"]
    back = storage.loads(storage.dumps({k: (c, float(s)) for k, (c, s) in layers.items()}))
    q = model.layers[0].attn.q_proj.weight
    codes, scale = ternary_codes(q)
    assert np.array_equal(back["layers.0.attn.q_proj"][0], np.array(codes).astype(np.int8))
    assert back["layers.0.attn.q_proj"][1] == scale.item()
    for k, (c, s) in layers.items():
        assert np.array_equal(back[k][0], c) and back[k][1] == s
