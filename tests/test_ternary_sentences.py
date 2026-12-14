import numpy as np
import pytest

from scripts.research.field_cpu.ternary_sentences import PackedEncoder, export, pack, unpack


@pytest.mark.parametrize("trits", [1, 2, 3])
def test_group_padding_and_reload(tmp_path, trits):
    x = np.random.default_rng(23).normal(size=(7, 64)).astype(np.float32)
    x[0] = 0
    x[-1] *= 21
    codes, scales = pack(x, trits)
    assert codes.size == (x.size * trits + 4) // 5
    assert codes.max() <= 242
    restored = unpack(codes, scales, x.shape, trits)
    assert restored.dtype == np.float32
    assert not restored[0].any()
    assert np.linalg.norm(x-restored) / np.linalg.norm(x) < {1: .55, 2: .25, 3: .12}[trits]
    path = tmp_path / "weights.npz"
    export({"a.weight": x, "a.bias": x[1], "pooler.weight": x}, path, trits)
    model = PackedEncoder.__new__(PackedEncoder)
    model.load_weights(path)
    assert set(model.params) == {"a.weight", "a.bias"}
    np.testing.assert_array_equal(model.params["a.weight"], restored)
    np.testing.assert_array_equal(model.params["a.bias"], x[1])


def test_single_trit_exact():
    x = np.resize(np.array([-1., 0., 1.]), 64)
    np.testing.assert_array_equal(unpack(*pack(x, 1), x.shape, 1), x)


def test_reject_invalid_weights():
    for x in (np.ones(63), np.full(64, np.nan), np.full(64, 1e6)):
        with pytest.raises(ValueError):
            pack(x, 2)
    codes, scales = pack(np.ones(64), 2)
    for bad in (codes[:-1], np.full_like(codes, 243), codes.astype(float)):
        with pytest.raises(ValueError):
            unpack(bad, scales, (64,), 2)
