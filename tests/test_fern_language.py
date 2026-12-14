import numpy as np
import pytest

from triadic.fern_language import ByteLoop, MODES
from triadic.step_loops import H, integer_matmuls


def test_first_pass_and_causal_prefix():
    x = np.arange(48)
    targets = np.tile(x+1, (4, 1))
    first = None
    with integer_matmuls():
        for mode in MODES:
            model = ByteLoop(mode, 7, 40)
            heads = model.forward_trace(x, targets)["heads"]
            if first is None:
                first = heads[0]["logits"]
            np.testing.assert_array_equal(first, heads[0]["logits"])
            # Change future inputs and all targets, including prefix labels.
            other = model.forward_trace(np.where(x < 12, x, 88), targets+2)["heads"]
            for a, b in zip(heads, other):
                np.testing.assert_array_equal(a["logits"][:12], b["logits"][:12])


@pytest.mark.parametrize("mode", MODES)
def test_feedback_and_gradient_paths(mode):
    model = ByteLoop(mode, 2, 30)
    w = model.w.copy()
    x = np.arange(48) % 17
    with integer_matmuls():
        model.train_trace(x, np.tile(x+1, (4, 1)))
    f = model.last["f"]
    layers = f["layers"]
    assert "scaled" not in layers[-1]
    for i in range(3):
        expected = f["heads"][i]["x"]
        if mode != "plain":
            expected = layers[i]["scaled"]
        if mode in ("project", "anchor"):
            expected = H.rshr(expected @ w.T, 16)
        if mode == "anchor":
            expected += layers[0]["x"]
        np.testing.assert_array_equal(layers[i+1]["x"], expected)
    assert bool(np.any(model.skip)) == (mode == "anchor")
    assert bool(np.any(model.dw)) == (mode in ("project", "anchor"))
    assert bool(np.any(model.w != w)) == (mode in ("project", "anchor"))


def test_zero_projection_routes_future_gradients_to_input():
    # With W=0 the first three transitions return the embedding unchanged.
    # Only supervise the final head. Its gradient must reach E via the skip.
    model = ByteLoop("anchor", 7, 40)
    model.w.fill(0)
    x = np.arange(48) % 7
    targets = np.full((4, len(x)), -1, np.int64)
    targets[-1] = x+1
    with integer_matmuls():
        f = model.forward_trace(x, targets)
        grads = model.backward(f, x, 1)
        for layer in f["layers"][1:]:
            np.testing.assert_array_equal(layer["x"], model.start)
        assert np.any(model.skip)
        np.testing.assert_array_equal(f["dx0"], model.skip)
        # Block the direct gradient without changing any saved forward values.
        skip = model.skip.copy()
        model.mode = "project"
        no_skip = model.backward(f, x, 1)
        de = np.zeros_like(grads["E"])
        np.add.at(de, x, skip)
        assert not np.any(f["dx0"])
        np.testing.assert_array_equal(grads["E"], H.satc(no_skip["E"] + H.rshr(de, 4)))
