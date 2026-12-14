import numpy as np
import pytest

from triadic.fern_probe import Anchored, GraphTrainer, UNIT, anchor, normalized
from triadic.query_loop import query_steps
from triadic.step_loops import structured_batch, integer_matmuls


def test_scale_and_zero():
    h = np.array([[3, -4], [0, 0]], dtype=np.int64) * UNIT
    start = np.eye(2, dtype=np.int64) * UNIT
    w = np.eye(2, dtype=np.int64) * 22938
    np.testing.assert_array_equal(anchor(h, start, w), anchor(7*h, start, w))
    np.testing.assert_array_equal(anchor(h, start, w)[1], start[1])
    with pytest.raises(OverflowError):
        normalized(h * 10000)


def test_no_label_leakage_and_cached_query_parity():
    tr = Anchored(4, batch=2)
    x, y, z, _, _ = structured_batch(np.random.default_rng(2), batch=2)
    with integer_matmuls():
        tr.train_trace(x, y, z)
        expected = tr.forward_trace(x, y, z)["heads"]
        other = tr.forward_trace(x, np.where(y < 0, y, (y+1) % 16), z)["heads"]
        for i, (logits, state) in enumerate(query_steps(
                tr, x, z, depth=4, transition=lambda h, start: anchor(h, start, tr.w))):
            for ref in (expected, other):
                np.testing.assert_array_equal(logits, ref[i]["logits"][tr.query_mask[:, 0]])
                np.testing.assert_array_equal(state, ref[i]["x"][tr.query_mask[:, 0]])


def test_first_pass_identical_and_anchor_learns():
    a, b = Anchored(1, batch=2), GraphTrainer(1, batch=2)
    x, y, z, _, _ = structured_batch(np.random.default_rng(11), batch=2)
    before = a.w.copy()
    with integer_matmuls():
        a.train_trace(x, y, z)
        b.train_trace(x, y, z)
    np.testing.assert_array_equal(a.last["f"]["heads"][0]["logits"],
                                  b.last["f"]["heads"][0]["logits"])
    assert np.any(a.w != before)
    assert a.w.dtype == np.int64


def test_single_pass_has_no_anchor_gradient():
    tr = Anchored(3, batch=2, iterations=1)
    x, y, z, _, _ = structured_batch(np.random.default_rng(12), batch=2, iterations=1)
    with integer_matmuls():
        tr.train_trace(x, y, z)
    assert not tr.dw.any()


def test_norm_only_transition_preserves_direction_and_independent_rows():
    h = np.array([[UNIT, -UNIT, 0], [0, UNIT, 0]], dtype=np.int64)
    u, _ = normalized(h)
    np.testing.assert_array_equal(u[1], h[1])
    np.testing.assert_array_equal(u[0], [46341, -46341, 0])
    np.testing.assert_array_equal(u, normalized(h * np.array([[8], [3]]))[0])


def test_competing_transitions_rejected():
    tr = GraphTrainer(0, batch=2)
    x, y, z, _, _ = structured_batch(np.random.default_rng(12), batch=2)
    with pytest.raises(ValueError):
        next(query_steps(tr, x, z, depth=4, interval=2, transition=lambda h, x0: h))
