import numpy as np
import pytest
from triadic.step_loops import GraphTrainer, structured_batch, integer_matmuls, state_hash, H
from triadic.hybrid_step_loops import HybridTrainer
from triadic.query_loop import query_logits
from triadic.sparse_integer import sparse_integer_matmuls


def test_sparse_integer_products_and_training_are_exact():
    rng = np.random.default_rng(12)
    cases = []
    for shape in ((17, 128), (2, 3, 17, 128)):
        a = rng.integers(-500, 501, shape, dtype=np.int64)
        b = rng.integers(-500, 501, (128, 256), dtype=np.int64)
        a[rng.random(a.shape) < .97] = 0
        cases.extend([(a, b), (b.T, a.swapaxes(-1, -2))])
    expected = [np.matmul(a, b) for a, b in cases]
    with sparse_integer_matmuls() as counts:
        for (a, b), out in zip(cases, expected):
            np.testing.assert_array_equal(H.mm(a, b), out)
        with pytest.raises(TypeError):
            H.mm(np.ones((2, 2)), np.ones((2, 2)))
        assert counts['sparse'] > 0
    a = GraphTrainer(0, names=128, batch=1, steps=10)
    b = GraphTrainer(0, names=128, batch=1, steps=10)
    for _ in range(2):
        x, y, z, _, _ = structured_batch(rng, names=128, dim=256, batch=1)
        with integer_matmuls():
            a.train_trace(x, y, z)
        with sparse_integer_matmuls():
            b.train_trace(x, y, z)
        assert state_hash(a) == state_hash(b)
        for n in a.last['G']:
            np.testing.assert_array_equal(a.last['G'][n], b.last['G'][n])


@pytest.mark.parametrize('names', [16, 128])
def test_query_only_matches_full_logits_at_every_step(names):
    tr = HybridTrainer(4, names=names, batch=2, steps=10)
    rng = np.random.default_rng(2)
    with sparse_integer_matmuls():
        x, y, z, _, _ = structured_batch(rng, names=names, dim=2*names, batch=2)
        tr.train_trace(x, y, z)
        x, y, z, _, _ = structured_batch(rng, names=names, dim=2*names, batch=2, iterations=13)
        before = state_hash(tr)
        for interval in (0, 1, 2, 4, 8):
            tr.iterations = 13
            tr.reset_interval = interval
            f = tr.forward_trace(x, y, z)
            expected = np.stack([h['logits'].reshape(2, names+1, names)[:, -1] for h in f['heads']])
            actual = query_logits(tr, x, z, depth=13, interval=interval)
            np.testing.assert_array_equal(actual, expected)
        assert state_hash(tr) == before
