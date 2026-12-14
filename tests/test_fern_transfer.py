import numpy as np
import pytest

from triadic.fern_probe import normalized
from triadic.fern_transfer import walks
from triadic.query_loop import query_steps
from triadic.step_loops import GraphTrainer, H, integer_matmuls


def test_changing_tables_have_independent_expected_walks():
    n, count, depth = 32, 8, 27
    tok, _, changes, expected, _ = walks(n, count, depth, 13)
    assert list(changes) == [13, 26]
    static = walks(n, count, depth, 0)[3]
    np.testing.assert_array_equal(expected[:13], static[:13])
    assert np.any(expected[13] != static[13])
    table = tok.reshape(count, n+1)
    state = table[:, -1]
    for step in range(depth):
        if step in changes:
            table = changes[step].reshape(count, n+1)
        state = table[np.arange(count), state]
        np.testing.assert_array_equal(state, expected[step])


@pytest.mark.parametrize("mode", ["plain", "norm", "reset"])
def test_updated_memory_matches_uncached_forward(mode):
    # Rebuild all rows one step at a time with the previous latent query.
    # A refresh must never reset the query or restart the reset counter.
    n, count, depth = 32, 2, 7
    tok, features, changes, _, _ = walks(n, count, depth, 3)
    tr = GraphTrainer(17, names=n, batch=count, trace=False)
    tr.iterations = 1  # keep the four-hop model's FFN scaling
    q = tr.query_mask[:, 0]
    targets = np.full((1, tr.cfg.N), -1, np.int64)
    targets[0, q] = 0
    interval = 2 if mode == "reset" else 0
    transition = (lambda h, start: normalized(h)[0]) if mode == "norm" else None
    with integer_matmuls():
        actual = list(query_steps(tr, tok, features, depth=depth, transition=transition,
                                  interval=interval, memory_updates=changes))
        state = H.embed(tr.W8("E"), tr.e("E"), tok)[q]
        for i, (logits, latent) in enumerate(actual):
            tok = changes.get(i, tok)
            x = features.copy()
            x[q] = state - H.embed(tr.W8("E"), tr.e("E"), tok)[q]
            f = tr.forward_trace(tok, targets, x)
            state = f["x"][q]
            np.testing.assert_array_equal(logits, f["logits"][q])
            np.testing.assert_array_equal(latent, state)
            if mode == "norm":
                state = normalized(state)[0]
            if interval and (i+1) % interval == 0:
                state = H.embed(tr.W8("E"), tr.e("E"), logits.argmax(-1))
