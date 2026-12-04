"""Integer rank-product FFNs with two through four branches."""

import numpy as np
import pytest

from experiments.integer_outer_vs_diag import initial, params
from tern import intref_hybrid as H


@pytest.mark.parametrize("mode,branches,width", [
    ("rank2", 2, 60), ("rank3", 3, 45), ("rank4", 4, 36),
])
def test_rank_product_integer_forward_and_backward(mode, branches, width):
    cfg, par = initial(mode, seed=9, batch=1, length=8)
    assert cfg.F == width and params(cfg) == 72512
    assert par["0.xy"].shape == (branches * width, cfg.D)
    assert par["0.C"].shape == (cfg.D, width)

    tok = np.arange(cfg.N, dtype=np.int64) % cfg.V
    model = H.Trainer(cfg, par, seed=9, steps=2)
    tape = model.forward(tok, tok)
    grad = model.backward(tape, tok, 1)
    for branch in range(branches):
        rows = grad["0.xy"][branch * width:(branch + 1) * width]
        assert np.any(rows != 0)

    flipped = {name: value.copy() for name, value in par.items()}
    flipped["0.xy"][(branches - 1) * width:] *= -1
    flipped_tape = H.Trainer(cfg, flipped, seed=9, steps=2).forward(tok, tok)
    delta = tape["layers"][1]["x"] - tape["layers"][0]["xm"]
    flipped_delta = flipped_tape["layers"][1]["x"] - flipped_tape["layers"][0]["xm"]
    error = np.mean(np.abs(flipped_delta + delta))
    signal = np.sqrt(np.mean(delta.astype(np.float64) ** 2))
    assert error < 0.01 * signal


def test_two_branch_rank_product_matches_elementwise_reference():
    cfg, par = initial("rank2", seed=3, batch=1, length=8)
    reference_cfg = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, cfg.B, cfg.T, FK=2)
    tok = np.arange(cfg.N, dtype=np.int64) % cfg.V
    rank_model = H.Trainer(cfg, par, seed=3, steps=2)
    reference_model = H.Trainer(reference_cfg, par, seed=3, steps=2)
    rank_tape = rank_model.forward(tok, tok)
    reference_tape = reference_model.forward(tok, tok)
    np.testing.assert_array_equal(rank_tape["logits"], reference_tape["logits"])
    np.testing.assert_array_equal(rank_tape["loss"], reference_tape["loss"])
    rank_grad = rank_model.backward(rank_tape, tok, 1)
    reference_grad = reference_model.backward(reference_tape, tok, 1)
    for name in rank_grad:
        np.testing.assert_array_equal(rank_grad[name], reference_grad[name], err_msg=name)
