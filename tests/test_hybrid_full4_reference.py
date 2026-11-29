"""The integer full four-branch outer product uses every coordinate tuple."""

import numpy as np
import pytest

from experiments.integer_outer_vs_diag import initial
from tern import intref_hybrid as H


@pytest.mark.parametrize("width", [5, 6, 7, 8, 10, 12])
def test_full_four_branch_integer_forward_and_backward(width):
    cfg, par = initial(f"full4_{width}", seed=9, batch=1, length=8)
    assert par["0.xy"].shape == (4 * width, cfg.D)
    assert par["0.C"].shape == (cfg.D, width ** 4)

    tok = np.arange(cfg.N, dtype=np.int64) % cfg.V
    model = H.Trainer(cfg, par, seed=9, steps=2)
    tape = model.forward(tok, tok)
    grad = model.backward(tape, tok, 1)
    for branch in range(4):
        rows = grad["0.xy"][branch * width:(branch + 1) * width]
        assert np.any(rows != 0)

    flipped = {name: value.copy() for name, value in par.items()}
    flipped["0.xy"][3 * width:] *= -1
    flipped_tape = H.Trainer(cfg, flipped, seed=9, steps=2).forward(tok, tok)
    delta = tape["layers"][1]["x"] - tape["layers"][0]["xm"]
    flipped_delta = flipped_tape["layers"][1]["x"] - flipped_tape["layers"][0]["xm"]
    error = np.mean(np.abs(flipped_delta + delta))
    signal = np.sqrt(np.mean(delta.astype(np.float64) ** 2))
    assert error < 0.01 * signal

    layer = tape["layers"][0]
    branch_scale = np.prod(layer["ac"].astype(np.float64) / 2 ** 32, axis=1)
    weight = model.W8("0.C").astype(np.float64) * model.e("0.C")[:, None] / 2 ** 32
    direct = ((layer["xy"].astype(np.float64) * branch_scale[:, None]) @ weight.T *
              np.sqrt(cfg.D0))
    relative_error = np.sqrt(np.mean((delta / 65536.0 - direct) ** 2) / np.mean(direct ** 2))
    assert relative_error < 0.01
