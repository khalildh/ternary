"""Dense trilinear integer FFNs depend on all three code branches."""

import numpy as np
import pytest

from experiments.integer_outer_vs_diag import initial, params
from tern import intref_hybrid as H


@pytest.mark.parametrize("mode,expected", [("tri5", 67392), ("tri6", 79424)])
def test_dense_trilinear_integer_forward_and_backward(mode, expected):
    cfg, par = initial(mode, seed=9, batch=1, length=8)
    assert params(cfg) == expected
    assert par["0.xy"].shape == (3 * cfg.F, cfg.D)
    assert par["0.C"].shape == (cfg.D, cfg.F ** 3)

    tok = np.arange(cfg.N, dtype=np.int64) % cfg.V
    model = H.Trainer(cfg, par, seed=9, steps=2)
    tape = model.forward(tok, tok)
    grad = model.backward(tape, tok, 1)
    for branch in range(3):
        rows = grad["0.xy"][branch * cfg.F:(branch + 1) * cfg.F]
        assert np.any(rows != 0)
    assert np.any(grad["0.C"] != 0)

    flipped = {name: value.copy() for name, value in par.items()}
    flipped["0.xy"][2 * cfg.F:] *= -1
    flipped_model = H.Trainer(cfg, flipped, seed=9, steps=2)
    flipped_tape = flipped_model.forward(tok, tok)
    delta = tape["layers"][1]["x"] - tape["layers"][0]["xm"]
    flipped_delta = flipped_tape["layers"][1]["x"] - flipped_tape["layers"][0]["xm"]
    # Quantization and integer rounding make this only approximately odd.
    error = np.mean(np.abs(flipped_delta + delta))
    signal = np.sqrt(np.mean(delta.astype(np.float64) ** 2))
    assert error < 0.01 * signal
