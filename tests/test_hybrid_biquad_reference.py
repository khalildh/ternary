"""The integer mixed FFN adds a bilinear core and a full four-way component."""

import numpy as np

from experiments.integer_outer_vs_diag import initial, params
from tern import intref_hybrid as H


def test_mixed_integer_components_and_gradients():
    cfg, par = initial("biquad", seed=9, batch=1, length=8)
    assert params(cfg) == 132032
    assert H.code_widths(cfg) == [23, 23, 3, 3, 3, 3]
    assert par["0.xy"].shape == (58, cfg.D)
    assert par["0.C"].shape == (cfg.D, 506 + 81)

    tok = np.arange(cfg.N, dtype=np.int64) % cfg.V
    model = H.Trainer(cfg, par, seed=9, steps=2)
    tape = model.forward(tok, tok)
    grad = model.backward(tape, tok, 1)
    for branch, width in enumerate(H.code_widths(cfg)):
        offset = sum(H.code_widths(cfg)[:branch])
        assert np.any(grad["0.xy"][offset:offset + width] != 0)
    assert np.any(grad["0.C"][:, :506] != 0)
    assert np.any(grad["0.C"][:, 506:] != 0)

    def first_delta(weights):
        run = H.Trainer(cfg, weights, seed=9, steps=2).forward(tok, tok)
        return run["layers"][1]["x"] - run["layers"][0]["xm"]

    bilinear_only = {name: value.copy() for name, value in par.items()}
    bilinear_only["0.C"][:, 506:] = 0
    four_way_only = {name: value.copy() for name, value in par.items()}
    four_way_only["0.C"][:, :506] = 0
    delta = tape["layers"][1]["x"] - tape["layers"][0]["xm"]
    np.testing.assert_array_equal(delta, first_delta(bilinear_only) + first_delta(four_way_only))

    layer = tape["layers"][0]
    weight = model.W8("0.C").astype(np.float64) * model.e("0.C")[:, None] / 2 ** 32
    direct = ((layer["bi"].astype(np.float64) * layer["abi"][:, None] / 2 ** 40) @ weight[:, :506].T +
              (layer["quad"].astype(np.float64) * layer["aq"][:, None] / 2 ** 48) @ weight[:, 506:].T)
    direct *= np.sqrt(cfg.D0)
    relative_error = np.sqrt(np.mean((delta / 65536.0 - direct) ** 2) / np.mean(direct ** 2))
    assert relative_error < 0.01
