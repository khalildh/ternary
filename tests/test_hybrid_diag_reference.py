"""The FK=2 integer FFN must be the FK=0 cube restricted to its diagonal."""

import numpy as np

from tern import intref_hybrid as H


def test_elementwise_matches_diagonal_cube_forward_and_backward():
    f, d = 12, 64
    outer = H.Cfg(64, d, 2, 4, f, 1, 1, 8)
    diag = H.Cfg(64, d, 2, 4, f, 1, 1, 8, FK=2)
    rng = np.random.default_rng(7)
    par_outer = {}
    for name, rows, cols in H.mat_names(outer):
        par_outer[name], par_outer[name + ".e"] = H.quantize_rows(rng.normal(0, .02, (rows, cols)))
    for name in H.gain_names(outer):
        par_outer[name] = np.full(d, 1 << 16, dtype=np.int64)
    par_diag = {k: v.copy() for k, v in par_outer.items()}
    columns = np.arange(f) * (f + 1)
    keep = np.zeros(f * f, dtype=bool)
    keep[columns] = True
    for layer in range(outer.NL):
        name = f"{layer}.C"
        par_outer[name][:, ~keep] = 0
        par_diag[name] = par_outer[name][:, columns].copy()

    tok = rng.integers(0, outer.V, outer.N, dtype=np.int64)
    tgt = rng.integers(0, outer.V, outer.N, dtype=np.int64)
    model_outer = H.Trainer(outer, par_outer, seed=3, steps=2)
    model_diag = H.Trainer(diag, par_diag, seed=3, steps=2)
    tape_outer = model_outer.forward(tok, tgt)
    tape_diag = model_diag.forward(tok, tgt)
    np.testing.assert_array_equal(tape_outer["logits"], tape_diag["logits"])
    np.testing.assert_array_equal(tape_outer["loss"], tape_diag["loss"])

    grad_outer = model_outer.backward(tape_outer, tok, 1)
    grad_diag = model_diag.backward(tape_diag, tok, 1)
    for name in grad_outer:
        expected = grad_outer[name]
        if name.endswith(".C"):
            expected = expected[:, columns]
        np.testing.assert_array_equal(expected, grad_diag[name], err_msg=name)
