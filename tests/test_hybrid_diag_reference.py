"""Structured integer FFNs match their selected columns of the full cube."""

import numpy as np
import pytest

from tern import intref_hybrid as H


@pytest.mark.parametrize('mode,f', [('diag', 12), ('hybrid', 32), ('bi5match', 11),
                                   ('bi6match', 15), ('bi4fullmatch', 25)])
def test_structured_pairs_match_masked_cube_forward_and_backward(mode, f):
    d = 64
    outer = H.Cfg(64, d, 2, 4, f, 1, 1, 8)
    structured = H.Cfg(64, d, 2, 4, f, 1, 1, 8,
                       FK={'diag': 2, 'hybrid': 3, 'bi5match': 5, 'bi6match': 5, 'bi4fullmatch': 5}[mode])
    rng = np.random.default_rng(7)
    par_outer = {}
    for name, rows, cols in H.mat_names(outer):
        par_outer[name], par_outer[name + ".e"] = H.quantize_rows(rng.normal(0, .02, (rows, cols)))
    for name in H.gain_names(outer):
        par_outer[name] = np.full(d, 1 << 16, dtype=np.int64)
    par_structured = {k: v.copy() for k, v in par_outer.items()}
    columns = H.pair_columns(structured)
    keep = np.zeros(f * f, dtype=bool)
    keep[columns] = True
    for layer in range(outer.NL):
        name = f"{layer}.C"
        par_outer[name][:, ~keep] = 0
        par_structured[name] = par_outer[name][:, columns].copy()

    tok = rng.integers(0, outer.V, outer.N, dtype=np.int64)
    tgt = rng.integers(0, outer.V, outer.N, dtype=np.int64)
    model_outer = H.Trainer(outer, par_outer, seed=3, steps=2)
    model_structured = H.Trainer(structured, par_structured, seed=3, steps=2)
    tape_outer = model_outer.forward(tok, tgt)
    tape_structured = model_structured.forward(tok, tgt)
    np.testing.assert_array_equal(tape_outer["logits"], tape_structured["logits"])
    np.testing.assert_array_equal(tape_outer["loss"], tape_structured["loss"])

    grad_outer = model_outer.backward(tape_outer, tok, 1)
    grad_structured = model_structured.backward(tape_structured, tok, 1)
    for name in grad_outer:
        expected = grad_outer[name]
        if name.endswith(".C"):
            expected = expected[:, columns]
        np.testing.assert_array_equal(expected, grad_structured[name], err_msg=name)
