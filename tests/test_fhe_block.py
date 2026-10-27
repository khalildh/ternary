"""fhe/ref.py, the float block the encrypted one computes (docs/fhe_block.md): with the model's own K / V
quantization it reproduces the integer forward's block 0 up to the int8 roundings; fhe/ckks_block.py's per-stage
reference agrees with it. (fhe/ckks_block.py itself needs OpenFHE in its own Python 3.10 environment: not run here.)"""

import numpy as np
import pytest

from fhe import ref as F
from tests.test_hybrid_decode import SMALL, make_ckpt


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return make_ckpt(tmp_path_factory.mktemp("fhe"), [70] + SMALL[1:5] + [4] + SMALL[6:])


def test_float_block_matches_integer(ckpt):
    r = F.check(ckpt, [0, 5, 69, 12, 12, 40, 3, 7])
    # int8 roundings only: ~8% of the update in this tiny random model (D 32), ~1% in the trained d192 one; a wrong
    # scale, sign or layout gives ~100%
    assert r["rel_quant"].max() < 0.2, r["rel_quant"]
    assert np.all(r["rel_raw"] >= 0)


def test_trace_reference_is_the_block(ckpt):
    ckks = pytest.importorskip("fhe.ckks_block", exc_type=ImportError)
    cfg, par = F.load(ckpt)
    W = F.mats(cfg, par, 0)
    x0, _ = F.integer_block0(cfg, par, [0, 5, 69, 12, 12, 40, 3, 7])
    ref, _, _ = ckks.reference(cfg, W, x0, 7)
    out = F.block(cfg, W, x0)[7]
    y = ref["cube (unnormalized)"] * ref["1 / (|px| |py|)"][0]
    assert np.allclose(ref["xm"] + y, out, atol=1e-9)
