"""The recomputed attention's spec (tern/intref_hybrid.py attend_3pass; docs/integer_hybrid.md "Recomputed
attention"): three passes over blocks of keys (the maximum, the sum of iexp, p and P v^), the scores never stored,
equal probs / attend bit for bit on random rows (any block size, int32 and quantized q) and on the real checkpoint's
rows (every layer's attention of a forward over a window of data/mix/valid.bin)."""

from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "runs" / "mix-d768-l12-v3-decay100m" / "step_268556"
VALID = ROOT / "data" / "mix" / "valid.bin"


def check(q, k, v, cfg, block):
    P = np.zeros((cfg.B, cfg.H, cfg.T, cfg.T), np.int64)
    out = IH.attend_3pass(q, k, v, cfg, block=block, probs_out=P)
    assert np.array_equal(P, IH.probs(q, k, cfg))
    assert np.array_equal(out, IH.attend(q, k, v, cfg))


@pytest.mark.parametrize("T,H,DH,kvq,ql,block", [(40, 2, 16, 1, 0, 7), (300, 3, 32, 4, 0, 256), (300, 2, 24, 4, 4, 32),
                                                 (513, 1, 96, 4, 0, 256), (130, 2, 8, 13, 1, 1)])
def test_three_pass_equals_probs_random(T, H, DH, kvq, ql, block):
    rng = np.random.default_rng(T + DH)
    cfg = IH.Cfg(70, H * DH, 1, H, 6, kvq, 2, T)
    big = (1 << 20) - 1
    # wide q / k / v (the clamp's range) and some rows of equal scores (ties of the maximum)
    q = rng.integers(-big, big + 1, (cfg.N, cfg.D))
    q[:7] = rng.integers(-3, 4, (7, cfg.D))
    q = IH.q_quant(q, cfg, ql)
    k = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    check(q, k, v, cfg, block)


@pytest.mark.real_checkpoint
@pytest.mark.skipif(not (REAL.is_dir() and VALID.exists()), reason="needs the real checkpoint and data/mix/valid.bin")
@pytest.mark.parametrize("ql", [0, 4])
def test_three_pass_equals_attend_real(monkeypatch, ql):
    """Every layer's attention of the training forward over 300 valid.bin tokens of step_268556 (int32 q and two-trit
    q): attend_3pass == attend, and the probabilities == probs."""
    cfg, par = HD.load_params(str(REAL))
    tok = np.memmap(VALID, dtype=np.uint16, mode="r")[777777:777777 + 300].astype(np.int64)
    calls = []
    attend = IH.attend

    def both(q, k, v, c):
        out = attend(q, k, v, c)
        P = np.zeros((c.B, c.H, c.T, c.T), np.int64)
        assert np.array_equal(IH.attend_3pass(q, k, v, c, block=128, probs_out=P), out)
        assert np.array_equal(P, IH.probs(q, k, c))
        calls.append(int(np.abs(out).max()))
        return out

    monkeypatch.setattr(IH, "attend", both)
    lg = HD.train_logits(cfg, par, tok, qlevels=ql)
    assert len(calls) == cfg.NL and min(calls) > 0 and lg.shape == (300, cfg.V)
