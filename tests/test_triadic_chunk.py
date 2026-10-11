"""triadic/train_memory.py: the chunkwise delta rule (chunked_delta) equals the per-token recurrence of the
triadic and the matrix delta memory, outputs and gradients, with float and ternary codes."""

import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import triadic.train_memory as T  # noqa: E402
from phase0.model import ModelConfig  # noqa: E402


@pytest.mark.parametrize("mixer, thresh", [("tri", 0.0), ("tri-tern", 1.0), ("delta", 0.0), ("delta-tern", 1.0)])
@pytest.mark.parametrize("chunk", [8, 32])
def test_chunked_equals_sequential(mixer, thresh, chunk):
    T.THRESH, T.C_INIT = thresh, 1.0
    cfg = ModelConfig(vocab_size=300, dim=32, n_layers=2, n_heads=2, ffn_dim=64, compute_dtype="float32")
    mx.random.seed(1)
    m = T.LM(cfg, mixer, 4, 4, "tri-tern" if thresh else "tri", 6, "all-embed" if mixer.startswith("tri") else "")
    mx.eval(m.parameters())
    x = mx.array(np.random.default_rng(2).integers(0, 300, (3, 64)).astype(np.int32))
    y = mx.array(np.random.default_rng(3).integers(0, 300, (3, 64)).astype(np.int32))

    def run(c):
        T.CHUNK = c
        loss, g = nn.value_and_grad(m, T.loss_fn)(m, x, y, 1.0)
        return loss.item(), {k: np.array(v) for k, v in __import__("mlx.utils").utils.tree_flatten(g)}
    try:
        l0, g0 = run(0)
        l1, g1 = run(chunk)
    finally:
        T.CHUNK = 0
    assert abs(l0 - l1) < 1e-5, (l0, l1)
    for k in g0:
        scale = max(np.abs(g0[k]).max(), 1e-6)
        assert np.abs(g0[k] - g1[k]).max() / scale < 2e-3, k
