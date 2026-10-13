"""examples/attn_model.tern (the float32 attention models of triadic/train_memory.py as tern gpu kernels: the
transformer and the hybrid with ternary keys / values and triadic FFNs) against MLX: small random models
exported with triadic/export_attn.py give MLX's logits to float32 rounding; the interpreter's simulation of the
kernels and the compiled Metal kernels give the same bits; the decoder (token by token against the KV cache)
gives the same bits as the whole-sequence forward, with and without GPU batches (TERN_DEVICE=auto)."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tern.compiler import build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "attn_lm.tern"
needs_metal = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang and Metal on Apple Silicon",
)


def make_run(tmp, ffn, kv_bits):
    """A small random attention model saved like train_memory.py --save."""
    sys.path.insert(0, str(ROOT))
    import triadic.train_memory as T
    from phase0.model import ModelConfig
    args = {"mixer": "attn", "ffn": ffn, "kv_bits": kv_bits, "token_codes": "", "ffn_c_init": 1.0, "dim": 32,
            "layers": 2, "heads": 2, "dk": 16, "ffn_dk": 6, "tern_p": 8}
    T.KV_BITS, T.C_INIT = kv_bits, 1.0
    mx.random.seed(5)
    m = T.LM(ModelConfig(vocab_size=8192, dim=32, n_layers=2, n_heads=2, ffn_dim=64, compute_dtype="float32"),
             "attn", 8, 16, ffn, 6, "")
    for layer in m.layers:   # output projections with some weight, so every layer matters at init
        layer.attn.o_proj.weight = mx.random.normal(layer.attn.o_proj.weight.shape) * 0.2
        if ffn == "tri":
            layer.mlp.C = mx.random.normal(layer.mlp.C.shape) * 0.1
        else:
            layer.mlp.down_proj.weight = mx.random.normal(layer.mlp.down_proj.weight.shape) * 0.2
    T.KV_BITS = 0
    run = tmp / "run"
    run.mkdir()
    m.save_weights(str(run / "model.safetensors"))
    (run / "args.json").write_text(json.dumps(args))
    return run


@needs_metal
@pytest.mark.parametrize("ffn,kv_bits", [("tri", 2), ("mlp", 0), ("mlp", 4)])
def test_attn_model_matches_mlx(tmp_path, ffn, kv_bits):
    import triadic.export_attn as X
    out = tmp_path / "out"
    toks = np.random.default_rng(2).integers(0, 8192, (2, 7))
    X.export(make_run(tmp_path, ffn, kv_bits), out, tokens=toks)
    exe = tmp_path / "attn_lm"
    build(PROG.read_text(), exe, PROG)
    runs = {}
    for name, extra, env in [("compiled", [], {}), ("decode", ["--decode"], {}),
                             ("batched", ["--decode"], {"TERN_DEVICE": "auto"})]:
        c = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(out), *extra], capture_output=True,
                           text=True, timeout=180, cwd=ROOT, env={**os.environ, **env})
        assert c.returncode == 0, c.stderr
        runs[name] = np.load(out / "tern_logits.npy")
    err, agree = X.compare(out)
    assert err < 1e-4 and agree == 1.0, (err, agree)
    assert np.array_equal(runs["compiled"], runs["decode"])      # the KV-cache path: the same bits
    assert np.array_equal(runs["compiled"], runs["batched"])     # launches queued in GPU batches: the same bits
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(out)], capture_output=True, text=True,
                       timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(out / "tern_logits.npy"), runs["compiled"])   # interpreter == Metal, bit for bit
