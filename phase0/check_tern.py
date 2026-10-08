"""Run one trained BitLinear layer in the tern interpreter and check it matches MLX.

Takes layer 0's q_proj from runs/ternary-bitnet, feeds it a real activation
(a validation token after embedding + attn_norm), exports the trits and the
int8 activations, runs examples/bitlinear.tern, and compares:

- the integer accumulator, which must match exactly;
- the rescaled float output, against MLX's fp32 BitLinear.
"""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tern.interp import Interpreter

from .data import TokenStream
from .model import PRESETS, ModelConfig, Transformer, quantize_activations, ternarize, ternary_codes
from .train import RUNS_DIR

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "data" / "check"


def main():
    run = RUNS_DIR / "ternary-bitnet"
    config = json.loads((run / "config.json").read_text())
    model = Transformer(ModelConfig(**config["model"]))
    model.load_weights(str(run / "model.safetensors"))

    tokens = mx.array(np.asarray(TokenStream("valid").tokens[:16], dtype=np.int32))[None]
    layer = model.layers[0]
    x = layer.attn_norm(model.embed(tokens))[0, -1].astype(mx.float32)  # last token, (768,)
    w = layer.attn.q_proj.weight

    codes, w_scale = ternary_codes(w)
    x_scale = 127.0 / mx.max(mx.abs(x))
    x_int = mx.clip(mx.round(x * x_scale), -128, 127)
    acc_mlx = (codes @ x_int).astype(mx.int64)  # exact: |acc| <= 768 * 128 < 2^24
    y_mlx = quantize_activations(x[None]) @ ternarize(w).T  # fp32 BitLinear forward

    CHECK.mkdir(parents=True, exist_ok=True)
    np.save(CHECK / "weights.npy", np.array(codes).astype(np.int8))
    np.save(CHECK / "x.npy", np.array(x_int).astype(np.int8))

    t0 = time.perf_counter()
    Interpreter().run((ROOT / "examples" / "bitlinear.tern").read_text())
    dt = time.perf_counter() - t0
    acc_tern = np.load(CHECK / "y_tern.npy")

    acc_mlx = np.array(acc_mlx)
    y_tern = acc_tern * (w_scale.item() / x_scale.item())
    y_mlx = np.array(y_mlx)[0]
    exact = np.array_equal(acc_tern, acc_mlx)
    print(f"tern interpreter: {dt * 1e3:.0f} ms for a {codes.shape[0]}x{codes.shape[1]} matvec")
    print(f"integer accumulators identical: {exact} "
          f"({(acc_tern != acc_mlx).sum()} of {acc_mlx.size} differ)")
    print(f"float output max |diff|: {np.abs(y_tern - y_mlx).max():.2e} "
          f"(output scale {np.abs(y_mlx).max():.2f})")
    print(f"trits: {np.mean(np.array(codes) == 1):.1%} +, {np.mean(np.array(codes) == 0):.1%} 0, "
          f"{np.mean(np.array(codes) == -1):.1%} -")
    raise SystemExit(0 if exact else 1)


if __name__ == "__main__":
    main()
