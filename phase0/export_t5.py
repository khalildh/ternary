"""Write every BitLinear layer of a trained checkpoint to one .t5 container.

Each entry is named after the module (e.g. "layers.0.attn.q_proj") and holds
the trit codes and the float32 absmean scale from phase0.model.ternary_codes,
packed 5 trits per byte (see tern/storage.py). Embeddings and norms stay float
and are not included. The file is read back and checked against MLX exactly.

    uv run python -m phase0.export_t5 [--checkpoint ...] [--config ...] [--out ...]
"""

import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from tern import storage

from .model import ModelConfig, Transformer, ternary_codes

RUN = Path("/Volumes/PRO-G40/Code/ternary/runs/ternary-bitnet")
BUILD = Path("/Volumes/PRO-G40/Code/ternary/build")


def bitlinear_codes(model):
    """{module name: (int8 codes, float32 scale)} for every ternary Linear."""
    out = {}
    for name, m in model.named_modules():
        if getattr(m, "ternary", None):
            if m.ternary == "latent_free":
                codes, scale = m.weight, m.scale[0]
            else:
                codes, scale = ternary_codes(m.weight)
            out[name] = (np.array(codes).astype(np.int8), np.float32(scale.item()))
    return dict(sorted(out.items()))


def mib(n):
    return f"{n / 2**20:8.2f} MiB"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=RUN / "model.safetensors")
    ap.add_argument("--config", type=Path, default=RUN / "config.json")
    ap.add_argument("--out", type=Path, default=None, help="default: build/<run>.t5")
    args = ap.parse_args()
    out = args.out or BUILD / f"{args.checkpoint.parent.name}.t5"
    if "runs" in out.resolve().parts:
        raise SystemExit(f"refusing to write inside runs/: {out}")

    config = json.loads(args.config.read_text())
    model = Transformer(ModelConfig(**{**config["model"], "compute_dtype": "float32"}))
    model.load_weights(str(args.checkpoint))
    layers = bitlinear_codes(model)

    out.parent.mkdir(parents=True, exist_ok=True)
    storage.save(out, {k: (c, float(s)) for k, (c, s) in layers.items()})

    # Read back and compare with MLX exactly.
    back = storage.load(out)
    assert list(back) == list(layers), "entry names/order differ"
    for name, (codes, scale) in layers.items():
        c, s = back[name]
        assert c.dtype == np.int8 and np.array_equal(c, codes), f"{name}: codes differ"
        assert np.float32(s) == scale, f"{name}: scale {s} != {scale}"

    n_trits = sum(c.size for c, _ in layers.values())
    payload = sum(storage.packed_size(c.size) for c, _ in layers.values())
    t5 = os.path.getsize(out)
    st = os.path.getsize(args.checkpoint)
    print(f"{len(layers)} BitLinear layers, {n_trits:,} trits -> {out}")
    print(f"  safetensors, whole model (fp32): {mib(st)}")
    print(f"  BitLinear weights as fp32:       {mib(4 * n_trits)}")
    print(f"  BitLinear weights as int8 codes: {mib(n_trits)}")
    print(f"  .t5 file (5 trits/byte):         {mib(t5)}  "
          f"({4 * n_trits / t5:.1f}x smaller than fp32, {n_trits / t5:.2f}x than int8; "
          f"header+names+scales {t5 - payload:,} bytes; {8 * t5 / n_trits:.3f} bits/trit)")
    print("round trip exact: codes and scales match phase0.model.ternary_codes")


if __name__ == "__main__":
    main()
