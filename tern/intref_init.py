"""Initialization of an integer ternary model for float-free training (docs/integer_trainer.md).

Builds the integer model file that `load_imodel` reads (tern/intops.py, tern/rt_int.c), with the
same distribution as phase0.model's float init of a latent-free ternary Transformer:

    embedding     e ~ N(0, 0.02) per element  -> int8 rows + per-row scale (intref.quantize_model "row")
    BitLinear     w ~ N(0, std), std = 0.02 (o_proj, down_proj: 0.02 / sqrt(2 n_layers))
                  -> trits clip(round(w / absmean(w)), -1, 1) and scale = absmean(w) (Q24)
                  (phase0.model.ternary_codes: the latent-free init; ~69% nonzero trits)
    norm gains    1.0 (Q16 65536)
    tables        RoPE cos/sin, SiLU (intref.tables)

Random numbers are drawn with numpy's PCG64 from `seed` (offline, like the tables; the run-time
trainer never touches a float). The draws are not MLX's, so an MLX model with the same seed has
the same distribution, not the same values.

    uv run python -m tern.intref_init --preset smoke --out data/int_train/init_smoke.npz
    uv run python -m tern.intref_init --dim 64 --layers 2 --heads 4 --ffn 176 --vocab 64 --out m.npz
"""

import argparse
import math

import numpy as np

from . import intref as R

EMBED_STD = 0.02
EPS = 1e-5
PRESETS = {  # phase0.model.PRESETS, plus a micro model for bit-exactness tests
    "micro": dict(dim=64, n_layers=2, n_heads=4, ffn_dim=176),
    "smoke": dict(dim=128, n_layers=2, n_heads=4, ffn_dim=352),
    "100m": dict(dim=768, n_layers=12, n_heads=12, ffn_dim=2048),
}
LINEAR_SHAPES = {"q": "dd", "k": "dd", "v": "dd", "o": "dd", "gate": "fd", "up": "fd", "down": "df"}


def float_init(vocab, dim, n_layers, n_heads, ffn_dim, seed=0):
    """The float export format of phase0/check_forward.py (what intref.quantize_model reads),
    drawn with phase0.model's init distribution; BitLinears are already latent-free trits."""
    rng = np.random.default_rng(seed)
    out_std = 0.02 / math.sqrt(2 * n_layers)
    z = {"n_layers": n_layers, "n_heads": n_heads,
         "embed.weight": rng.standard_normal((vocab, dim)) * EMBED_STD,
         "norm.weight": np.ones(dim)}
    size = {"d": dim, "f": ffn_dim}
    for i in range(n_layers):
        for k, name in R.LAYER_NORMS.items():
            z[f"layers.{i}.{name}.weight"] = np.ones(ffn_dim if k == "mlp_subln" else dim)
        for k, name in R.LAYER_LINEARS.items():
            o, n = (size[c] for c in LINEAR_SHAPES[k])
            w = rng.standard_normal((o, n)) * (out_std if k in ("o", "down") else 0.02)
            scale = max(float(np.abs(w).mean()), EPS)
            z[f"layers.{i}.{name}.codes"] = np.clip(np.round(w / scale), -1, 1).astype(np.int8)
            z[f"layers.{i}.{name}.scale"] = scale
    return z


def init_model(vocab, dim, n_layers, n_heads, ffn_dim, seed=0):
    """Integer model dict (the load_imodel format: intref.quantize_model's keys)."""
    if dim % n_heads or (dim // n_heads) % 2:
        raise ValueError("heads must split the width into even head dims")
    return R.quantize_model(float_init(vocab, dim, n_layers, n_heads, ffn_dim, seed))


def save(path, m):
    np.savez(path, **m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--dim", type=int)
    p.add_argument("--layers", type=int)
    p.add_argument("--heads", type=int)
    p.add_argument("--ffn", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = dict(PRESETS[a.preset]) if a.preset else {}
    for k, v in (("dim", a.dim), ("n_layers", a.layers), ("n_heads", a.heads), ("ffn_dim", a.ffn)):
        if v is not None:
            cfg[k] = v
    m = init_model(a.vocab, cfg["dim"], cfg["n_layers"], cfg["n_heads"], cfg["ffn_dim"], a.seed)
    save(a.out, m)
    n = sum(v.size for k, v in m.items() if k.endswith((".codes", "embed.q", "norm")) or "_norm" in k or "subln" in k)
    print(f"{a.out}: vocab {a.vocab}, {cfg}, {n / 1e6:.2f}M parameters")


if __name__ == "__main__":
    main()
