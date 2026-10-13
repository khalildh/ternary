"""One-step comparison of the integer hybrid trainer (tern/intref_hybrid.py) with float autodiff (MLX).

Both see the same model: the integer parameters (from a float checkpoint, quantized), dequantized for MLX. On one
batch of TinyStories windows, per parameter tensor: cosine similarity of the gradient the integer rule receives
(sum loss, Q20 / Q24) with MLX's (mean loss x N), the norm ratio, sign agreement on the larger half, and the
integer step's saturation counts; the losses. Averaging over several error seeds (--seeds) separates the error
quantizers' unbiased noise from bias.

    uv run python -m triadic.hybrid_int_compare runs/hybrid-tern-init-d192 [--params P.npy] [--batch 4] [--seeds 1]
"""

import argparse
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tern import intref_hybrid as IH
from triadic import hybrid_ref as HR
from triadic import train_memory as tm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="a directory with cfg.npy (and params.npy unless --params)")
    ap.add_argument("--params", default=None, help="float flat params (default DIR/params.npy)")
    ap.add_argument("--int-state", default=None, help="an integer checkpoint dir (step_NNNNN) instead of --params")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--data-seed", type=int, default=1)
    a = ap.parse_args()
    c = HR.load_cfg(a.dir)
    c["B"] = a.batch
    cfg = IH.Cfg(c["V"], c["D"], c["NL"], c["H"], c["F"], c["KVQ"], c["B"], c["T"])
    if a.int_state:
        par = {k: np.load(os.path.join(a.int_state, k + ".npy")).astype(np.int64)
               for k in [n for n, _, _ in IH.mat_names(cfg)] + [n + ".e" for n, _, _ in IH.mat_names(cfg)]
               + IH.gain_names(cfg)}
    else:
        par = IH.from_float(cfg, np.load(a.params or os.path.join(a.dir, "params.npy")))
    flat = IH.to_float(cfg, par)

    tr = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(a.data_seed)
    st = rng.integers(0, len(tr) - cfg.T - 1, size=cfg.B)
    w = np.stack([np.asarray(tr[s:s + cfg.T + 1], dtype=np.int64) for s in st])
    tok, tgt = w[:, :-1].reshape(-1), w[:, 1:].reshape(-1)

    # MLX: the mean-loss gradient of the dequantized model
    m = HR.with_params(c, flat)
    loss, g = nn.value_and_grad(m, tm.loss_fn)(m, mx.array(w[:, :-1]), mx.array(w[:, 1:]))
    gflat = HR.flatten(c, g) * cfg.N
    print(f"MLX loss {loss.item():.6f}")

    # integer: the rule's gradients, averaged over error seeds
    acc = None
    for sd in range(a.seeds):
        T = IH.Trainer(cfg, par, seed=sd)
        IH.B.sat_count()
        IH.SAT["fwd"] = 0
        IH.SAT_G["n"] = 0
        f = T.forward(tok, tgt)
        G = T.backward(f, tok, 1)
        if sd == 0:
            print(f"integer loss {f['loss'].sum() / cfg.N / 65536:.6f}  saturations: activation gradients "
                  f"{IH.B.sat_count()}, forward {IH.SAT['fwd']}, weight gradients {IH.SAT_G['n']}")
        acc = {k: v.astype(np.float64) for k, v in G.items()} if acc is None else {k: acc[k] + G[k] for k in G}
    G = {k: v / a.seeds for k, v in acc.items()}

    # float gradients in the integer layout and units
    o = 0
    ref = {}
    D, F, V = cfg.D, cfg.F, cfg.V

    def take(n):
        nonlocal o
        r = gflat[o:o + n]
        o += n
        return r

    ref["E"] = take(V * D).reshape(V, D)
    for l in range(cfg.NL):
        ref[f"{l}.ga"] = take(D)
        ref[f"{l}.qkv"] = take(3 * D * D).reshape(3 * D, D)
        ref[f"{l}.o"] = take(D * D).reshape(D, D)
        ref[f"{l}.gm"] = take(D)
        ref[f"{l}.xy"] = take(2 * F * D).reshape(2 * F, D)
        ref[f"{l}.C"] = take(F * F * D).reshape(F * F, D).T
    ref["gf"] = take(D)
    print(f"{'tensor':10s} {'cos':>8s} {'norm ratio':>10s} {'sign':>6s}")
    for k in [n for n, _, _ in IH.mat_names(cfg)] + IH.gain_names(cfg):
        unit = 2.0 ** (IH.F_GW if k in dict((n, 0) for n, _, _ in IH.mat_names(cfg)) else IH.F_GG)
        x = G[k].reshape(-1) / unit
        y = ref[k].reshape(-1)
        cos = float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30))
        big = np.abs(y) >= np.median(np.abs(y))
        sign = float(np.mean(np.sign(x[big]) == np.sign(y[big])))
        print(f"{k:10s} {cos:8.5f} {np.linalg.norm(x) / max(np.linalg.norm(y), 1e-30):10.4f} {sign:6.3f}")


if __name__ == "__main__":
    main()
