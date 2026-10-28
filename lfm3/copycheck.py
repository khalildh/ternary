"""The copy probe inside the trained length, the control for lfm3/lm.py's long one: on a trained checkpoint (--ckpt),
windows of --seq tokens of held-out text with a passage of --L tokens repeated d tokens later (as training's
--copy-frac windows), the loss on the repeat's tokens 2..L against the first copy's. If the repeat is not much easier
here, the long probe says nothing about length.
usage: python -m lfm3.copycheck CKPT [lm.py's model options, as trained]
"""

import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from lfm3 import lm


def main():
    ck = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    import argparse
    ap = argparse.ArgumentParser()
    for k, d in (("--layers", ""), ("--data", "data/lfm3_books"), ("--grope", "full"), ("--seq", 256),
                 ("--window", 64), ("--sinks", 0), ("--conv-k", 7), ("--dim", 128), ("--heads", 4),
                 ("--gtheta", 10000.0), ("--stheta", 10000.0), ("--L", 32), ("--n", 64)):
        ap.add_argument(k, type=type(d), default=d)
    for k in ("--gate", "--qknorm", "--sandwich", "--random"):
        ap.add_argument(k, action="store_true")
    a, _ = ap.parse_known_args()
    a.kinds = a.layers.split(",")
    with open(ck, "rb") as f:
        params, _ = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    valid = np.fromfile(f"{a.data}/valid.bin", np.uint16).astype(np.int32)
    T, L = a.seq, a.L
    nll = jax.jit(lambda t: lm.token_nll(params, t, a, lm.layer_freqs(a), 1 << 30, 1.0))
    rng = np.random.default_rng(5)
    for d in sorted({8, 32, 64, T // 2, T - 2 * L - 2}):
        tok = np.stack([valid[s:s + T + 1] for s in rng.integers(0, len(valid) - T - 1, a.n)])
        p1 = 1
        for b in range(a.n):
            seg = rng.integers(1, 4096, L) if a.random else valid[(j := rng.integers(0, len(valid) - L)):j + L]
            tok[b, p1:p1 + L] = seg
            tok[b, p1 + L + d:p1 + 2 * L + d] = seg
        l = np.asarray(nll(jnp.asarray(tok)))
        first = l[:, p1:p1 + L - 1].mean()
        rep = l[:, p1 + L + d:p1 + 2 * L + d - 1].mean()
        print(f"d {d}: first {first:.2f} -> repeat {rep:.2f}", flush=True)


if __name__ == "__main__":
    main()
