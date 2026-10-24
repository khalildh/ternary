"""How well do es-shard's votes point along each expert's gradient, with independent vs summed losses?

SOMA (arXiv:2609.37899, eq. 4) predicts that on a separable objective, ranking each expert's steps by its own
loss instead of the sum removes the other N - 1 experts' perturbation noise from its estimate. Here: fix a
partly trained es-shard net, one batch and one block of probed units, and draw many generations' votes
(only the perturbations change). Each expert's vote is compared with minus the backprop gradient of its own
cross-entropy (the continuous relaxation of the trits; for the sum loss this is the same gradient, since the
objective is separable). Reported: mean cosine of single-generation votes with the gradient, and the cosine
of the votes' mean (whether averaging removes the gap: noise, not bias).

    OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-shard --experts 8 --units 2 --seconds 15 \
        --save runs/evo/shard_mid.npz
    OMP_NUM_THREADS=1 uv run python evo/shard_variance.py --init runs/evo/shard_mid.npz --experts 8 --units 2
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ternary_evo as te  # noqa: E402


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--units", type=int, default=2)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = te.load_mnist()
    ck = np.load(a.init)
    rng = np.random.default_rng(a.seed)
    xtr, ytr = data[0]
    i = rng.integers(0, len(xtr), 256)
    x, y = xtr[i], ytr[i]
    out = {}
    for loss in ("indep", "sum"):
        args = argparse.Namespace(seed=a.seed, hidden=ck["w1"].shape[1], experts=a.experts, units=a.units,
                                  pop=64, q=0.03, loss=loss)
        run = te.ESShard(args, data)
        run.T = [ck["w1"].astype(np.int8), ck["w2"].astype(np.int8)]
        run.rng = np.random.default_rng(a.seed + 1)   # same block, same perturbation draws for both losses
        cols = run.units(a.units)
        N, He, u = run.N, run.He, a.units
        grads = []
        for e in range(N):
            sl = slice(e * He, (e + 1) * He)
            _, g1, g2 = te.forward_backward(x, y, run.T[0][:, sl].astype(np.float32), run.T[1][sl].astype(np.float32))
            c = cols[e * u:(e + 1) * u] - e * He
            grads.append(-np.concatenate([g1[:, c].ravel(), g2[c].ravel()]))
        single, total = np.zeros(N), [0.0] * N
        for _ in range(a.draws):
            v1, v2 = run.votes(x, y, cols)
            for e in range(N):
                v = np.concatenate([v1[:, e * u:(e + 1) * u].ravel(), v2[e * u:(e + 1) * u].ravel()])
                single[e] += cos(v, grads[e]) / a.draws
                total[e] = total[e] + v
        mean_cos = np.mean([cos(t, g) for t, g in zip(total, grads)])
        out[loss] = (single.mean(), mean_cos)
        print(f"{loss:6s} single-generation cos(vote, -grad) = {single.mean():.4f} (per expert "
              f"{np.round(single, 3).tolist()});  cos of the {a.draws}-draw mean = {mean_cos:.4f}", flush=True)
    si, ss = out["indep"][0], out["sum"][0]
    print(f"cos^2 ratio indep / sum = {(si / ss) ** 2:.2f} (N = {a.experts}; SOMA's small-step noise ratio ~ N)")


if __name__ == "__main__":
    main()
