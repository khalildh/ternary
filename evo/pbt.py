"""Evolution as the outer loop: population-based training (PBT, Jaderberg et al. 2017) of the latent-free
trit optimizer's hyperparameters, against the honest baselines at the same compute.

Every member is a latent-free trainer of the all-trit MLP of evo/ternary_evo.py (trits + one accumulator per
weight, backprop), with its own peak rate gamma and flip threshold tau. All members get S steps; the rate
follows gamma * cosine(t / S) whatever gamma is at the moment.

  default    one member, the repo's setting (gamma 0.01, tau 0.05), S steps           compute 1
  long       one member, the default setting, N * S steps (spend the compute on time) compute N
  random     N members, (gamma, tau) log-uniform, S steps each; keep the best on      compute N
             the selection split
  pbt        the same N members; every S / R steps, the bottom quarter (by selection   compute N
             accuracy) copy the trits, accumulators and settings of a random top-
             quarter member, then multiply gamma and tau by 0.8 or 1.25 each

Selection uses validation images 55,000-57,499; the result is test accuracy of the selected member
(--split test) or accuracy on validation images 57,500-59,999 (--split val, for tuning).

    OMP_NUM_THREADS=1 uv run python evo/pbt.py --mode pbt --dataset fashion --seed 0 --split test
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ternary.paths import RUNS  # noqa: E402
from evo.ternary_evo import LF, accuracy, cosine, forward_backward, init_trits, load_mnist  # noqa: E402

GAMMA_RANGE = (1e-3, 1e-1)
TAU_RANGE = (0.01, 0.3)


class Member:
    def __init__(self, rng, H, gamma, tau):
        self.T = [init_trits(rng, (784, H)), init_trits(rng, (H, 10))]
        self.opt = [LF(t.shape, gamma, tau) for t in self.T]
        self.gamma, self.tau = gamma, tau
        self.history = [(0, gamma, tau)]

    def set_tau(self, tau):
        self.tau = tau
        for o in self.opt:
            o.tau = tau

    def copy_from(self, other, t):
        self.T = [w.copy() for w in other.T]
        for mine, theirs in zip(self.opt, other.opt):
            mine.a, mine.g2, mine.t = theirs.a.copy(), theirs.g2, theirs.t
        self.gamma = other.gamma
        self.set_tau(other.tau)
        self.history.append((t, "copy", other.gamma, other.tau))

    def train(self, rng, x, y, steps, t0, S, batch):
        for k in range(steps):
            i = rng.integers(0, len(x), batch)
            _, g1, g2 = forward_backward(x[i], y[i], *(w.astype(np.float32) for w in self.T))
            gam = cosine(self.gamma, (t0 + k) / S)
            for j, g in enumerate((g1, g2)):
                self.T[j], _ = self.opt[j].step(self.T[j], g, gam)

    def acc(self, x, y):
        return accuracy(x, y, *(w.astype(np.float32) for w in self.T))


def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["default", "long", "random", "pbt"], required=True)
    ap.add_argument("--dataset", choices=["mnist", "fashion"], default="fashion")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=10000, help="S, steps per member")
    ap.add_argument("--pop", type=int, default=8, help="N")
    ap.add_argument("--rounds", type=int, default=15, help="R, exploit / explore rounds")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist(args.dataset)
    xsel, ysel = xva[:2500], yva[:2500]
    xfin, yfin = (xte, yte) if args.split == "test" else (xva[2500:], yva[2500:])
    N, S, R, H = args.pop, args.steps, args.rounds, args.hidden
    t_start = time.time()
    trace = []

    if args.mode in ("default", "long"):
        steps = S if args.mode == "default" else N * S
        m = Member(rng, H, 0.01, 0.05)
        chunk = steps // R
        for r in range(R):
            m.train(rng, xtr, ytr, chunk, r * chunk, steps, args.batch)
            trace.append(dict(round=r, sel=m.acc(xsel, ysel)))
        members, best = [m], 0
    else:
        members = [Member(rng, H, log_uniform(rng, *GAMMA_RANGE), log_uniform(rng, *TAU_RANGE)) for _ in range(N)]
        chunk = S // R
        for r in range(R):
            for m in members:
                m.train(rng, xtr, ytr, chunk, r * chunk, S, args.batch)
            sel = np.array([m.acc(xsel, ysel) for m in members])
            trace.append(dict(round=r, sel=sel.tolist(), gamma=[m.gamma for m in members],
                              tau=[m.tau for m in members]))
            print(f"round {r:2d}  sel best {sel.max():.4f} mean {sel.mean():.4f}  "
                  + " ".join(f"{m.gamma:.3g}/{m.tau:.3g}" for m in members), flush=True)
            if args.mode == "pbt" and r < R - 1:
                order = np.argsort(sel, kind="stable")
                q = max(1, N // 4)
                for lo in order[:q]:
                    hi = int(order[-q:][rng.integers(0, q)])
                    members[lo].copy_from(members[hi], (r + 1) * chunk)
                    members[lo].gamma = float(np.clip(members[lo].gamma * rng.choice([0.8, 1.25]), *GAMMA_RANGE))
                    members[lo].set_tau(float(np.clip(members[lo].tau * rng.choice([0.8, 1.25]), *TAU_RANGE)))
        best = int(np.argmax([m.acc(xsel, ysel) for m in members]))
    final = members[best].acc(xfin, yfin)
    res = dict(mode=args.mode, dataset=args.dataset, seed=args.seed, split=args.split, final=final,
               gamma=members[best].gamma, tau=members[best].tau, history=members[best].history,
               steps_per_member=S, pop=N, rounds=R, seconds=round(time.time() - t_start, 1), trace=trace)
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    name = f"pbt_{args.mode}{args.tag}_{args.dataset}_{args.split}_s{args.seed}.json"
    with open(os.path.join(RUNS, "evo", name), "w") as f:
        json.dump(res, f, default=str)
    print(f"FINAL {args.mode}{args.tag} {args.split}={final:.4f} gamma={members[best].gamma:.3g} "
          f"tau={members[best].tau:.3g} {res['seconds']}s -> {name}")


if __name__ == "__main__":
    main()
