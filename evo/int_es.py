"""Integer-only trit-ES: the numpy reference of examples/evo_trit_es.tern (same bits).

No floats anywhere, no backward pass. The network is x (int8 pixels >> 1) -> trits W1 -> centered ReLU
-> trits W2 -> 10 int64 logits. One generation:

    batch      b = rand32([B], seed + 2, g) mod N
    noise      member j < P/2: d1_j = 2 lt(r, A/2) - lt(r, A), r = rand32(W1's shape, seed, 2 + g P/2 + j)
               (each trit proposes a step of +-1 with probability A / 2^32); d2_j likewise with seed + 1.
               member j + P/2 takes the opposite steps (antithetic); a child is cast(W +- d, trit), i.e. clipped
    forward    p = x @ C1 (int64); h = max(H p - rowsum(p), 0); z = h @ C2
    fitness    pairwise wins: sum over the batch and the 9 wrong classes of 2 [z_y > z_c] + [z_y == z_c]
    ranks      members sorted by fitness (ties: lower index first); weight w = 2 rank - (P - 1)
    vote       v = sum_j w_j (C_j - W)          (int64; how much each trit's move helped)
    update     a = clamp(a - rshr(a, D) + v, -2 TAU, 2 TAU)           (int16 accumulator)
               W = cast(W + gt(a, TAU) - lt(a, -TAU), trit); a = 0 where a trit moved

Block mode (--units U > 0): only hidden units u0 .. u0 + U - 1 (u0 = g U mod H) are probed; noise is drawn
over their (784, U) and (U, 10) trits only, children recompute those U columns of the shared x @ W1, and only
their accumulators move. About 6 times more generations per second, +8.8 points in 3 minutes.

Shard mode (--experts E > 1 with --units U; SOMA, arXiv:2609.37899): the H units form E experts of He = H / E
units. Expert e is the monolith on its units: h_e = max(He p_e - rowsum(p_e), 0), z_e = h_e @ W2_e; the net's
logits are z = sum_e z_e. Each generation probes units u0 .. u0 + U - 1 of every expert (u0 = g U mod He), from one
noise draw over the (784, E U) and (E U, 10) block (expert-major columns). --loss picks the fitness that ranks
expert e's steps: indep (0) its own pairwise wins, sum (1) the sum of all experts' wins, ens (2) the wins of z.
E = 1 is block mode, bit for bit.

    uv run python evo/int_es.py export --n 10000 --nt 2000          # data/evo/*.npy for tern (--data DIR)
    uv run python evo/int_es.py run --gens 30 --out runs/evo/int_ref # reference trits + trace
    uv run python evo/int_es.py full --seconds 180 --seed 0          # the same algorithm on all of MNIST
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
from tern.intref_bwd import prng_key, rnd32  # noqa: E402  (the PRNG of tern's rand32)
from evo.ternary_evo import add_sparse, load_mnist  # noqa: E402

DATA = os.path.join(ROOT, "data", "evo")
A0 = 2863311531  # 2/3 * 2^32: init density of nonzero trits


def rand32(shape, seed, ctr):
    return rnd32(np.arange(int(np.prod(shape)), dtype=np.uint64), prng_key(seed, ctr)).reshape(shape)


def steps(r, a):
    return (2 * (r < a // 2) - (r < a)).astype(np.int64)


def rshr(v, s):
    return (v + (1 << (s - 1))) >> s


class IntES:
    def __init__(self, x, y, H=64, P=16, B=64, A=1 << 26, TAU=64, D=3, seed=1, U=0, E=1, LOSS=0):
        self.x, self.y = x.astype(np.int64), y.astype(np.int64)
        self.H, self.P, self.B, self.A, self.TAU, self.D, self.seed = H, P, B, A, TAU, D, seed
        self.U = U   # block mode: > 0 probes only hidden units u0 .. u0 + U - 1, u0 = g U mod H
        assert U == 0 or H % U == 0
        self.E, self.He, self.LOSS = E, H // E, LOSS   # shard mode: E experts of He units (E = 1: the monolith)
        assert H % E == 0 and (E == 1 or (U > 0 and self.He % U == 0))
        self.W1 = steps(rand32((784, H), seed, 0), A0)
        self.W2 = steps(rand32((H, 10), seed + 1, 0), A0)
        self.a1 = np.zeros((784, H), np.int64)
        self.a2 = np.zeros((H, 10), np.int64)
        self.g = 0

    def logits(self, x, W1, W2):
        return self.head(x @ W1, W2)

    def head(self, p, W2):
        return self.expert_logits(p, W2).sum(1)

    def expert_logits(self, p, W2):
        """p (B, H) -> (B, E, 10): each expert's centered ReLU over its own He units, then its rows of W2."""
        E, He = self.E, self.He
        pe = p.reshape(len(p), E, He)
        h = np.maximum(He * pe - pe.sum(-1, keepdims=True), 0)
        return np.einsum("beh,eho->beo", h, W2.reshape(E, He, 10))

    def fitnesses(self, p, W2, y):
        """Per-expert fitness (E,) that ranks each expert's steps, and the member's score (the trace's best)."""
        z = self.expert_logits(p, W2)
        if self.LOSS == 2:
            f = self.fitness(z.sum(1), y)
            return np.full(self.E, f), f
        fe = np.array([self.fitness(z[:, e], y) for e in range(self.E)], np.int64)
        return (fe if self.LOSS == 0 else np.full(self.E, fe.sum())), int(fe.sum())

    def fitness(self, z, y):
        zy = np.take_along_axis(z, y[:, None], 1)
        return int((2 * (zy > z) + (zy == z)).sum()) - len(y)

    def step(self, fast=False):
        P, half, g = self.P, self.P // 2, self.g
        b = rand32((self.B,), self.seed + 2, g) % len(self.x)
        x, y = self.x[b], self.y[b]
        if self.U:
            return self.block_step(x, y)
        d1 = [steps(rand32(self.W1.shape, self.seed, 2 + g * half + j), self.A) for j in range(half)]
        d2 = [steps(rand32(self.W2.shape, self.seed + 1, 2 + g * half + j), self.A) for j in range(half)]
        C1 = [np.clip(self.W1 + d, -1, 1) for d in d1] + [np.clip(self.W1 - d, -1, 1) for d in d1]
        C2 = [np.clip(self.W2 + d, -1, 1) for d in d2] + [np.clip(self.W2 - d, -1, 1) for d in d2]
        if fast:  # same integers: x @ W1 once (exact in float64), then each child's few changed trits
            xf = x.astype(np.float64)
            base = xf @ self.W1.astype(np.float64)
            fit = []
            for c1, c2 in zip(C1, C2):
                p = base.copy()
                ch = (c1 - self.W1).reshape(-1)
                nz = np.flatnonzero(ch)
                add_sparse(p, xf, nz, ch[nz], self.H)
                fit.append(self.fitness(self.head(np.rint(p).astype(np.int64), c2), y))
        else:
            fit = [self.fitness(self.logits(x, c1, c2), y) for c1, c2 in zip(C1, C2)]
        rank = np.empty(P, np.int64)
        rank[np.argsort(fit, kind="stable")] = np.arange(P)
        w = 2 * rank - (P - 1)
        v1 = sum(int(w[j]) * (C1[j] - self.W1) for j in range(P))
        v2 = sum(int(w[j]) * (C2[j] - self.W2) for j in range(P))
        flips = 0
        for W, a, v in ((self.W1, self.a1, v1), (self.W2, self.a2, v2)):
            a[:] = np.clip(a - rshr(a, self.D) + v, -2 * self.TAU, 2 * self.TAU)
            new = np.clip(W + (a > self.TAU) - (a < -self.TAU), -1, 1)
            moved = new != W
            a[moved] = 0
            flips += int(moved.sum())
            W[:] = new
        self.g += 1
        return max(fit), flips

    def block_step(self, x, y):
        """Block (neuron-wise) generation: only units u0 .. u0 + U - 1 (of every expert) are probed, every member
        steps each of their trits with probability A / 2^32, and only their accumulators move (no decay elsewhere)."""
        P, half, g, U, E, He = self.P, self.P // 2, self.g, self.U, self.E, self.He
        u0 = (g * U) % He
        cols = np.concatenate([e * He + u0 + np.arange(U) for e in range(E)])
        B1, B2 = self.W1[:, cols], self.W2[cols, :]
        d1 = [steps(rand32((784, E * U), self.seed, 2 + g * half + j), self.A) for j in range(half)]
        d2 = [steps(rand32((E * U, 10), self.seed + 1, 2 + g * half + j), self.A) for j in range(half)]
        C1 = [np.clip(B1 + d, -1, 1) for d in d1] + [np.clip(B1 - d, -1, 1) for d in d1]
        C2 = [np.clip(B2 + d, -1, 1) for d in d2] + [np.clip(B2 - d, -1, 1) for d in d2]
        xf = x.astype(np.float64)
        base = np.rint(xf @ self.W1.astype(np.float64)).astype(np.int64)    # exact: |p| < 2^53
        fit, score = [], []
        for c1, c2 in zip(C1, C2):
            p = base.copy()
            p[:, cols] = np.rint(xf @ c1.astype(np.float64)).astype(np.int64)
            w2 = self.W2.copy()
            w2[cols, :] = c2
            f, s = self.fitnesses(p, w2, y)
            fit.append(f)
            score.append(s)
        fit = np.array(fit)                                       # (P, E)
        w = np.empty((P, E), np.int64)
        for e in range(E):                                        # each expert's own centered ranks
            rank = np.empty(P, np.int64)
            rank[np.argsort(fit[:, e], kind="stable")] = np.arange(P)
            w[:, e] = 2 * rank - (P - 1)
        wc = np.repeat(w, U, 1)                                   # (P, E U): the weight of each probed column
        v1 = sum(wc[j][None, :] * (C1[j] - B1) for j in range(P))
        v2 = sum(wc[j][:, None] * (C2[j] - B2) for j in range(P))
        flips = 0
        for W, a, v, sl in ((self.W1, self.a1, v1, (slice(None), cols)), (self.W2, self.a2, v2, (cols, slice(None)))):
            ab = np.clip(a[sl] - rshr(a[sl], self.D) + v, -2 * self.TAU, 2 * self.TAU)
            old = W[sl]
            new = np.clip(old + (ab > self.TAU) - (ab < -self.TAU), -1, 1)
            moved = new != old
            ab[moved] = 0
            flips += int(moved.sum())
            a[sl] = ab
            W[sl] = new
        self.g += 1
        return max(score), flips

    def correct(self, x, y):
        p = np.rint(x.astype(np.float64) @ self.W1.astype(np.float64)).astype(np.int64)  # exact: |p| < 2^53
        return int((self.head(p, self.W2).argmax(-1) == y).sum())


def quantize(x):
    return (np.round(x * 255).astype(np.int64) >> 1).astype(np.int8)  # pixels 0..127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "run", "full"])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--nt", type=int, default=2000)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--a", type=int, default=1 << 26)
    ap.add_argument("--tau", type=int, default=64)
    ap.add_argument("--decay", type=int, default=3)
    ap.add_argument("--units", type=int, default=0, help="block mode: hidden units probed per generation (per expert)")
    ap.add_argument("--experts", type=int, default=1, help="shard mode: experts (needs --units)")
    ap.add_argument("--loss", choices=["indep", "sum", "ens"], default="indep", help="shard mode: what ranks an expert")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--split", choices=["test", "val"], default="test", help="export: the scored set (xte / yte)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(RUNS, "evo", "int_ref"))
    args = ap.parse_args()
    if args.cmd == "export":
        (xtr, ytr), (xva, yva), (xte, yte) = load_mnist()
        if args.split == "val":   # the validation images (training images 55,000-59,999) as the scored set
            xte, yte = xva, yva
        os.makedirs(args.data, exist_ok=True)
        np.save(os.path.join(args.data, "xtr.npy"), quantize(xtr[:args.n]))
        np.save(os.path.join(args.data, "ytr.npy"), ytr[:args.n].astype(np.int64))
        np.save(os.path.join(args.data, "xte.npy"), quantize(xte[:args.nt]))
        np.save(os.path.join(args.data, "yte.npy"), yte[:args.nt].astype(np.int64))
        print(f"exported {args.n} train / {args.nt} test to {args.data}")
        return
    kw = dict(H=args.hidden, P=args.pop, B=args.batch, A=args.a, TAU=args.tau, D=args.decay, seed=args.seed, U=args.units,
              E=args.experts, LOSS=["indep", "sum", "ens"].index(args.loss))
    if args.cmd == "run":  # the tern program's exact setting: exported subset, fixed generations
        x, y = np.load(os.path.join(args.data, "xtr.npy")), np.load(os.path.join(args.data, "ytr.npy"))
        xt, yt = np.load(os.path.join(args.data, "xte.npy")), np.load(os.path.join(args.data, "yte.npy"))
        es = IntES(x, y, **kw)
        for g in range(args.gens):
            best, flips = es.step()
            print(f"gen {g} best {best} flips {flips}")
        print(f"test {es.correct(xt, yt)} / {len(yt)}")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.save(args.out + "_w1.npy", es.W1.astype(np.int8))
        np.save(args.out + "_w2.npy", es.W2.astype(np.int8))
        return
    (xtr, ytr), _, (xte, yte) = load_mnist()
    # full: wall-clock run on all 55k training images, test accuracy on the 10k test set
    es = IntES(quantize(xtr), ytr, **kw)
    xq = quantize(xte)
    t0, curve = time.time(), []
    while time.time() - t0 < args.seconds:
        if es.g % 50 == 0:
            curve.append(dict(t=round(time.time() - t0, 1), gen=es.g, test=es.correct(xq, yte) / len(yte)))
            print(curve[-1], flush=True)
        es.step(fast=True)
    final = es.correct(xq, yte) / len(yte)
    res = dict(method="int-es", seed=args.seed, seconds=args.seconds, gens=es.g, final=final, curve=curve,
               settings=kw, fwd=es.g * args.pop * args.batch)
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    with open(os.path.join(RUNS, "evo", f"int-es{args.tag}_test_s{args.seed}.json"), "w") as f:
        json.dump(res, f)
    print(f"FINAL int-es test={final:.4f} gens={es.g}")


if __name__ == "__main__":
    main()
