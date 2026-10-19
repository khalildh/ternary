"""All-trit, integer-only stagewise readout credit: the numpy reference of examples/evo_boost_deep.tern (same bits).

Everything is a trit or an integer: trit weights, trit activations, trit readout heads, an integer loss, the
integer trit update. No floats, no backward pass. The float version is evo/deep.py --method boost
(docs/neuroevolution.md, round 7); this is round 8.

Network: x = pixels >> 1 (0..127) -> L trit layers -> trit W_out -> 10 int64 logits. A layer:

    p = h @ W              (int64)
    c = H p - rowsum(p)    the centered pre-activation, exactly H (p - mean)
    S = rowsum(c^2)        so that y = c / sqrt(S / H) is the standardized pre-activation, y^2 = H c^2 / S
    t = sign(c) [4 H c^2 > S]          the trit activation: |y| > 1/2

Training, one step on a batch of B examples (b = rand32([B], seed + 2, step) mod N). Hidden layer l (0-based)
is read by its own trit head R_l (H, 10), trained alongside and dropped after (the last layer's head is W_out):

    loss       hinge(z) = sum over c != y of max(0, z_c - z_y + M), z = t @ R, M = rshr(rowsum |t|, MSHIFT)
    moves      y +- 1/2 for every unit of every example: the moved trit is, exactly in integers,
               up:   +1 if c > 0,  -1 if H c^2 > S and c < 0,  else 0          (act(y + 1/2))
               down: +1 if H c^2 > S and c > 0,  -1 if c < 0,  else 0          (act(y - 1/2))
               (a move changes one trit, so its head output is z + (t' - t) R[j])
    credit     g[b, j] = hinge(moved up) - hinge(moved down)
    local step through the centering: g_p = H g - rowsum(g); G_l = h_{l-1}^T g_p
    head       g_z[b, c] = hinge(z + e_c) - hinge(z - e_c); G_R = t^T g_z
    update     G >> s (max |G| < 2^30), then the integer latent-free trit update (tern/intref_update.py)

Projecting the row's scale out of the local step too (as evo/deep.py's std_backward does; exact here in wide
integers) was tried and was worse: 92.5% against 94.6% at 3 layers, 60 s, validation. The margin matters more.

--acc 5 keeps the trit update's accumulator at 5 fractional bits (still int8, stochastic rounding to 1/32 of
a level) instead of whole levels (the 2-trit format): the same rule and normalizer otherwise.

--method bp is the baseline on the same network, loss and update: straight-through backprop of the output
hinge (its subgradient at W_out's outputs, then through each layer's centering and trits, with the window
|y| <= 3/2, i.e. 4 H c^2 <= 9 S, and the backpropagated error shifted to stay below 2^20 per layer).

    uv run python evo/boost_deep.py full --layers 3 --seconds 180 --seed 0     # all of MNIST, test accuracy
    uv run python evo/boost_deep.py run --steps 30 --layers 2                  # the tern program's setting
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tern import intref_update as iu  # noqa: E402
from evo.boost import fit30, mm, rshr  # noqa: E402
from evo.int_es import A0, DATA, quantize, rand32, steps  # noqa: E402

LIM = 1 << 62


def pos(v, sq):
    """max(v, 0), squared for the squared hinge."""
    v = np.maximum(v, 0)
    return v * v if sq else v


def hinge(z, zy, m, sq=0):
    """sum over c != y of pos(z_c - z_y + m); z (..., 10), zy and m broadcast to z[..., :1]."""
    return pos(z - zy + m, sq).sum(-1) - pos(m[..., 0], sq)


def eta_at(eta, fq, wd):
    """The rate at training fraction fq (Q16): eta, then a linear decay over the last wd percent to eta / 10."""
    left = (65536 - fq) * 100                              # the fraction left, x 100 (Q16)
    if wd == 0 or left >= wd * 65536:
        return eta
    return max(eta // 10, eta * left // (wd * 65536))


def apply_update_q5(W, st, A5, G, eta, gamma):
    """The integer trit update (tern/intref_update.py: the same rule and normalizer) with its accumulator kept at
    5 fractional bits in int8 (-128 .. 127, about +-4 levels) instead of whole levels: stochastic rounding to
    1/32 of a level. A5: int8, modified in place; returns the flips."""
    if np.abs(G).max(initial=0) >= 1 << 31:
        raise iu.UpdateError("trit_update: gradient must fit int32")
    sumsq = int((G * G).astype(np.uint64).sum(dtype=object)) if G.size else 0
    st.t += 1
    if st.t == 1:
        iu.ema_update(st, sumsq)
    K, S, _ = iu.upd_params(st, eta, gamma)
    delta = iu.sat32((G * K) >> S)
    u = iu.sat32(((A5.astype(np.int64) * (iu.LEVEL_ONE - gamma)) >> 5) + delta)
    d = (u > iu.THRESH).astype(np.int64) - (u < -iu.THRESH)
    t = W.astype(np.int64)
    nt = np.clip(t - d, -1, 1)
    moved = nt != t
    v = np.where(moved, 0, u)
    r = rand32(W.shape, st.seed, st.t).astype(np.int64) >> 21          # 11 random bits
    A5[:] = np.clip((v + r) >> 11, -128, 127)
    W[:] = nt
    if st.t >= 2:
        iu.ema_update(st, sumsq)
    flips = int(moved.sum())
    st.flips += flips
    return flips


class Layer:
    @staticmethod
    def forward(h, W):
        H = W.shape[1]
        p = mm(h, W.astype(np.int64))
        c = H * p - p.sum(-1, keepdims=True)
        assert int(np.abs(c).max(initial=0)) < 1 << 26, "centered pre-activation too large for exact squares"
        S = (c * c).sum(-1, keepdims=True)
        big = 4 * H * c * c > S
        t = np.sign(c) * big
        return c, S, t


class BoostDeep:
    def __init__(self, x, y, L=2, H=64, B=64, ETA=5000, GAMMA=10, MSHIFT=2, seed=1, method="boost", WD=0, SQ=0, ACC=0):
        self.x, self.y = x.astype(np.int64), y.astype(np.int64)
        self.L, self.H, self.B, self.ETA, self.GAMMA, self.MSHIFT, self.seed = L, H, B, ETA, GAMMA, MSHIFT, seed
        self.method, self.WD, self.SQ, self.ACC = method, WD, SQ, ACC
        dims = [784] + [H] * L + [10]
        # matrices: W_0 .. W_{L-1}, W_out, then heads R_0 .. R_{L-2}; matrix k is drawn with seed + 10 k
        shapes = list(zip(dims[:-1], dims[1:])) + [(H, 10)] * (L - 1)
        self.M = [steps(rand32(s, seed + 10 * k, 0), A0).astype(np.int8) for k, s in enumerate(shapes)]
        self.st = [iu.TrainState(r, c, seed + 10 * k + 3) for k, (r, c) in enumerate(shapes)]
        self.A5 = [np.zeros(W.shape, np.int64) for W in self.M]   # ACC = 5: the accumulators at 5 fractional bits
        self.t = 0

    def head(self, l):
        return self.M[self.L] if l == self.L - 1 else self.M[self.L + 1 + l]

    def margin(self, t):
        return rshr(np.abs(t).sum(-1, keepdims=True), self.MSHIFT)

    def logits(self, x):
        h = x
        for l in range(self.L):
            h = Layer.forward(h, self.M[l])[2]
        return mm(h, self.M[self.L].astype(np.int64))

    def head_credit(self, z, y, m):
        """(B, 10): the hinge's change with each head output moved by +1 minus by -1."""
        rows = np.arange(len(y))
        gz = np.zeros(z.shape, np.int64)
        for k in range(10):
            for s in (1, -1):
                zk = z.copy()
                zk[:, k] += s
                gz[:, k] += s * hinge(zk, zk[rows, y][:, None], m, self.SQ)
        return gz

    def unit_credit(self, c, S, t, R, y, m, z):
        """(B, H): the hinge's change with each unit's standardized pre-activation moved by +1/2 minus by -1/2."""
        B, H, rows = len(y), self.H, np.arange(len(y))
        zy = z[rows, y][:, None]
        far = H * c * c > S
        up = (c > 0).astype(np.int64) - (far & (c < 0))
        dn = (far & (c > 0)).astype(np.int64) - (c < 0)
        ry = R[:, y].T                                         # (B, H): R[j, y_b]
        g = np.zeros((B, H), np.int64)
        for s, mv in ((1, up), (-1, dn)):
            d = mv - t                                         # (B, H) trit change
            zyd = zy + d * ry
            Lm = np.zeros((B, H), np.int64)
            for k in range(10):
                Lm += pos(z[:, k:k + 1] + d * R[:, k] - zyd + m, self.SQ)
            g += s * (Lm - pos(m, self.SQ))
        return g

    def step(self, fq=0):
        """One step at training fraction fq (Q16: 0 .. 65536, for the rate schedule)."""
        b = rand32((self.B,), self.seed + 2, self.t) % len(self.x)
        x, y = self.x[b], self.y[b]
        H, rows = self.H, np.arange(len(y))
        G = [np.zeros(W.shape, np.int64) for W in self.M]
        loss = 0
        hs, cs = [x], []
        for l in range(self.L):
            c, S, t = Layer.forward(hs[-1], self.M[l])
            cs.append((c, S))
            if self.method == "boost":   # every layer against its own head
                R = self.head(l).astype(np.int64)
                z = mm(t, R)
                m = self.margin(t)
                loss += int(hinge(z, z[rows, y][:, None], m, self.SQ).sum())
                g = self.unit_credit(c, S, t, R, y, m, z)
                G[l] = fit30(mm(hs[-1].T, H * g - g.sum(-1, keepdims=True)))   # the centering's local step
                k = self.L if l == self.L - 1 else self.L + 1 + l
                G[k] = fit30(mm(t.T, self.head_credit(z, y, m)))
            hs.append(t)
        if self.method == "bp":   # straight-through backprop of the output hinge (the baseline)
            W_out = self.M[self.L].astype(np.int64)
            z = mm(hs[-1], W_out)
            m = self.margin(hs[-1])
            loss = int(hinge(z, z[rows, y][:, None], m, self.SQ).sum())
            v = np.maximum(z - z[rows, y][:, None] + m, 0)
            act = 2 * v if self.SQ else (v > 0).astype(np.int64)   # the subgradient of each term
            act[rows, y] = 0
            gz = act
            gz[rows, y] = -act.sum(-1)
            G[self.L] = fit30(mm(hs[-1].T, gz))
            dt = mm(gz, W_out.T)
            for l in range(self.L - 1, -1, -1):
                c, S = cs[l]
                gc = dt * (4 * H * c * c <= 9 * S)             # the straight-through window |y| <= 3/2
                gp = H * gc - gc.sum(-1, keepdims=True)
                G[l] = fit30(mm(hs[l].T, gp))
                if l:
                    dt = fit30(mm(gp, self.M[l].astype(np.int64).T), 20)
        eta = eta_at(self.ETA, fq, self.WD)
        flips = 0
        for k, (W, st, g) in enumerate(zip(self.M, self.st, G)):
            if self.method == "bp" and k > self.L:
                continue                                       # the heads are not used
            if self.ACC == 5:
                flips += apply_update_q5(W, st, self.A5[k], g, eta, self.GAMMA)
            else:
                flips += iu.apply_update(W, st, g, eta, self.GAMMA)
        self.t += 1
        return loss, flips

    def correct(self, x, y):
        return int((self.logits(x.astype(np.int64)).argmax(-1) == y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "full"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eta", type=int, default=5000)
    ap.add_argument("--gamma", type=int, default=10)
    ap.add_argument("--mshift", type=int, default=2)
    ap.add_argument("--method", choices=["boost", "bp"], default="boost")
    ap.add_argument("--wd", type=int, default=0, help="rate warmdown: linear decay over the last wd percent")
    ap.add_argument("--sq", type=int, default=0, help="1: the squared hinge")
    ap.add_argument("--acc", type=int, choices=[0, 5], default=0,
                    help="5: the trit update's accumulator at 5 fractional bits (int8) instead of whole levels")
    ap.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    ap.add_argument("--val", action="store_true", help="score on validation images 55,000-59,999 (tuning)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "evo", "boost_deep_ref"))
    args = ap.parse_args()
    kw = dict(L=args.layers, H=args.hidden, B=args.batch, ETA=args.eta, GAMMA=args.gamma, MSHIFT=args.mshift,
              seed=args.seed, method=args.method, WD=args.wd, SQ=args.sq, ACC=args.acc)
    if args.cmd == "run":
        x, y = np.load(os.path.join(args.data, "xtr.npy")), np.load(os.path.join(args.data, "ytr.npy"))
        xt, yt = np.load(os.path.join(args.data, "xte.npy")), np.load(os.path.join(args.data, "yte.npy"))
        bo = BoostDeep(x, y, **kw)
        for t in range(args.steps):
            loss, flips = bo.step(t * 65536 // args.steps)
            print(f"step {t} loss {loss} flips {flips}")
        print(f"test {bo.correct(xt, yt)} / {len(yt)}")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        for k, W in enumerate(bo.M):
            np.save(f"{args.out}_m{k}.npy", W)
        return
    from evo.ternary_evo import load_mnist
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist(args.dataset)
    xe, ye = (xva, yva) if args.val else (xte, yte)
    bo = BoostDeep(quantize(xtr), ytr, **kw)
    xq = quantize(xe)
    t0, curve = time.time(), []
    while time.time() - t0 < args.seconds and not (args.max_steps and bo.t >= args.max_steps):
        if bo.t % 500 == 0:
            curve.append(dict(t=round(time.time() - t0, 1), step=bo.t, acc=bo.correct(xq, ye) / len(ye)))
            print(curve[-1], flush=True)
        frac = bo.t / args.max_steps if args.max_steps else (time.time() - t0) / args.seconds
        bo.step(min(65536, int(frac * 65536)))
    final = bo.correct(xq, ye) / len(ye)
    split = "val" if args.val else "test"
    res = dict(method=f"int-{args.method}-deep", seed=args.seed, seconds=args.seconds, steps=bo.t, final=final, split=split,
               dataset=args.dataset, curve=curve, settings=kw)
    os.makedirs(os.path.join(ROOT, "runs", "evo"), exist_ok=True)
    name = f"int-{args.method}-deep{args.tag}_L{args.layers}_{args.dataset}_{split}_s{args.seed}.json"
    with open(os.path.join(ROOT, "runs", "evo", name), "w") as f:
        json.dump(res, f)
    print(f"FINAL int-{args.method}-deep{args.tag} L={args.layers} {split}={final:.4f} steps={bo.t}")


if __name__ == "__main__":
    main()
