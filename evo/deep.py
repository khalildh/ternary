"""Deeper all-trit MLPs: does backprop through trit activations (straight-through) degrade with depth, and
does block ES close the gap there?

784 -> H -> ... -> H (L hidden layers) -> 10, every weight a trit, each hidden layer y = std(x W), h = act(y),
logits = 4 std(h W_out). act is relu or trit ({-1, 0, +1} at threshold 0.5, straight-through gradient where
|y| <= 1.5). Methods (same 180 s budget on one thread as evo/ternary_evo.py):

  lf         latent-free trits + accumulator, backprop (STE through trit activations)
  es-block   block ES: each generation picks one weight matrix (cycling) and U of its output units; members step
             those columns' trits (probability q) and, for hidden layers, the units' outgoing trits too; the
             network up to that layer is computed once per generation
  boost      stagewise readout credit, no backward pass (the Noise speedrun's "Boost"; docs/neuroevolution.md
             round 8): every hidden layer l learns to lower the loss of a readout head on its own output h_l,
             TEMP std(h_l R_l) (--heads own: a trit head R_l per layer, trained alongside and dropped after; the
             last hidden layer's head is W_out itself. --heads shared: W_out reads every layer, the logit lens).
             Each example's credit at each unit is measured by moving its standardized pre-activation y_j by
             +-delta, through the true activation (trit steps included: no straight-through estimate) and the
             head, and evaluating the loss: L(y + delta e_j) - L(y - delta e_j). One local step gives the layer's
             gradient h_{l-1}^T (credit / sd) (the row's mean and scale held at their values). A head's credit is
             measured by moving its raw outputs by +-1% of their scale. No credit crosses a layer.

    OMP_NUM_THREADS=1 uv run python evo/deep.py --method lf --layers 3 --act trit --seconds 180
    uv run python evo/deep.py --check         # finite-difference check of the backward pass (relu)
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
from evo.ternary_evo import (EPS, LF, TEMP, centered_ranks, ce_batched, cosine, init_trits, load_mnist,  # noqa: E402
                             standardize, std_backward)

ACT_T, STE_CLIP = 0.5, 1.5


def act(y, kind):
    if kind == "trit":
        return (y > ACT_T).astype(y.dtype) - (y < -ACT_T).astype(y.dtype)
    return np.maximum(y, 0)


def act_grad(y, kind):
    if kind == "trit":
        return (np.abs(y) <= STE_CLIP).astype(y.dtype)
    return (y > 0).astype(y.dtype)


def forward(x, Ws, kind, start=0, h=None):
    """Logits of x through Ws (float copies of the trits). With start > 0, h is the input to layer `start`."""
    h = x if h is None else h
    for W in Ws[start:-1]:
        h = act(standardize(h @ W)[0], kind)
    return TEMP * standardize(h @ Ws[-1])[0]


def forward_backward(x, y, Ws, kind):
    hs, ys, sds = [x], [], []
    for W in Ws[:-1]:
        yy, sd = standardize(hs[-1] @ W)
        ys.append(yy); sds.append(sd)
        hs.append(act(yy, kind))
    yo, sdo = standardize(hs[-1] @ Ws[-1])
    z = TEMP * yo
    m = z.max(-1, keepdims=True)
    e = np.exp(z - m)
    prob = e / e.sum(-1, keepdims=True)
    B = len(y)
    loss = float(-np.log(prob[np.arange(B), y] + 1e-30).mean())
    dz = prob
    dz[np.arange(B), y] -= 1
    dz /= B
    dp = std_backward(TEMP * dz, yo, sdo)
    grads = [None] * len(Ws)
    grads[-1] = hs[-1].T @ dp
    for l in range(len(Ws) - 2, -1, -1):
        dh = dp @ Ws[l + 1].T
        dp = std_backward(dh * act_grad(ys[l], kind), ys[l], sds[l])
        grads[l] = hs[l].T @ dp
    return loss, grads


def ce_rows(z, y):
    """Per-example cross-entropy of logits z (B, ..., 10) against labels y (B)."""
    m = z.max(-1, keepdims=True)
    lse = m[..., 0] + np.log(np.exp(z - m).sum(-1))
    idx = np.broadcast_to(y.reshape((-1,) + (1,) * (z.ndim - 1)), z.shape[:-1] + (1,))
    return lse - np.take_along_axis(z, idx, -1)[..., 0]


def readout_loss(zr, y):
    """The loss of a readout whose raw head output is zr (B, ..., 10): logits TEMP std(zr), as the model's."""
    return ce_rows(TEMP * standardize(zr)[0], y)


def unit_credit(y_pre, h, R, labels, kind, delta):
    """(B, H): each example's measured credit at each unit of a layer read by head R: the loss with the unit's
    standardized pre-activation moved by +delta minus by -delta, over 2 delta. A move changes only that unit's
    activation, so its raw head output is the clean one plus (change) * R[j]."""
    zr = h @ R
    n = zr.shape[-1]
    # a moved row zr + d R[j]: its mean and variance in closed form (no reductions over the classes)
    mu, var = zr.mean(-1, keepdims=True), zr.var(-1, keepdims=True)
    rmu = R.mean(-1)
    rvar = R.var(-1)
    cov = (zr @ R.T) / n - mu * rmu                      # (B, H): cov(zr_b, R_j)
    zy = np.take_along_axis(zr, labels[:, None], 1)      # (B, 1)
    ry = R[:, labels].T                                  # (B, H): R[j, y_b]
    ones = np.ones(n, zr.dtype)
    g = np.zeros_like(y_pre)
    for s in (1, -1):
        d = act(y_pre + s * delta, kind) - h
        sd = np.sqrt(var + 2 * d * cov + d * d * rvar + EPS)
        m = mu + d * rmu
        # logits TEMP (zr + d R_j - m) / sd are bounded by 3 TEMP (a standardized row of 10): no max shift
        z = (zr[:, None, :] + d[:, :, None] * R[None] - m[:, :, None]) * (TEMP / sd)[:, :, None]
        lse = np.log(np.exp(z) @ ones)
        g += s * (lse - (zy + d * ry - m) * (TEMP / sd))
    return g / (2 * delta), zr


def reach_credit(y_pre, h, Fs, R, labels, kind, delta, chunk=4096):
    """(B, H): unit_credit with every move run on through the layers Fs above (exactly, true activations) and
    scored by the head R at the top. Only moves that change the unit's activation are run; the rest are 0."""
    def top(hh):
        for W in Fs:
            hh = act(standardize(hh @ W)[0], kind)
        return hh @ R
    base = readout_loss(top(h), labels)
    g = np.zeros_like(y_pre)
    for s in (1, -1):
        d = act(y_pre + s * delta, kind) - h
        b, j = np.nonzero(d)
        for c in range(0, len(b), chunk):
            bb, jj = b[c:c + chunk], j[c:c + chunk]
            hm = h[bb].copy()
            hm[np.arange(len(bb)), jj] += d[bb, jj]
            g[bb, jj] += s * (readout_loss(top(hm), labels[bb]) - base[bb])
    return g / (2 * delta)


def head_credit(zr, labels, rel=1e-2):
    """(B, 10): each example's measured credit at each raw head output, moves of +-rel times the row's scale."""
    eps = rel * standardize(zr)[1]                               # (B, 1)
    I = np.eye(zr.shape[-1], dtype=zr.dtype)
    up = readout_loss(zr[:, None, :] + eps[:, :, None] * I, labels)
    dn = readout_loss(zr[:, None, :] - eps[:, :, None] * I, labels)
    return (up - dn) / (2 * eps)


def accuracy(x, y, Ws, kind, bs=5000):
    F = [w.astype(np.float32) for w in Ws]
    return sum(int((forward(x[i:i + bs], F, kind).argmax(-1) == y[i:i + bs]).sum()) for i in range(0, len(x), bs)) / len(x)


class Model:
    def __init__(self, args, rng):
        dims = [784] + [args.hidden] * args.layers + [10]
        self.T = [init_trits(rng, (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.args, self.rng = args, rng
        self.fwd = self.bwd = self.flips = 0
        if args.method in ("lf", "boost"):
            self.opt = [LF(t.shape, args.gamma, args.tau) for t in self.T]
            if args.method == "boost" and args.heads == "own":    # heads for hidden layers 0 .. L - 2
                self.R = [init_trits(rng, (args.hidden, 10)) for _ in range(args.layers - 1)]
                self.ropt = [LF(r.shape, args.gamma, args.tau) for r in self.R]
        else:
            self.acc = [np.zeros(t.shape, np.float32) for t in self.T]
            self.gen = 0
            self.order = [rng.permutation(t.shape[1]) for t in self.T]   # per layer: its output units, cycled
            self.pos = [0] * len(self.T)

    def step(self, x, y, frac):
        a = self.args
        if a.method == "lf":
            _, grads = forward_backward(x, y, [t.astype(np.float32) for t in self.T], a.act)
            self.fwd += len(y); self.bwd += len(y)
            gam = cosine(a.gamma, frac)
            for i, g in enumerate(grads):
                self.T[i], n = self.opt[i].step(self.T[i], g, gam)
                self.flips += n
            return
        if a.method == "boost":
            return self.boost_step(x, y, frac)
        self.es_step(x, y, frac)

    def boost_step(self, x, y, frac):
        """Stagewise readout credit: every layer against its own head, credits measured by forward moves."""
        a = self.args
        F = [t.astype(np.float32) for t in self.T]
        L, B = len(F) - 1, len(y)
        own = a.heads == "own"
        heads = ([r.astype(np.float32) for r in self.R] if own else [F[-1]] * (L - 1)) + [F[-1]]
        grads = [None] * len(F)
        grads[-1] = np.zeros_like(F[-1])
        hgrads = [None] * (L - 1)
        h = x
        for l in range(L):
            y_pre, sd = standardize(h @ F[l])
            hl = act(y_pre, a.act)
            g, zr = unit_credit(y_pre, hl, heads[l], y, a.act, a.delta)
            top = min(L - 1, l + (L if a.reach < 0 else a.reach))
            if top > l:   # measure through layers l + 1 .. top and the head there instead
                g = reach_credit(y_pre, hl, F[l + 1:top + 1], heads[top], y, a.act, a.delta)
            if a.std == "project":   # the standardization's local step: moves along the row's mean and scale
                g = std_backward(g, y_pre, sd)   # do nothing, so their components are removed
            else:
                g = g / sd
            grads[l] = h.T @ g / B
            gh = hl.T @ head_credit(zr, y) / B
            if own and l < L - 1:
                hgrads[l] = gh
            else:
                grads[-1] += gh                  # W_out: the last layer's head (and every layer's, shared)
            h = hl
        self.fwd += len(y) * (1 + 2 * a.hidden)  # the clean pass, then 2 moves per unit (each through one head)
        gam = cosine(a.gamma, frac)
        for i, g in enumerate(grads):
            self.T[i], n = self.opt[i].step(self.T[i], g, gam)
            self.flips += n
        if own:
            for i, g in enumerate(hgrads):
                self.R[i], _ = self.ropt[i].step(self.R[i], g, gam)

    def units(self, layer, u):
        n = self.T[layer].shape[1]
        u = min(u, n)
        if self.pos[layer] + u > n:
            self.order[layer], self.pos[layer] = self.rng.permutation(n), 0
        s = self.order[layer][self.pos[layer]:self.pos[layer] + u]
        self.pos[layer] += u
        return s

    def es_step(self, x, y, frac):
        """One generation on layer gen mod L (round robin): U of its output units, their incoming trits and,
        for a hidden layer, their outgoing trits in the next matrix."""
        a = self.args
        P, half, q = a.pop, a.pop // 2, a.q
        L = len(self.T)
        layer = self.gen % L
        self.gen += 1
        cols = self.units(layer, a.units)
        U = len(cols)
        F = [t.astype(np.float32) for t in self.T]
        # input to `layer`, once per generation
        h = x
        for W in F[:layer]:
            h = act(standardize(h @ W)[0], a.act)
        Win = self.T[layer][:, cols].astype(np.int8)                         # (fan_in, U)
        rnd = lambda shape: (self.rng.random(shape) < q) * self.rng.choice(np.array([-1, 1], np.int8), shape)
        s_in = rnd((half,) + Win.shape).astype(np.int8)
        s_in = np.concatenate([s_in, -s_in])
        d_in = (np.clip(Win[None] + s_in, -1, 1) - Win[None]).astype(np.float32)
        has_out = layer < L - 1
        if has_out:
            Wout = self.T[layer + 1][cols, :].astype(np.int8)                # (U, fan_out of next)
            s_out = rnd((half,) + Wout.shape).astype(np.int8)
            s_out = np.concatenate([s_out, -s_out])
            d_out = (np.clip(Wout[None] + s_out, -1, 1) - Wout[None]).astype(np.float32)
        base = h @ F[layer]                                                  # (B, n_out)
        p = np.repeat(base[None], P, 0)
        fan_in = Win.shape[0]
        p[:, :, cols] += (h @ d_in.transpose(1, 0, 2).reshape(fan_in, P * U)).reshape(-1, P, U).transpose(1, 0, 2)
        if not has_out:
            z = TEMP * standardize(p)[0]
        else:
            hp = act(standardize(p)[0], a.act)                                # (P, B, n_out)
            Wn = np.repeat(F[layer + 1][None], P, 0)
            Wn[:, cols, :] += d_out
            pn = np.matmul(hp, Wn)
            if layer + 1 == L - 1:
                z = TEMP * standardize(pn)[0]
            else:
                hh = act(standardize(pn)[0], a.act)
                for W in F[layer + 2:-1]:
                    hh = act(standardize(hh @ W)[0], a.act)
                z = TEMP * standardize(hh @ F[-1])[0]
        self.last = (layer, cols, Win, d_in, d_out if has_out else None, z)   # for tests
        f = -ce_batched(z, y)
        self.fwd += P * len(y)
        w = centered_ranks(f).astype(np.float32)
        gam = cosine(a.gamma_es, frac)
        upd = [(layer, (slice(None), cols), (w @ d_in.reshape(P, -1)).reshape(fan_in, U))]
        if has_out:
            upd.append((layer + 1, (cols, slice(None)), np.einsum("p,puo->uo", w, d_out)))
        for j, sl, v in upd:
            vn = v / (np.sqrt(np.mean(v * v)) + 1e-12)
            accv = (1 - gam) * self.acc[j][sl] + gam * vn
            old = self.T[j][sl]
            new = np.clip(old + (accv > a.tau_es) - (accv < -a.tau_es), -1, 1).astype(np.int8)
            moved = new != old
            self.acc[j][sl] = np.where(moved, 0, accv)
            self.T[j][sl] = new
            self.flips += int(moved.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lf", "es-block", "boost"])
    ap.add_argument("--heads", choices=["own", "shared"], default="own", help="boost: readout heads")
    ap.add_argument("--delta", type=float, default=0.5, help="boost: move of a standardized pre-activation")
    ap.add_argument("--reach", type=int, default=0,
                    help="boost: score a layer's moves r layers further up (exactly, through those layers) by the "
                         "head there; 0: its own head; -1: the model's output (end-to-end measured credit)")
    ap.add_argument("--std", choices=["project", "fixed"], default="project",
                    help="boost: the local step through standardization (fixed: the row's mean and scale held)")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--act", choices=["relu", "trit"], default="trit")
    ap.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (schedule by steps)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--log-every", type=float, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--gamma", type=float, default=1e-2)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--gamma-es", type=float, default=0.3)
    ap.add_argument("--tau-es", type=float, default=0.25)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--q", type=float, default=0.03)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return gradcheck()
    if args.batch is None:
        args.batch = 256 if args.method == "es-block" else 128
    rng = np.random.default_rng(args.seed)
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist(args.dataset)
    xe, ye = (xte, yte) if args.split == "test" else (xva, yva)
    m = Model(args, rng)
    t0, nxt, steps, curve = time.time(), 0.0, 0, []
    while True:
        el = time.time() - t0
        if el >= nxt:
            curve.append(dict(t=round(el, 1), acc=accuracy(xe, ye, m.T, args.act), fwd=m.fwd, flips=m.flips))
            print(f"  t={el:6.1f}s  {args.split}={curve[-1]['acc']:.4f}  fwd={m.fwd:.3g}  flips={m.flips}", flush=True)
            nxt += args.log_every
        if el >= args.seconds or (args.max_steps and steps >= args.max_steps):
            break
        i = rng.integers(0, len(xtr), args.batch)
        m.step(xtr[i], ytr[i], steps / args.max_steps if args.max_steps else el / args.seconds)
        steps += 1
    final = accuracy(xe, ye, m.T, args.act)
    res = dict(method=args.method, layers=args.layers, hidden=args.hidden, act=args.act, dataset=args.dataset,
               seed=args.seed, split=args.split, seconds=args.seconds, steps=steps, final=final, fwd=m.fwd,
               bwd=m.bwd, curve=curve, settings={k: v for k, v in vars(args).items() if k not in ("check",)})
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    name = f"deep_{args.method}{args.tag}_L{args.layers}_{args.act}_{args.dataset}_{args.split}_s{args.seed}.json"
    with open(os.path.join(RUNS, "evo", name), "w") as f:
        json.dump(res, f)
    print(f"FINAL deep {args.method}{args.tag} L={args.layers} {args.act} {args.split}={final:.4f} steps={steps} -> {name}")


def gradcheck():
    rng = np.random.default_rng(0)
    x = rng.random((7, 784))
    y = rng.integers(0, 10, 7)
    Ws = [rng.normal(0, 1, s) for s in ((784, 16), (16, 12), (12, 10))]
    _, grads = forward_backward(x, y, Ws, "relu")
    worst = 0.0
    for W, g in zip(Ws, grads):
        for _ in range(15):
            i = tuple(rng.integers(0, s) for s in W.shape)
            old = W[i]
            W[i] = old + 1e-5; lp = forward_backward(x, y, Ws, "relu")[0]
            W[i] = old - 1e-5; lm = forward_backward(x, y, Ws, "relu")[0]
            W[i] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[i]) / max(1e-6, abs(num) + abs(g[i])))
    print(f"gradcheck (2 hidden layers) worst relative error {worst:.2e}")
    assert worst < 1e-4
    return 0


if __name__ == "__main__":
    main()
