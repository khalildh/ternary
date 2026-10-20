"""A first language-model test of all-trit readout credit: next-character prediction (docs/research_q2_readout_credit.md).

The network and both trainers are evo/boost_deep.py's, unchanged except for the input width and the number of
classes: trit weights, trit activations, trit heads, the integer hinge, the integer trit update; method boost
(stagewise readout credit, no backward pass) or bp (integer straight-through backprop), acc 0 (whole levels)
or 5 (5 fractional bits).

The model is a fixed-window MLP LM (Bengio et al. 2003 style, no recurrence or attention): the input is the
one-hot code of the previous K characters (K * V integers in {0, 1}), the target the next character over a
vocabulary of V classes. That is the smallest "sequence model" both trainers run unmodified; what it does not
test is credit through attention or a recurrent state.

Corpus: by default the English prose of this repository's Markdown files (docs/*.md and the top-level *.md,
about 1.3 MB; no download), lower-cased, with rare characters mapped to one class. --text FILE uses any text
file (e.g. TinyStories on the Mac: data/tinystories/...). The last 10% of the text is held out: its first
half fits a softmax temperature on the integer logits (one scalar, the same procedure for both methods), the
second half reports accuracy and bits per character.

    uv run python evo/boost_lm.py --method boost --layers 2 --max-steps 2000 --seed 0
    uv run python evo/boost_lm.py --method bp --layers 2 --max-steps 2000 --seed 0 --acc 5
    uv run python evo/boost_lm.py --baselines          # unigram / n-gram reference numbers on the same split
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ternary.paths import RUNS  # noqa: E402
from evo.boost_deep import BoostDeep  # noqa: E402

KEEP = "abcdefghijklmnopqrstuvwxyz0123456789 \n.,:;'\"()-_`*#|=/<>[]+{}"   # V = len(KEEP) + 1 (other)


def corpus(text_path=None):
    if text_path:
        with open(text_path, encoding="utf-8", errors="replace") as f:
            return f.read()
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + sorted(glob.glob(os.path.join(ROOT, "*.md")))
    files = [p for p in files if not os.path.basename(p).startswith("research_")]   # not the findings themselves
    parts = []
    for p in files:
        with open(p, encoding="utf-8", errors="replace") as f:
            parts.append(f.read())
    return "\n".join(parts)


def encode(text):
    table = {c: i for i, c in enumerate(KEEP)}
    other = len(KEEP)
    return np.array([table.get(c, other) for c in text.lower()], np.int64), len(KEEP) + 1


class Windows:
    """The (N, K * V) one-hot inputs of the K previous characters, built per batch (the dense array would not fit)."""

    def __init__(self, ids, K, V):
        self.ids, self.K, self.V = ids, K, V
        self.shape = (len(ids) - K, K * V)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        rows = np.asarray(rows, np.int64)
        x = np.zeros((len(rows), self.shape[1]), np.int64)
        for k in range(self.K):
            x[np.arange(len(rows)), k * self.V + self.ids[rows + k]] = 1
        return x


def windows(ids, K, V):
    """The one-hot windows and the (N,) next-character targets."""
    return Windows(ids, K, V), ids[K:]


def calibrated(z, y, z_fit, y_fit):
    """Accuracy and bits per character of softmax(z / T), T fitted on (z_fit, y_fit) by a grid search."""
    def nll(zz, yy, T):
        a = zz / T
        a = a - a.max(-1, keepdims=True)
        lse = np.log(np.exp(a).sum(-1))
        return float((lse - a[np.arange(len(yy)), yy]).mean())
    zf, zt = z_fit.astype(np.float64), z.astype(np.float64)
    scale = max(1.0, float(zf.std()))
    grid = scale * np.exp(np.linspace(np.log(0.01), np.log(100), 81))
    T = min(grid, key=lambda T: nll(zf, y_fit, T))
    return float((z.argmax(-1) == y).mean()), float(nll(zt, y, T) / np.log(2)), float(T)


def ngram_baselines(ids, V, cut, mid):
    """Accuracy and bits per character of add-one-smoothed n-gram counts (n = 1..4) on the report half."""
    out = {}
    tr, te = ids[:cut], ids[mid:]
    for n in range(1, 5):
        ctx = n - 1
        def keys(a):
            k = np.zeros(len(a) - ctx, np.int64)
            for j in range(ctx):
                k = k * V + a[j:len(a) - ctx + j]
            return k, a[ctx:]
        kt, yt = keys(tr)
        ke, ye = keys(te)
        allk, inv = np.unique(np.concatenate([kt, ke]), return_inverse=True)
        it, ie = inv[:len(kt)], inv[len(kt):]
        cnt = np.zeros((len(allk), V), np.float64)
        np.add.at(cnt, (it, yt), 1)
        alpha = 0.1
        p = (cnt[ie] + alpha) / (cnt[ie].sum(-1, keepdims=True) + alpha * V)
        out[f"{n}-gram"] = dict(acc=float((cnt[ie].argmax(-1) == ye).mean()),
                                bpc=float(-np.log2(p[np.arange(len(ye)), ye]).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["boost", "bp"], default="boost")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--context", type=int, default=8)
    ap.add_argument("--eta", type=int, default=10000)
    ap.add_argument("--gamma", type=int, default=10)
    ap.add_argument("--mshift", type=int, default=3)
    ap.add_argument("--wd", type=int, default=30)
    ap.add_argument("--sq", type=int, default=0)
    ap.add_argument("--acc", type=int, choices=[0, 5], default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=0, help="> 0: stop at this wall clock instead (rate schedule follows time)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--text", default=None)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--val", action="store_true", help="score on the fit half (tuning), not the report half")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(RUNS, "evo", "lm"))
    args = ap.parse_args()

    ids, V = encode(corpus(args.text))
    cut = int(len(ids) * 0.9)
    mid = cut + (len(ids) - cut) // 2
    if args.baselines:
        print(json.dumps(dict(chars=len(ids), V=V, **ngram_baselines(ids, V, cut, mid)), indent=1))
        return
    K = args.context
    x, y = windows(ids[:cut], K, V)
    xf, yf = windows(ids[cut:mid], K, V)
    xe, ye = windows(ids[mid:], K, V)
    n_eval = 20000                                         # evaluation cost: the first 20k windows of each half
    if args.val:   # tuning: both the temperature and the score come from the fit half (its two ends)
        xe, ye = xf[np.arange(len(yf) - n_eval, len(yf))], yf[-n_eval:]
    xf, yf, xe, ye = xf[np.arange(n_eval)], yf[:n_eval], xe[np.arange(n_eval)], ye[:n_eval]
    bo = BoostDeep(x, y, L=args.layers, H=args.hidden, B=args.batch, ETA=args.eta, GAMMA=args.gamma,
                   MSHIFT=args.mshift, seed=args.seed, method=args.method, WD=args.wd, SQ=args.sq, ACC=args.acc, C=V)

    def evaluate():
        return calibrated(bo.logits(xe), ye, bo.logits(xf), yf)

    t0, train_t, curve = time.time(), 0.0, []
    while True:
        done = (args.seconds and train_t >= args.seconds) or (not args.seconds and bo.t >= args.max_steps)
        if bo.t % args.eval_every == 0 or done:
            acc, bpc, T = evaluate()
            curve.append(dict(step=bo.t, train_s=round(train_t, 1), acc=round(acc, 4), bpc=round(bpc, 4)))
            print(curve[-1], flush=True)
        if done:
            break
        frac = train_t / args.seconds if args.seconds else bo.t / args.max_steps
        s0 = time.time()
        bo.step(min(65536, int(frac * 65536)))
        train_t += time.time() - s0
    acc, bpc, T = evaluate()
    res = dict(method=args.method, acc_bits=args.acc, layers=args.layers, hidden=args.hidden, context=K, V=V,
               seed=args.seed, steps=bo.t, train_seconds=round(train_t, 1), s_per_step=round(train_t / max(1, bo.t), 4),
               acc=acc, bpc=bpc, T=T, curve=curve, args=vars(args))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    split = "val" if args.val else "test"
    name = f"{args.out}_{args.method}_acc{args.acc}_L{args.layers}_H{args.hidden}_s{args.seed}_{split}{args.tag}.json"
    res["split"] = split
    with open(name, "w") as f:
        json.dump(res, f)
    print(f"FINAL lm {args.method} acc{args.acc} L={args.layers} steps={bo.t} acc={acc:.4f} bpc={bpc:.3f} "
          f"s/step={res['s_per_step']}")


if __name__ == "__main__":
    main()
