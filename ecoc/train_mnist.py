"""Error-correcting output codes on MNIST: ternary Golay codewords vs one-hot vs controls.

Dietterich & Bakiri (1995) style ECOC. The same MLX MLP body is trained with four output heads:

  onehot  10 logits, softmax cross-entropy (baseline)
  golay   10 codewords of the ternary Golay [11,6,5]_3 code with maximal min pairwise distance;
          33 logits = 11 three-way softmaxes, cross-entropy per trit
  rand3   10 random (unstructured) 11-trit codewords searched for spacing with the min distance
          capped at golay's (6): the key control, same head
  best3   the same search without the cap: an unstructured code that may beat golay's spacing
          (min distance 7 is possible; no 10 Golay codewords reach it), same head
  unif3   10 uniformly random 11-trit codewords, no spacing constraint, same head
  bin15   10 codewords of the binary [15,4,8] simplex code, 15 sigmoids, BCE per bit

and evaluated clean and under input noise, weight noise, post-training ternary weight
quantization and output-symbol flips, with hard (per-symbol argmax, nearest codeword by
Hamming distance) and soft (max summed log-probability) decoding.

    uv run python ecoc/train_mnist.py                 # seed 0
    uv run python ecoc/train_mnist.py --seeds 0 1 2   # more seeds

MNIST is read from data/mnist/*.gz (the four standard idx files). Results: runs/ecoc/*.json and
markdown tables on stdout (see docs/golay_ecoc.md).
"""

import argparse
import gzip
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the repo (run as a script)
from ternary.paths import RUNS  # noqa: E402
DATA = os.path.join(ROOT, "data", "mnist")


# ---------------------------------------------------------------- data

def load_mnist():
    def images(name):
        with gzip.open(os.path.join(DATA, name), "rb") as f:
            raw = np.frombuffer(f.read(), np.uint8, offset=16)
        return (raw.reshape(-1, 784).astype(np.float32) / 255.0)

    def labels(name):
        with gzip.open(os.path.join(DATA, name), "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)

    return (images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz"),
            images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz"))


# ---------------------------------------------------------------- codes

GOLAY_G = [-1, 0, 1, -1, 1, 1]  # g(x) = x^5 + x^4 - x^3 + x^2 - 1, constant term first


def bal3(x):
    """Balanced residue mod 3 in {-1, 0, 1}."""
    return ((x + 1) % 3) - 1


def golay_encode(m):
    """Systematic cyclic encoder, identical to examples/algorithms/golay.tern."""
    c = [0] * 5 + list(m)
    r = list(c)
    for d in range(10, 4, -1):
        if r[d]:
            k = r[d]
            for j in range(6):
                r[d - 5 + j] = bal3(r[d - 5 + j] - k * GOLAY_G[j])
    for i in range(5):
        c[i] = -r[i]
    return c


def balanced_trits(x, n):
    out = []
    for _ in range(n):
        t = bal3(x)
        out.append(t)
        x = (x - t) // 3
    return out


def golay_python():
    return np.array([golay_encode(balanced_trits(mi - 364, 6)) for mi in range(729)], np.int8)


def golay_tern():
    """All 729 codewords from the tern program ecoc/golay_codewords.tern (interpreter)."""
    out = subprocess.run([sys.executable, "-m", "tern", os.path.join(ROOT, "ecoc", "golay_codewords.tern")],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return np.array([[int(t) for t in line.split()] for line in out.strip().splitlines()], np.int8)


def hamming_matrix(A, B):
    return (A[:, None, :] != B[None, :, :]).sum(-1)


def code_stats(C):
    D = hamming_matrix(C, C)
    iu = np.triu_indices(len(C), 1)
    d = D[iu]
    return {"min": int(d.min()), "mean": float(d.mean()), "max": int(d.max()),
            "hist": {int(k): int(v) for k, v in zip(*np.unique(d, return_counts=True))}}


def profile(D, good=8):
    """Spacing score of a code from its distance matrix, compared lexicographically: min
    distance, then fewest pairs closer than `good` (8 is the Plotkin limit for 10 words of 11
    trits), then total distance (at most 363 = 11 * 33, also Plotkin)."""
    d = D[np.triu_indices(len(D), 1)]
    return (int(d.min()), -int((d < good).sum()), int(d.sum()))


def best_golay_subset(code, m=10, restarts=40, steps=3000, seed=0):
    """10 Golay codewords with maximal spacing (see profile), by random-restart hill climbing
    over single-word swaps. Max min distance is 6: the exact clique search ecoc/golay_clique.py
    shows that at most 9 Golay codewords are pairwise >= 8 apart (and distance 7 does not occur)."""
    D = hamming_matrix(code, code)
    rng = np.random.default_rng(seed)
    best, bs = None, None
    for _ in range(restarts):
        S = list(rng.choice(len(code), m, replace=False))
        sc = profile(D[np.ix_(S, S)])
        for _ in range(steps):
            T = list(S)
            T[rng.integers(m)] = int(rng.integers(len(code)))
            if len(set(T)) < m:
                continue
            st = profile(D[np.ix_(T, T)])
            if st >= sc:
                S, sc = T, st
        if bs is None or sc > bs:
            best, bs = S, sc
    return code[sorted(best)]


def random_ternary_code(rng, cap=None, m=10, n=11, steps=4000, restarts=20):
    """A random unstructured 11-trit code: best of `restarts` hill climbs, each from 10 uniformly
    random words by random single-word swaps (any of the 3^11 words), on the spacing profile.
    With `cap`, min distances above `cap` earn nothing, so the search spends its effort on the
    other criteria at that min distance (a code matched to the Golay subset's min distance)."""
    def score(C):
        p = profile(hamming_matrix(C, C))
        return (min(p[0], cap or 99),) + p[1:]

    best, bs = None, None
    for _ in range(restarts):
        C = rng.integers(-1, 2, (m, n)).astype(np.int8)
        sc = score(C)
        for _ in range(steps):
            T = C.copy()
            T[rng.integers(m)] = rng.integers(-1, 2, n)
            st = score(T)
            if st >= sc:
                C, sc = T, st
        if bs is None or sc > bs:
            best, bs = C, sc
    return best


def uniform_ternary_code(rng, m=10, n=11):
    """10 distinct uniformly random 11-trit words, no spacing constraint."""
    while True:
        C = rng.integers(-1, 2, (m, n)).astype(np.int8)
        if len({tuple(r) for r in C}) == m:
            return C


def simplex15():
    """The 16 codewords of the binary [15,4,8] simplex code (all nonzero pairs at distance 8);
    pick the 10 with the most balanced columns."""
    cols = [np.array([(v >> b) & 1 for b in range(4)]) for v in range(1, 16)]
    words = np.array([[int(np.dot(m, c) % 2) for c in cols]
                      for m in itertools.product([0, 1], repeat=4)], np.int8)
    best, bs = None, None
    for S in itertools.combinations(range(16), 10):
        s = np.abs(words[list(S)].sum(0) - 5).sum()
        if bs is None or s < bs:
            best, bs = S, s
    return words[list(best)]


# ---------------------------------------------------------------- model

class MLP(nn.Module):
    def __init__(self, n_out, hidden=512):
        super().__init__()
        self.l1 = nn.Linear(784, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, n_out)

    def __call__(self, x):
        return self.head(nn.relu(self.l2(nn.relu(self.l1(x)))))


class Method:
    def __init__(self, name, kind, code=None):
        self.name, self.kind, self.code = name, kind, code
        self.n_out = {"onehot": 10, "tern": 33, "bin": 15}[kind]
        if kind == "tern":
            self.target = mx.array((code + 1).astype(np.int32))  # (10, 11) symbol index 0..2
        if kind == "bin":
            self.target = mx.array(code.astype(np.float32))      # (10, 15)

    def loss(self, logits, y):
        if self.kind == "onehot":
            return nn.losses.cross_entropy(logits, y).mean()
        if self.kind == "tern":
            t = self.target[y]
            return nn.losses.cross_entropy(logits.reshape(-1, 11, 3), t).sum(-1).mean()
        return nn.losses.binary_cross_entropy(logits, self.target[y], with_logits=True, reduction="none").sum(-1).mean()

    def symbol_logprobs(self, logits):
        """numpy log-probs: onehot (B,10); tern (B,11,3); bin (B,15,2) with [p(0), p(1)]."""
        if self.kind == "onehot":
            return np.array(nn.log_softmax(logits, axis=-1))
        if self.kind == "tern":
            return np.array(nn.log_softmax(logits.reshape(-1, 11, 3), axis=-1))
        return np.array(mx.stack([nn.log_sigmoid(-logits), nn.log_sigmoid(logits)], axis=-1))

    def code_symbols(self):
        return (self.code + 1) if self.kind == "tern" else self.code  # symbol indices

    def soft_scores(self, lp):
        if self.kind == "onehot":
            return lp
        S = self.code_symbols()  # (10, L)
        L = S.shape[1]
        return lp[:, np.arange(L)[None, :], S].sum(-1)  # (B, 10)

    def hard_symbols(self, lp):
        return lp.argmax(-1)  # onehot: (B,) class; codes: (B, L)

    def hard_accuracy(self, sym, y):
        if self.kind == "onehot":
            return float((sym == y).mean())
        dist = (sym[:, None, :] != self.code_symbols()[None, :, :]).sum(-1)  # (B, 10)
        mins = dist.min(1, keepdims=True)
        tied = dist == mins
        # ties credited at their expected value under uniform random tie-breaking
        return float((tied[np.arange(len(y)), y] / tied.sum(1)).mean())


def forward(model, X, bs=5000):
    return mx.concatenate([model(mx.array(X[i:i + bs])) for i in range(0, len(X), bs)])


def evaluate(method, model, X, y):
    lp = method.symbol_logprobs(forward(model, X))
    soft = float((method.soft_scores(lp).argmax(1) == y).mean())
    hard = method.hard_accuracy(method.hard_symbols(lp), y)
    return {"hard": hard, "soft": soft}, lp


def train(method, Xtr, ytr, seed, epochs, bs=128, lr=1e-3):
    mx.random.seed(seed)
    model = MLP(method.n_out)
    mx.eval(model.parameters())
    opt = optim.Adam(learning_rate=lr)
    lg = nn.value_and_grad(model, lambda m, x, y: method.loss(m(x), y))

    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            loss, g = lg(model, mx.array(Xtr[idx]), mx.array(ytr[idx]))
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state, loss)
    return model


# ---------------------------------------------------------------- noise

def weight_matrices(model):
    return [("l1", model.l1), ("l2", model.l2), ("head", model.head)]


def with_weights(model, fn, layers=("l1", "l2", "head")):
    """Apply fn to each selected layer's weight; returns a restore closure."""
    saved = []
    for name, layer in weight_matrices(model):
        if name in layers:
            saved.append((layer, layer.weight))
            layer.weight = fn(layer.weight)
    mx.eval(model.parameters())

    def restore():
        for layer, w in saved:
            layer.weight = w
    return restore


def ternary_absmean(w):
    s = mx.mean(mx.abs(w)) + 1e-8
    return mx.clip(mx.round(w / s), -1, 1) * s


def flip_symbols(sym, n_values, p, rng):
    flip = rng.random(sym.shape) < p
    shift = rng.integers(1, n_values, sym.shape)  # uniform over the other values
    return np.where(flip, (sym + shift) % n_values, sym)


INPUT_GAUSS = [0.25, 0.5, 0.75, 1.0, 1.5]
INPUT_DROP = [0.2, 0.4, 0.6, 0.7, 0.8]
WEIGHT_REL = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
FLIP_P = [0.05, 0.1, 0.2, 0.3]
WEIGHT_DRAWS = 5


def run_noise(method, model, Xte, yte, seed):
    res = {}
    res["clean"], lp_clean = evaluate(method, model, Xte, yte)
    for s in INPUT_GAUSS:  # same noise realisation for every method (paired comparison)
        r = np.random.default_rng(1000 + int(s * 100) + seed)
        res[f"gauss_in {s}"] = evaluate(method, model, Xte + s * r.standard_normal(Xte.shape, np.float32), yte)[0]
    for p in INPUT_DROP:
        r = np.random.default_rng(2000 + int(p * 100) + seed)
        res[f"drop_in {p}"] = evaluate(method, model, Xte * (r.random(Xte.shape) >= p), yte)[0]
    for s in WEIGHT_REL:
        acc = {"hard": 0.0, "soft": 0.0}
        for k in range(WEIGHT_DRAWS):
            mx.random.seed(3000 + 100 * k + int(s * 100) + seed)
            restore = with_weights(model, lambda w: w + s * mx.std(w) * mx.random.normal(w.shape))
            a = evaluate(method, model, Xte, yte)[0]
            restore()
            for key in acc:
                acc[key] += a[key] / WEIGHT_DRAWS
        res[f"weight {s}"] = acc
    for tag, layers in (("all", ("l1", "l2", "head")), ("body", ("l1", "l2"))):
        restore = with_weights(model, ternary_absmean, layers)
        res[f"ternary {tag}"] = evaluate(method, model, Xte, yte)[0]
        restore()
    sym = method.hard_symbols(lp_clean)
    n_values = {"onehot": 10, "tern": 3, "bin": 2}[method.kind]
    for p in FLIP_P:
        r = np.random.default_rng(4000 + int(p * 100) + seed)
        res[f"flip {p}"] = {"hard": method.hard_accuracy(flip_symbols(sym, n_values, p, r), yte)}
    return res


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default=os.path.join(RUNS, "ecoc"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    code_py = golay_python()
    try:
        code_tern = golay_tern()
        agree = bool(np.array_equal(code_py, code_tern))
        print(f"Golay codewords: tern program and Python encoder agree on all 729: {agree}")
        assert agree
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("tern Golay program unavailable, using the Python encoder:", e)
    W = (code_py != 0).sum(1)
    print("weight distribution:", dict(zip(*map(lambda a: a.tolist(), np.unique(W, return_counts=True)))))
    t0 = time.time()
    golay10 = best_golay_subset(code_py)
    print(f"best 10 Golay codewords ({time.time() - t0:.1f}s):", code_stats(golay10), golay10.tolist())
    bin10 = simplex15()
    Xtr, ytr, Xte, yte = load_mnist()

    all_res = {}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        rand10 = random_ternary_code(rng, cap=code_stats(golay10)["min"])
        best10 = random_ternary_code(rng, restarts=60)
        unif10 = uniform_ternary_code(rng)
        methods = [Method("onehot", "onehot"), Method("golay", "tern", golay10),
                   Method("rand3", "tern", rand10), Method("best3", "tern", best10),
                   Method("unif3", "tern", unif10),
                   Method("bin15", "bin", bin10)]
        codes = {"golay": golay10.tolist(), "rand3": rand10.tolist(), "best3": best10.tolist(), "unif3": unif10.tolist(),
                 "bin15": bin10.tolist()}
        stats = {k: code_stats(np.array(v)) for k, v in codes.items()}
        print(f"seed {seed} code stats:", json.dumps(stats))
        for m in methods:
            t0 = time.time()
            model = train(m, Xtr, ytr, seed, args.epochs)
            t1 = time.time()
            res = run_noise(m, model, Xte, yte, seed)
            print(f"seed {seed} {m.name:7s} train {t1 - t0:5.1f}s eval {time.time() - t1:5.1f}s "
                  f"clean hard {res['clean']['hard']:.4f} soft {res['clean']['soft']:.4f}", flush=True)
            all_res.setdefault(m.name, {})[seed] = res
        with open(os.path.join(args.out, f"seed{seed}.json"), "w") as f:
            json.dump({"codes": codes, "stats": stats,
                       "results": {k: v[seed] for k, v in all_res.items()}}, f, indent=1)

    print_tables(all_res, args.seeds)


def print_tables(all_res, seeds):
    names = list(all_res)
    conds = list(all_res[names[0]][seeds[0]])

    def cell(name, cond, dec):
        vals = [all_res[name][s][cond].get(dec) for s in seeds]
        if vals[0] is None:
            return "–"
        v = 100 * np.array(vals)
        return f"{v.mean():.2f}" + (f" ±{v.std(ddof=1):.2f}" if len(v) > 1 else "")

    cols = []
    for n in names:
        if n == "onehot":
            cols.append((n, "hard", "onehot"))
        else:
            cols += [(n, "hard", f"{n} hard"), (n, "soft", f"{n} soft")]
    print(f"\naccuracy % (mean{' ± std over seeds ' + str(seeds) if len(seeds) > 1 else ', seed ' + str(seeds[0])})\n")
    print("| condition | " + " | ".join(c[2] for c in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for cond in conds:
        print(f"| {cond} | " + " | ".join(cell(n, cond, d) for n, d, _ in cols) + " |")

    # paired differences (same seed, same noise draw): golay minus each other method
    def diff(name, dec, cond):
        gdec = "hard" if cond.startswith("flip") else "soft"
        if all_res[name][seeds[0]][cond].get(dec) is None:
            return "–"
        v = 100 * np.array([all_res["golay"][s][cond][gdec] - all_res[name][s][cond][dec] for s in seeds])
        return f"{v.mean():+.2f}" + (f" ±{v.std(ddof=1) / np.sqrt(len(v)):.2f}" if len(v) > 1 else "")

    others = [(n, "hard" if n == "onehot" else "soft") for n in names if n != "golay"]
    print("\ngolay (soft; hard for flips) minus other method (soft), percentage points, mean ± s.e.\n")
    print("| condition | " + " | ".join(n for n, _ in others) + " |")
    print("|---" * (len(others) + 1) + "|")
    for cond in conds:
        print(f"| {cond} | " + " | ".join(diff(n, "hard" if cond.startswith("flip") else d, cond)
                                         for n, d in others) + " |")


if __name__ == "__main__":
    main()
