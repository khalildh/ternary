"""The ternary RBM on handwritten digits (examples/energy_digits.tern, docs/energy.md): inpainting of erased
parts of unseen digits, and dreams.

Data: scikit-learn's 8x8 digits, pixels coded ink +1 (value >= 8 of 16) and background -1, so that 0 can mean
"unknown". Masks: the bottom half, the right half, and a random half of the pixels.

Scores, on the erased pixels of the test digits:
- pixel error of the RBM's completion, against two baselines that see the same known pixels: the training
  set's per-pixel majority, and the nearest training digit on the known pixels (1-NN copy-paste);
- class: a logistic regression trained on full training digits, applied to the completed digits (and to the
  originals, as the ceiling).

    uv run --with scikit-learn python -m ebm.digits [--beta 8192] [--hidden 128] [--epochs 30] [--seed 1] [--out runs/digits]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "energy_digits.tern"
MASKS = ("bottom half", "right half", "random half")


def load(seed=0, test_frac=0.33):
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    x = np.where(X >= 8, 1, -1).astype(np.int8)
    order = np.random.default_rng(seed).permutation(len(x))
    n_test = int(len(x) * test_frac)
    te, tr = order[:n_test], order[n_test:]
    return x[tr], y[tr], x[te], y[te]


def masks(seed=0):
    m = np.zeros((3, 8, 8), np.int8)
    m[0, 4:, :] = 1
    m[1, :, 4:] = 1
    r = np.zeros(64, np.int8)
    r[np.random.default_rng(seed + 1).permutation(64)[:32]] = 1
    m[2] = r.reshape(8, 8)
    return m.reshape(3, 64)


def baselines(xtr, xte, mask):
    """Per-pixel majority and 1-NN on the known pixels (Hamming distance), filled into the erased pixels."""
    free = mask.astype(bool)
    maj = np.where(xtr.mean(0) >= 0, 1, -1)
    major = np.where(free, maj, xte)
    known = ~free
    d = (xte[:, None, known] != xtr[None, :, known]).sum(-1)
    nn = np.where(free, xtr[d.argmin(1)], xte)
    return major, nn


def ascii_digits(rows, labels=None):
    """Digits (k, 64) side by side as text: '#' ink, '.' background, ' ' unknown (0)."""
    ch = {1: "#", -1: ".", 0: " "}
    lines = []
    if labels is not None:
        lines.append("  ".join(f"{str(l):<8}" for l in labels))
    for r in range(8):
        lines.append("  ".join("".join(ch[int(v)] for v in d.reshape(8, 8)[r]) for d in rows))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--beta", type=int, default=8192, help="inverse temperature (Q16) of training and sampling")
    ap.add_argument("--out", default=str(ROOT / "runs" / "digits"))
    ap.add_argument("--trits", type=int, default=1, choices=(1, 2), help="trits per coupling (2: levels -4..4)")
    ap.add_argument("--compiled", action="store_true", help="run the RBM natively compiled")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xte, yte = load(a.seed - 1)
    M = masks(a.seed - 1)
    np.save(out / "train.npy", xtr)
    np.save(out / "test.npy", xte)
    np.save(out / "masks.npy", M)
    argv = [str(out / "train.npy"), str(out / "test.npy"), str(out / "masks.npy"), str(out), str(a.hidden),
            str(a.epochs), str(a.seed), str(a.beta), str(a.trits)]
    cmd = ([sys.executable, "-m", "tern.compiler", str(PROG), "--run", "--", *argv] if a.compiled
           else [sys.executable, "-m", "tern", str(PROG), *argv])
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(r.stdout + r.stderr)
    print(r.stdout, end="")

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=2000).fit(xtr, ytr)
    print(f"\nclassifier on the original test digits: {100 * clf.score(xte, yte):.1f}%\n")
    print(f"{'mask':<12} | {'pixel error on the erased pixels':^34} | {'class accuracy of the completed digits':^40}")
    print(f"{'':<12} | {'RBM':>10} {'majority':>10} {'1-NN':>10}  | {'RBM':>10} {'majority':>10} {'1-NN':>10} "
          f"{'erased':>8}")
    for m, name in enumerate(MASKS):
        rbm = np.load(out / f"inpaint_{m}.npy").astype(np.int8)
        major, nn = baselines(xtr, xte, M[m])
        free = M[m].astype(bool)
        err = [100 * (f[:, free] != xte[:, free]).mean() for f in (rbm, major, nn)]
        erased = np.where(free, 0, xte)
        acc = [100 * clf.score(f, yte) for f in (rbm, major, nn, erased)]
        print(f"{name:<12} | {err[0]:>9.1f}% {err[1]:>9.1f}% {err[2]:>9.1f}%  | {acc[0]:>9.1f}% {acc[1]:>9.1f}% "
              f"{acc[2]:>9.1f}% {acc[3]:>7.1f}%")

    k = 10
    idx = [int(np.flatnonzero(yte == d)[0]) for d in range(k)]
    for m, name in enumerate(MASKS):
        rbm = np.load(out / f"inpaint_{m}.npy").astype(np.int8)
        probe = np.where(M[m].astype(bool), 0, xte)
        print(f"\n{name}: the probe (blank = unknown), the RBM's completion, the original")
        print(ascii_digits(probe[idx]))
        print()
        print(ascii_digits(rbm[idx]))
        print()
        print(ascii_digits(xte[idx]))
    dreams = np.load(out / "dreams.npy").astype(np.int8)
    pred = clf.predict(dreams)
    print("\ndreams (Gibbs chains from random pixels; the classifier's reading above each)")
    for i in range(0, len(dreams), 8):
        print(ascii_digits(dreams[i:i + 8], pred[i:i + 8]))
        print()
    print("dream classes:", np.bincount(pred, minlength=10).tolist())


if __name__ == "__main__":
    main()
