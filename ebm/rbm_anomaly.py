"""The ternary RBM (examples/energy_rbm.tern) as a one-class anomaly detector on the tasks of anomaly/ (docs/energy.md).

Features are standardized (anomaly/data.py) and coded as ternary units: for each threshold t, one unit per
feature, sign(x) where |x| > t, else 0. The RBM trains on the coded normal samples and scores the test samples by
their zero-temperature free energy; reported with AUROC / AP next to PCA on the same split (anomaly/run.py).

    uv run python -m ebm.rbm_anomaly [--tasks synth] [--thresholds 0.5] [--hidden 64] [--epochs 10] [--seeds 0 1 2]
    uv run --with scikit-learn python -m ebm.rbm_anomaly --tasks synth cancer digits
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from anomaly import data

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "energy_rbm.tern"


# (anomaly/run.py's metrics and PCA baseline: that module imports MLX, which this driver does not need)
def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; labels 1 = anomaly."""
    s, y = np.asarray(scores, np.float64), np.asarray(labels).astype(bool)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    s, y = np.asarray(scores, np.float64), np.asarray(labels).astype(bool)
    hits = y[np.argsort(-s, kind="mergesort")]
    precision = np.cumsum(hits) / np.arange(1, len(s) + 1)
    return float(precision[hits].sum() / max(1, hits.sum()))


def pca_scores(train, test, k):
    mu = train.mean(0)
    _, _, vt = np.linalg.svd(train - mu, full_matrices=False)
    r = test - mu
    return np.mean(np.square(r - (r @ vt[:k].T) @ vt[:k]), axis=1)


def code(x, thresholds):
    return np.concatenate([(np.sign(x) * (np.abs(x) > t)).astype(np.int8) for t in thresholds], axis=1)


def run_rbm(train, test, hidden, epochs, seed, beta, compiled=False, timeout=3600):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        np.save(d / "train.npy", train)
        np.save(d / "test.npy", test)
        argv = [str(d / "train.npy"), str(d / "test.npy"), str(d / "scores.npy"), str(hidden), str(epochs),
                str(seed), str(beta)]
        if compiled:
            cmd = [sys.executable, "-m", "tern.compiler", str(PROG), "--run", "--", *argv]
        else:
            cmd = [sys.executable, "-m", "tern", str(PROG), *argv]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(r.stdout + r.stderr)
        return np.load(d / "scores.npy").astype(np.float64), r.stdout


def splits(task, seed):
    if task == "synth":
        return data.synth(seed)
    if task == "cancer":
        return data.cancer(seed)
    if task == "digits":
        return data.digits(seed)
    raise SystemExit(f"unknown task {task}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["synth"])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.5])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--beta", type=int, default=65536, help="inverse temperature of the Gibbs steps (Q16)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--compiled", action="store_true", help="run the RBM natively compiled")
    a = ap.parse_args()
    for task in a.tasks:
        rows = []
        for seed in a.seeds:
            for sp in splits(task, seed):
                tr, te = code(sp.train, a.thresholds), code(sp.test, a.thresholds)
                s, _ = run_rbm(tr, te, a.hidden, a.epochs, seed + 1, a.beta, a.compiled)
                k = max(4, sp.train.shape[1] // 8)   # (anomaly/run.py's code width)
                p = pca_scores(sp.train, sp.test, k)
                pc = pca_scores(tr.astype(np.float64), te.astype(np.float64), k)   # PCA on the same ternary code
                rows.append((auroc(s, sp.labels), average_precision(s, sp.labels), auroc(p, sp.labels),
                             auroc(pc, sp.labels)))
        r = np.array(rows)
        m, sd = r.mean(0), r.std(0)
        print(f"{task}: rbm AUROC {m[0]:.3f} ± {sd[0]:.3f}  AP {m[1]:.3f} ± {sd[1]:.3f}  |  AUROC pca {m[2]:.3f} "
              f"± {sd[2]:.3f}, pca on the code {m[3]:.3f} ± {sd[3]:.3f}  ({len(rows)} runs; thresholds "
              f"{a.thresholds}, hidden {a.hidden}, epochs {a.epochs})")


if __name__ == "__main__":
    main()
