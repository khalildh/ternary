"""One-class anomaly-detection tasks: train on normal samples only, score normal + anomalous ones.

Every task is a list of splits. A split has `train` (normal only, used for fitting), `val`
(normal only, held out: model selection and early stopping may look at it, never at anomalies)
and `test` with labels (1 = anomaly). Features are standardized with the training mean / std.

- synth:  32-d data near a 4-d nonlinear manifold; anomalies are moved part of the way (`mix`)
          toward points whose features were shuffled independently: off the manifold, with nearly
          the same per-feature distributions. Generated, no download (used by the tests).
- digits: scikit-learn's 8x8 handwritten digits (1797 x 64, bundled with the package).
          One split per digit: that digit is normal, the other nine are anomalies.
- cancer: scikit-learn's Wisconsin breast cancer (569 x 30): benign is normal, malignant is
          the anomaly (the ODDS "WBC"-style benchmark).
- mnist:  data/mnist/*.gz (the four idx files, as for ecoc/train_mnist.py), 784-d, one split
          per digit; skipped when the files are missing.

digits / cancer need scikit-learn: `uv run --with scikit-learn python -m anomaly.run ...`.
"""

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MNIST_DIR = ROOT / "data" / "mnist"


@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    labels: np.ndarray  # 1 = anomaly


def _one_class(name, normal, anomalies, rng, train_frac=0.6, val_frac=0.1):
    """Split normal samples into train / val / test; all anomalies go to test. Standardize."""
    normal = normal[rng.permutation(len(normal))]
    n_tr = int(train_frac * len(normal))
    n_va = int(val_frac * len(normal))
    tr, va, te_n = normal[:n_tr], normal[n_tr : n_tr + n_va], normal[n_tr + n_va :]
    mu, sd = tr.mean(0), tr.std(0) + 1e-3 * (tr.std() + 1e-8)
    std = lambda a: ((a - mu) / sd).astype(np.float32)
    test = np.concatenate([te_n, anomalies])
    labels = np.concatenate([np.zeros(len(te_n), np.int8), np.ones(len(anomalies), np.int8)])
    return Split(name, std(tr), std(va), std(test), labels)


def synth(seed=0, n_normal=3000, n_anom=300, dim=32, latent=4, mix=0.35):
    rng = np.random.default_rng(1234)  # the manifold is fixed; `seed` only reshuffles the split
    A = rng.normal(size=(latent, 64)) / np.sqrt(latent)
    B = rng.normal(size=(64, dim)) / 8.0

    def manifold(n):
        z = rng.normal(size=(n, latent))
        return np.tanh(z @ A) @ B + 0.05 * rng.normal(size=(n, dim))

    normal = manifold(n_normal)
    # Off-manifold: shuffle each feature independently across manifold samples. Every marginal is
    # unchanged (no single feature gives them away); only the joint structure is broken.
    # `mix` blends each anomaly toward that shuffle, so they sit near the manifold, not far off it.
    anom = manifold(n_anom)
    shuffled = anom.copy()
    for j in range(dim):
        shuffled[:, j] = anom[rng.permutation(n_anom), j]
    anom = (1 - mix) * anom + mix * shuffled
    return [_one_class("synth", normal, anom, np.random.default_rng(seed))]


def _sklearn(loader):
    try:
        import sklearn.datasets as ds
    except ImportError as e:
        raise SystemExit("needs scikit-learn: uv run --with scikit-learn python -m anomaly.run ...") from e
    return getattr(ds, loader)(return_X_y=True)


def _per_class(name, X, y, seed, classes=None):
    rng = np.random.default_rng(seed)
    out = []
    for c in classes if classes is not None else sorted(set(y.tolist())):
        out.append(_one_class(f"{name}{c}", X[y == c], X[y != c], rng))
    return out


def digits(seed=0, classes=None):
    X, y = _sklearn("load_digits")
    return _per_class("digit", X.astype(np.float64), y, seed, classes)


def cancer(seed=0):
    X, y = _sklearn("load_breast_cancer")  # sklearn: 0 = malignant, 1 = benign
    return [_one_class("cancer", X[y == 1], X[y == 0], np.random.default_rng(seed))]


def mnist(seed=0, classes=None, n_anom=2000):
    files = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"]
    if not all((MNIST_DIR / f).exists() for f in files):
        return []
    with gzip.open(MNIST_DIR / files[0], "rb") as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64) / 255
    with gzip.open(MNIST_DIR / files[1], "rb") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    rng = np.random.default_rng(seed)
    out = []
    for c in classes if classes is not None else range(10):
        others = np.flatnonzero(y != c)
        anom = X[rng.choice(others, n_anom, replace=False)]
        out.append(_one_class(f"mnist{c}", X[y == c], anom, rng))
    return out


TASKS = {"synth": synth, "digits": digits, "cancer": cancer, "mnist": mnist}
