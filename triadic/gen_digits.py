"""The triadic memory as an image generator, on scikit-learn's 8x8 digits (examples/tri_gen_digits.tern, README
section 60).

Pixels quantized to three levels (value 0 background: 0-4 of 16, 1 mid: 5-10, 2 ink: 11-16). Every training pixel is
a triple (x = label + position, y = its left, upper and upper-left neighbours' values, 3 = off the image, z = its
value); equal triples are merged with a count (plain writes are linear, so one write of count c is c writes).

    prep    writes OUT/table.npy (M, 7) int64 [label, position, left, up, upleft, value, count] from the training
            digits (ebm/digits.py's split), OUT/train.npy / OUT/train_labels.npy (quantized training digits)
    score   reads OUT/gen.npy (B, 64) int64 values and OUT/gen_labels.npy, and reports: the label accuracy of a
            logistic regression trained on the real (quantized) training digits; the mean Hamming distance to the
            nearest training digit (0: a copy); the mean pairwise Hamming distance between the samples of one label
            (diversity); the fraction of adjacent pixel pairs (left-right, up-down) of different values (roughness:
            speckle and stray pixels raise it); a few samples as text
    render  draws OUT/gen.png: 10 samples per label, a real training digit at the end of each row

    uv run --with scikit-learn python -m triadic.gen_digits prep --out runs/gen_digits
    uv run python -m tern examples/tri_gen_digits.tern runs/gen_digits [mode] [samples] [greedy] [seed]
    uv run --with scikit-learn python -m triadic.gen_digits score --out runs/gen_digits
    uv run --with matplotlib python -m triadic.gen_digits render --out runs/gen_digits
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ternary.paths import RUNS

EDGE = 3


def load(seed=0, test_frac=0.33):
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    q = np.digitize(X, [4.5, 10.5]).astype(np.int64)            # 0, 1, 2
    order = np.random.default_rng(seed).permutation(len(X))
    n_test = int(len(X) * test_frac)
    tr = order[n_test:]
    return q[tr], y[tr].astype(np.int64)


def triples(q, y):
    c = Counter()
    for img, lab in zip(q, y):
        g = img.reshape(8, 8)
        for r in range(8):
            for col in range(8):
                left = g[r, col - 1] if col > 0 else EDGE
                up = g[r - 1, col] if r > 0 else EDGE
                ul = g[r - 1, col - 1] if r > 0 and col > 0 else EDGE
                c[(int(lab), r * 8 + col, int(left), int(up), int(ul), int(g[r, col]))] += 1
    return np.array([k + (v,) for k, v in sorted(c.items())], np.int64)


def prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q, y = load()
    t = triples(q, y)
    np.save(out / "table.npy", t)
    np.save(out / "train.npy", q)
    np.save(out / "train_labels.npy", y)
    print(f"{out}: {len(q)} training digits, {len(t)} distinct triples ({int(t[:, 6].sum())} pixels)")


def roughness(v):
    g = v.reshape(len(v), 8, 8)
    return float(np.r_[(g[:, :, 1:] != g[:, :, :-1]).ravel(), (g[:, 1:] != g[:, :-1]).ravel()].mean())


def ascii_digit(v):
    return ["".join(" .#"[x] for x in v.reshape(8, 8)[r]) for r in range(8)]


def metrics(g, gl, q, y, clf=None):
    """label accuracy, mean distance to the nearest training digit, mean spread within a label, roughness"""
    if clf is None:
        clf = classifier(q, y)
    acc = float((clf.predict(onehot(g)) == gl).mean())
    nearest = float((g[:, None, :] != q[None, :, :]).sum(-1).min(1).mean())
    div = []
    for lab in np.unique(gl):
        s = g[gl == lab]
        if len(s) > 1:
            d = (s[:, None, :] != s[None, :, :]).sum(-1)
            div.append(d[np.triu_indices(len(s), 1)].mean())
    return {"acc": acc, "nearest": nearest, "spread": float(np.mean(div)), "rough": roughness(g)}


def onehot(v):
    return np.eye(3)[v].reshape(len(v), -1)


def classifier(q, y):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000).fit(onehot(q), y)


def score(a):
    from sklearn.datasets import load_digits

    out = Path(a.out)
    q, y = np.load(out / "train.npy"), np.load(out / "train_labels.npy")
    g, gl = np.load(out / "gen.npy"), np.load(out / "gen_labels.npy")
    clf = classifier(q, y)
    Xa, ya = load_digits(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(Xa))
    te = order[: int(len(Xa) * 0.33)]
    real_acc = float((clf.predict(onehot(np.digitize(Xa[te], [4.5, 10.5]))) == ya[te]).mean())
    m = metrics(g, gl, q, y, clf)
    real_div = []
    for lab in range(10):
        s = q[y == lab][:20]
        d = (s[:, None, :] != s[None, :, :]).sum(-1)
        real_div.append(d[np.triu_indices(len(s), 1)].mean())
    print(f"{len(g)} samples: label accuracy {m['acc']:.3f} (on real held-out digits {real_acc:.3f}); "
          f"nearest training digit {m['nearest']:.1f} of 64 pixels apart; diversity within a label {m['spread']:.1f} "
          f"(real digits {np.mean(real_div):.1f}); roughness {m['rough']:.3f} (real digits {roughness(q):.3f})")
    rows = [[] for _ in range(8)]
    for lab in range(10):
        s = g[gl == lab]
        if len(s):
            for r, line in enumerate(ascii_digit(s[0])):
                rows[r].append(line)
    print("\n".join("  ".join(r) for r in rows))


def render(a, k=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(a.out)
    q, y = np.load(out / "train.npy"), np.load(out / "train_labels.npy")
    g, gl = np.load(out / "gen.npy"), np.load(out / "gen_labels.npy")
    _, ax = plt.subplots(10, k + 2, figsize=(k + 2, 10.4))
    for lab in range(10):
        s = g[gl == lab][:k]
        for j in range(k + 2):
            sub = ax[lab, j]
            sub.set_xticks([])
            sub.set_yticks([])
            for sp in sub.spines.values():
                sp.set_visible(False)
            if j < len(s):
                sub.imshow(s[j].reshape(8, 8), cmap="gray_r", vmin=0, vmax=2)
            elif j == k + 1:
                sub.imshow(q[y == lab][0].reshape(8, 8), cmap="Blues", vmin=0, vmax=2)
        ax[lab, 0].set_ylabel(str(lab), rotation=0, fontsize=14, labelpad=12, va="center")
    ax[0, k // 2].set_title("generated by the triadic memory", fontsize=12)
    ax[0, k + 1].set_title("a real\ntraining digit", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "gen.png", dpi=110)
    print(f"wrote {out / 'gen.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prep", "score", "render"])
    ap.add_argument("--out", default=str(RUNS / "gen_digits"))
    a = ap.parse_args()
    {"prep": prep, "score": score, "render": render}[a.what](a)


if __name__ == "__main__":
    main()
