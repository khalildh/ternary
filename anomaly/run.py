"""Ternary-weight autoencoders as one-class anomaly detectors: float vs BitNet vs latent-free.

For every task split and seed, each method trains an autoencoder on normal samples only and
scores the test set by reconstruction error. Reported: AUROC and average precision (anomaly =
positive class), the deployed weight size, and the bytes the training holds per weight.

Methods (docs/anomaly_detection.md):
  pca         reconstruction error from the top-k principal components (k = code width): the
              classic linear baseline, no training
  float       fp32 weights, AdamW
  ptq         `float`, then its weights ternarized post hoc (absmean codes, int8 activations)
  bitnet      fp32 latent weights + AdamW, ternarized with an STE on the forward (BitNet b1.58)
  latentfree  trits stored directly, phase0.optim.LatentFree on them, AdamW on the layer scales

Hyperparameters come from a small grid per method, picked by the reconstruction loss on the
held-out *normal* validation split (never by anything that sees anomalies), on each task's
first split with seed 0, then frozen for all splits and seeds.

    uv run --with scikit-learn python -m anomaly.run --tasks digits cancer synth
    uv run python -m anomaly.run --tasks synth --seeds 0 --quick
    uv run python -m anomaly.run --tasks digits --hidden 32 128 512   # model-size sweep

Writes runs/anomaly/<tag>.json and prints markdown tables.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np

from mlx.utils import tree_flatten

from phase0 import optim

from .data import TASKS
from .model import AutoEncoder, loss_fn, scores, ternarize_model

RUNS = Path(__file__).resolve().parent.parent / "runs" / "anomaly"
METHODS = ["pca", "float", "ptq", "bitnet", "latentfree"]

GRIDS = {
    "float": dict(lr=[1e-3, 3e-3, 1e-2]),
    "bitnet": dict(lr=[1e-3, 3e-3, 1e-2]),
    "latentfree": dict(gamma=[3e-3, 1e-2, 3e-2], tau=[0.05, 0.2], lr=[3e-3]),
}
DEFAULTS = {"float": dict(lr=3e-3), "bitnet": dict(lr=3e-3), "latentfree": dict(gamma=1e-2, tau=0.05, lr=3e-3)}


# ---------------------------------------------------------------- metrics


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; labels 1 = anomaly (positive)."""
    s, y = np.asarray(scores, np.float64), np.asarray(labels).astype(bool)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    s, y = np.asarray(scores, np.float64), np.asarray(labels).astype(bool)
    order = np.argsort(-s, kind="mergesort")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(s) + 1)
    return float(precision[hits].sum() / max(1, hits.sum()))


# ---------------------------------------------------------------- methods


def code_width(dim):
    return max(4, dim // 8)


def pca_scores(split, k):
    mu = split.train.mean(0)
    _, _, vt = np.linalg.svd(split.train - mu, full_matrices=False)
    P = vt[:k]
    r = split.test - mu
    return np.mean(np.square(r - (r @ P.T) @ P), axis=1)


def make_optimizer(method, hp, total, model):
    warmup = max(1, total // 20)
    if method == "latentfree":
        trits = optim.LatentFree(gamma=optim.cosine(hp["gamma"], total, warmup), tau=hp["tau"])
        floats = optim.AdamW(learning_rate=optim.cosine(hp["lr"], total, warmup), weight_decay=0.0)
        paths = model.trit_paths()
        return mlx_optim.MultiOptimizer([trits, floats], [lambda path, _: path in paths])
    return optim.AdamW(learning_rate=optim.cosine(hp["lr"], total, warmup), weight_decay=1e-4)


def state_bytes_per_weight(model, opt):
    """Bytes of the weight-shaped training state (weights + optimizer state) per weight, as
    this MLX implementation holds them; gradients (4 B/weight in every method) not included."""
    n = model.n_weights()
    weights = sum(layer.weight.nbytes for layer in model.layers)
    opt_state = sum(v.nbytes for k, v in tree_flatten(opt.state) if k.endswith((".a", ".m", ".v")))
    return (weights + opt_state) / n


def deployed_bytes(model):
    # trits at 5 per byte (the brief's storage format) + one fp32 scale per ternary layer
    return sum(math.ceil(l.weight.size / 5) + 4 if l.ternary else 4 * l.weight.size for l in model.layers)


def train(method, split, hidden, hp, seed, epochs, batch=128, float_layers=()):
    mx.random.seed(seed)
    dim = split.train.shape[1]
    ternary = {"float": None, "bitnet": "bitnet", "latentfree": "latent_free"}[method]
    model = AutoEncoder(dim, hidden, code_width(dim), ternary, float_layers if ternary else ())
    steps_per_epoch = math.ceil(len(split.train) / batch)
    total = epochs * steps_per_epoch
    opt = make_optimizer(method, hp, total, model)
    step_fn = nn.value_and_grad(model, loss_fn)

    def step(x):
        loss, grads = step_fn(model, x)
        opt.update(model, grads)
        return loss

    rng = np.random.default_rng(seed)
    flip_rate = None
    for epoch in range(epochs):
        before = [mx.array(l.weight) for l in model.layers] if ternary == "latent_free" else None
        n_trits = sum(l.weight.size for l in model.layers if l.ternary)
        perm = rng.permutation(len(split.train))
        for i in range(0, len(perm), batch):
            loss = step(mx.array(split.train[perm[i : i + batch]]))
            mx.eval(model.parameters(), opt.state, loss)
        if before is not None and epoch == epochs - 1:
            moved = sum(int(mx.sum(b != l.weight).item()) for b, l in zip(before, model.layers) if l.ternary)
            flip_rate = moved / n_trits
    model.eval()
    return model, opt, dict(last_epoch_flip_rate=flip_rate)


def val_loss(model, split):
    return float(mx.mean(scores(model, split.val)).item())


def evaluate(model, split):
    s = np.array(scores(model, split.test))
    return dict(auroc=auroc(s, split.labels), ap=average_precision(s, split.labels))


def zero_fraction(model):
    w = mx.concatenate([l.codes().reshape(-1) for l in model.layers if l.ternary])
    return float(mx.mean(w == 0).item())


def select(method, split, hidden, epochs, float_layers=()):
    """Grid search on the normal-only validation loss; returns (best hp, table of tried)."""
    keys = list(GRIDS[method])
    tried = []
    for values in itertools.product(*(GRIDS[method][k] for k in keys)):
        hp = dict(zip(keys, values))
        model, _, _ = train(method, split, hidden, hp, 0, epochs, float_layers=float_layers)
        tried.append((val_loss(model, split), hp))
    tried.sort(key=lambda t: t[0])
    return tried[0][1], [dict(val_loss=v, **hp) for v, hp in tried]


def run_split(split, hidden, seeds, epochs, hps, methods, float_layers=()):
    rows = []
    k = code_width(split.train.shape[1])
    for seed in seeds:
        if "pca" in methods:
            s = pca_scores(split, k)
            rows.append(dict(split=split.name, seed=seed, method="pca", hidden=hidden,
                             auroc=auroc(s, split.labels), ap=average_precision(s, split.labels),
                             deployed_bytes=4 * (k + 1) * split.train.shape[1]))
        float_model = None
        for method in ("float", "bitnet", "latentfree"):
            if method not in methods and not (method == "float" and "ptq" in methods):
                continue
            t0 = time.perf_counter()
            model, opt, extra = train(method, split, hidden, hps[method], seed, epochs, float_layers=float_layers)
            secs = time.perf_counter() - t0
            if method == "float":
                float_model = model
            if method in methods:
                ternary = method != "float"
                row = dict(split=split.name, seed=seed, method=method, hidden=hidden, **hps[method],
                           float_layers=list(float_layers) if ternary else [],
                           val_loss=val_loss(model, split), train_s=secs, **evaluate(model, split),
                           deployed_bytes=deployed_bytes(model),
                           state_bytes_per_weight=state_bytes_per_weight(model, opt))
                if ternary:
                    row["zero_frac"] = zero_fraction(model)
                if extra["last_epoch_flip_rate"] is not None:
                    row["last_epoch_flip_rate"] = extra["last_epoch_flip_rate"]
                rows.append(row)
        if "ptq" in methods:
            model = ternarize_model(float_model)
            rows.append(dict(split=split.name, seed=seed, method="ptq", hidden=hidden,
                             val_loss=val_loss(model, split), **evaluate(model, split),
                             deployed_bytes=deployed_bytes(model), zero_frac=zero_fraction(model)))
    return rows


# ---------------------------------------------------------------- reporting


def _mean_sd(xs):
    xs = np.asarray(xs, np.float64)
    return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else 0.0)


def summarize(rows, methods):
    """Per task (split prefix) and hidden width: mean AUROC / AP over splits and seeds."""
    def task_of(name):
        return name.rstrip("0123456789") or name

    lines = []
    keys = sorted({(task_of(r["split"]), r["hidden"]) for r in rows})
    lines.append("| task | hidden | " + " | ".join(methods) + " |")
    lines.append("|---|---:|" + "---:|" * len(methods))
    for task, hidden in keys:
        cells = []
        for m in methods:
            sel = [r for r in rows if task_of(r["split"]) == task and r["hidden"] == hidden and r["method"] == m]
            if not sel:
                cells.append("")
                continue
            # spread across seeds of the per-seed mean over splits
            by_seed = {}
            for r in sel:
                by_seed.setdefault(r["seed"], []).append(r["auroc"])
            mean, sd = _mean_sd([np.mean(v) for v in by_seed.values()])
            cells.append(f"{mean:.3f} ± {sd:.3f}")
        lines.append(f"| {task} | {hidden} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_split_table(rows, methods):
    splits = sorted({(r["split"], r["hidden"]) for r in rows}, key=lambda s: (s[1], s[0]))
    lines = ["| split | hidden | " + " | ".join(methods) + " |", "|---|---:|" + "---:|" * len(methods)]
    for name, hidden in splits:
        cells = []
        for m in methods:
            sel = [r["auroc"] for r in rows if r["split"] == name and r["hidden"] == hidden and r["method"] == m]
            cells.append(f"{np.mean(sel):.3f}" if sel else "")
        lines.append(f"| {name} | {hidden} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def size_table(rows, methods):
    lines = ["| task | hidden | method | deployed KB | state B/weight | zero trits | AP |",
             "|---|---:|---|---:|---:|---:|---:|"]
    seen = sorted({(r["split"].rstrip("0123456789"), r["hidden"], r["method"]) for r in rows},
                  key=lambda t: (t[0], t[1], methods.index(t[2])))
    for task, hidden, m in seen:
        sel = [r for r in rows if r["split"].rstrip("0123456789") == task and r["hidden"] == hidden and r["method"] == m]
        kb = np.mean([r["deployed_bytes"] for r in sel]) / 1024
        sb = np.mean([r["state_bytes_per_weight"] for r in sel]) if "state_bytes_per_weight" in sel[0] else float("nan")
        zf = np.mean([r["zero_frac"] for r in sel]) if "zero_frac" in sel[0] else float("nan")
        ap = np.mean([r["ap"] for r in sel])
        fmt = lambda v, f: "" if math.isnan(v) else format(v, f)
        lines.append(f"| {task} | {hidden} | {m} | {kb:.1f} | {fmt(sb, '.1f')} | {fmt(zf, '.0%')} | {ap:.3f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["synth"], choices=list(TASKS))
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--hidden", nargs="+", type=int, default=[128])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--classes", nargs="+", type=int, default=None, help="digits / mnist: only these normal classes")
    p.add_argument("--float-layers", nargs="*", type=int, default=[],
                   help="ablation: keep these layers (0-3) fp32 in the ternary methods")
    p.add_argument("--quick", action="store_true", help="no hyperparameter search (defaults), 15 epochs")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    if args.quick:
        args.epochs = 15

    rows, chosen = [], {}
    t_start = time.perf_counter()
    for task in args.tasks:
        fn = TASKS[task]
        kwargs = {"classes": args.classes} if task in ("digits", "mnist") else {}
        for hidden in args.hidden:
            # the split layout depends on the seed; hyperparameters are chosen on seed 0's first split
            first = fn(seed=0, **kwargs)
            if not first:
                print(f"{task}: no data, skipped")
                break
            hps = {}
            for m in ("float", "bitnet", "latentfree"):
                if args.quick:
                    hps[m] = DEFAULTS[m]
                else:
                    hps[m], tried = select(m, first[0], hidden, args.epochs, args.float_layers)
                    chosen[f"{task}/h{hidden}/{m}"] = tried
                print(f"{task} h={hidden} {m}: {hps[m]}", flush=True)
            for seed in args.seeds:
                for split in fn(seed=seed, **kwargs):
                    rows += run_split(split, hidden, [seed], args.epochs, hps, args.methods, args.float_layers)
                    last = {r["method"]: r["auroc"] for r in rows[-len(args.methods):]}
                    print(f"  {split.name} seed {seed}: " + " ".join(f"{m} {v:.3f}" for m, v in last.items()), flush=True)

    tag = args.tag or "_".join(args.tasks) + ("_quick" if args.quick else "")
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), selection=chosen, rows=rows), indent=1))
    print(f"\n{len(rows)} rows in {time.perf_counter() - t_start:.0f} s -> {out}\n")
    print("AUROC, mean over splits, ± sd over seeds\n")
    print(summarize(rows, args.methods))
    print("\nAUROC per split (mean over seeds)\n")
    print(per_split_table(rows, args.methods))
    print("\nSize and average precision (means)\n")
    print(size_table(rows, args.methods))


if __name__ == "__main__":
    main()
