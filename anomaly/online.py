"""Online, self-improving anomaly detection on a drifting stream (docs/anomaly_detection.md).

A detector is warmed up on a small set of normal samples and then sees an endless stream, one
batch at a time, **test-then-train**: every sample is scored by the current model before any
update that includes it (prequential evaluation). The top `flag_rate` of recent scores is
flagged (an adaptive threshold: the (1 - flag_rate) quantile of the last `window` scores), and
then the model takes `updates` optimizer steps on minibatches from a FIFO replay buffer. The update
policy decides which samples enter the buffer:

  static   none: the warmed-up model stays frozen (the baseline)
  all      every sample, flagged or not (naive online learning, contaminated by anomalies)
  self     only the samples the detector itself did not flag (self-training on its own labels)
  oracle   only the samples that are truly normal (an upper bound: needs labels nobody has)

The stream is the `synth` manifold of anomaly/data.py, made non-stationary: the manifold's
output map rotates slowly (gradual drift), and jumps a quarter turn at `drift_at` (an abrupt
change, a new manifold). Anomalies (`anom_rate` of the samples) are of one `kind`:
  shuffle  as in `synth`: moved 35% of the way toward feature-shuffled points of the *current*
           manifold. Every one is different, so a model cannot learn to reconstruct them.
  fault    a recurring failure: four fixed sensors stuck near one value. A model that trains on
           them learns to reconstruct them, and goes blind to them.

The ternary methods keep the bottleneck layers (1, 2) fp32 by default: the hybrid that the
offline study recommends (`--float-layers` to change, `--float-layers` alone for all-ternary).

    uv run python -m anomaly.online                      # all methods x policies, 3 seeds
    uv run python -m anomaly.online --methods latentfree --policies static self --seeds 0

Writes runs/anomaly/online_<tag>.json and prints tables; `--plot` also writes a PNG of the
windowed AUROC over time (`--replot runs/anomaly/online_<tag>.json` redraws it).
"""

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np

from phase0 import optim

from .model import AutoEncoder, loss_fn, scores
from .run import DEFAULTS, RUNS, auroc, state_bytes_per_weight

POLICIES = ["static", "all", "self", "oracle"]
METHODS = ["float", "bitnet", "latentfree"]


# ---------------------------------------------------------------- the stream


class DriftStream:
    """32-d samples near a 4-d nonlinear manifold whose output map B(theta) rotates over time:
    B(theta) = cos(theta) B0 + sin(theta) B1, theta = rate * t / n, plus pi/2 from `drift_at` on
    (B0 -> B1 at the jump: a different manifold)."""

    def __init__(self, seed, n, dim=32, latent=4, rate=math.pi / 4, drift_at=0.5, anom_rate=0.03, mix=0.35,
                 kind="shuffle"):
        g = np.random.default_rng(1234)  # the manifold family is fixed; `seed` drives the samples
        self.A = g.normal(size=(latent, 64)) / np.sqrt(latent)
        self.B0, self.B1 = g.normal(size=(64, dim)) / 8.0, g.normal(size=(64, dim)) / 8.0
        self.rng = np.random.default_rng(seed)
        self.n, self.rate, self.drift_at, self.anom_rate, self.mix = n, rate, drift_at, anom_rate, mix
        self.latent, self.dim, self.kind = latent, dim, kind
        self.fault = g.choice(dim, 4, replace=False)  # the sensors a "fault" anomaly sticks

    def theta(self, t):
        return self.rate * t / self.n + (math.pi / 2 if t >= self.drift_at * self.n else 0.0)

    def manifold(self, k, t):
        th = self.theta(t)
        B = math.cos(th) * self.B0 + math.sin(th) * self.B1
        z = self.rng.normal(size=(k, self.latent))
        return np.tanh(z @ self.A) @ B + 0.05 * self.rng.normal(size=(k, self.dim))

    def batch(self, t, k):
        x = self.manifold(k, t)
        y = (self.rng.random(k) < self.anom_rate).astype(np.int8)
        if y.any() and self.kind == "fault":
            # a recurring, learnable failure: four fixed sensors stuck near one value
            x[np.ix_(y == 1, self.fault)] = 0.5 + 0.02 * self.rng.normal(size=(int(y.sum()), 4))
        elif y.any():
            pool = self.manifold(64, t)
            shuffled = np.stack([pool[self.rng.integers(0, 64, self.dim), np.arange(self.dim)]
                                 for _ in range(int(y.sum()))])
            x[y == 1] = (1 - self.mix) * x[y == 1] + self.mix * shuffled
        return x, y


# ---------------------------------------------------------------- the detector


def make_online_optimizer(method, hp, model):
    """Constant step sizes (a stream has no end to anneal toward)."""
    if method == "latentfree":
        trits = optim.LatentFree(gamma=hp["gamma"], tau=hp["tau"])
        floats = optim.AdamW(learning_rate=hp["lr"], weight_decay=0.0)
        paths = model.trit_paths()
        return mlx_optim.MultiOptimizer([trits, floats], [lambda path, _: path in paths])
    return optim.AdamW(learning_rate=hp["lr"], weight_decay=1e-4)


class Replay:
    """FIFO buffer of accepted samples: old ones age out, so it follows the drift."""

    def __init__(self, size, dim):
        self.x = np.zeros((size, dim), np.float32)
        self.n = self.i = 0

    def add(self, x):
        for row in x:
            self.x[self.i] = row
            self.i = (self.i + 1) % len(self.x)
            self.n = min(self.n + 1, len(self.x))

    def sample(self, rng, k):
        return self.x[rng.integers(0, self.n, min(k, self.n))]


def run_stream(method, policy, seed, args):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 100)
    stream = DriftStream(seed, args.stream, anom_rate=args.anom_rate, drift_at=args.drift_at, kind=args.kind)
    ternary = {"float": None, "bitnet": "bitnet", "latentfree": "latent_free"}[method]
    model = AutoEncoder(32, args.hidden, 4, ternary, tuple(args.float_layers) if ternary else ())
    opt = make_online_optimizer(method, DEFAULTS[method], model)
    step_fn = nn.value_and_grad(model, loss_fn)

    def step(x):
        loss, grads = step_fn(model, mx.array(x))
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)

    # warm-up: a small clean normal set at t = 0; its statistics standardize the whole stream
    warm = stream.manifold(args.warmup, 0)
    mu, sd = warm.mean(0), warm.std(0) + 1e-3
    norm = lambda a: ((a - mu) / sd).astype(np.float32)
    warm = norm(warm)
    replay = Replay(args.replay, 32)
    replay.add(warm)
    for _ in range(args.warmup_epochs):
        perm = rng.permutation(len(warm))
        for i in range(0, len(perm), args.minibatch):
            step(warm[perm[i : i + args.minibatch]])

    recent = deque(maxlen=args.window)
    all_s, all_y, flags, accepted_anom, accepted = [], [], [], 0, 0
    t0 = time.perf_counter()
    for t in range(0, args.stream, args.batch):
        x, y = stream.batch(t, args.batch)
        x = norm(x)
        s = np.array(scores(model, x))  # test ...
        thr = np.quantile(recent, 1 - args.flag_rate) if len(recent) >= 100 else np.inf
        f = s > thr
        recent.extend(s.tolist())
        all_s.append(s)
        all_y.append(y)
        flags.append(f)
        keep = {"static": None, "all": np.ones_like(f), "self": ~f, "oracle": y == 0}[policy]
        if keep is None:
            continue
        replay.add(x[keep])  # ... then train
        accepted += int(keep.sum())
        accepted_anom += int((keep & (y == 1)).sum())
        for _ in range(args.updates):
            step(replay.sample(rng, args.minibatch))
    secs = time.perf_counter() - t0

    s, y, f = np.concatenate(all_s), np.concatenate(all_y), np.concatenate(flags)
    w = args.eval_window
    windows = [auroc(s[i : i + w], y[i : i + w]) for i in range(0, len(s) - w + 1, w)]
    drift = int(args.drift_at * args.stream)
    tp = int((f & (y == 1)).sum())
    return dict(
        method=method, policy=policy, seed=seed,
        auroc=auroc(s, y),
        auroc_windows=windows,
        auroc_first=windows[0],
        auroc_pre_drift=auroc(s[drift - w : drift], y[drift - w : drift]),
        auroc_post_drift=auroc(s[drift : drift + w], y[drift : drift + w]),
        auroc_last=windows[-1],
        precision=tp / max(1, int(f.sum())), recall=tp / max(1, int(y.sum())),
        contamination=accepted_anom / max(1, accepted),
        state_bytes_per_weight=state_bytes_per_weight(model, opt),
        stream_s=secs,
    )


# ---------------------------------------------------------------- reporting


def table(rows, methods, policies, key):
    lines = ["| method | " + " | ".join(policies) + " |", "|---|" + "---:|" * len(policies)]
    for m in methods:
        cells = []
        for p in policies:
            v = [r[key] for r in rows if r["method"] == m and r["policy"] == p]
            cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}" if v else "")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def detail(rows, methods, policies):
    lines = ["| method | policy | first | pre-drift | post-drift | last | precision | recall | contamination |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in methods:
        for p in policies:
            sel = [r for r in rows if r["method"] == m and r["policy"] == p]
            if sel:
                mean = lambda k: np.mean([r[k] for r in sel])
                lines.append(f"| {m} | {p} | {mean('auroc_first'):.3f} | {mean('auroc_pre_drift'):.3f} | "
                             f"{mean('auroc_post_drift'):.3f} | {mean('auroc_last'):.3f} | {mean('precision'):.2f} | "
                             f"{mean('recall'):.2f} | {mean('contamination'):.1%} |")
    return "\n".join(lines)


def plot(rows, methods, policies, args, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # categorical slots 1-4 of the dataviz reference palette, in fixed order (validated; the two
    # light hues are below 3:1 on white, so every line is also labeled at its end)
    colors = {"static": "#2a78d6", "all": "#eb6834", "self": "#1baf7a", "oracle": "#eda100"}
    fig, axes = plt.subplots(1, len(methods), figsize=(4.4 * len(methods), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        ends = []
        for p in policies:
            sel = [r["auroc_windows"] for r in rows if r["method"] == m and r["policy"] == p]
            if not sel:
                continue
            curve = np.mean(sel, axis=0)
            x = (np.arange(len(curve)) + 0.5) * args.eval_window / 1000
            ax.plot(x, curve, color=colors[p], lw=2, label=p, solid_capstyle="round")
            ends.append([curve[-1], p, x[-1]])
        ends.sort()
        for i in range(1, len(ends)):  # keep end labels from overlapping
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
        for y, p, xe in ends:
            ax.annotate(p, (xe, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#444",
                        annotation_clip=False)
        ax.axvline(args.drift_at * args.stream / 1000, color="#444", ls=":", lw=1)
        ax.set_title(m, fontsize=11)
        ax.set_xlabel("samples seen (thousands)")
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
        ax.set_xlim(right=args.stream / 1000 * 1.12)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"AUROC per {args.eval_window} samples")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Online anomaly detection on a drifting stream (dotted: abrupt change)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--stream", type=int, default=24000, help="samples in the stream")
    p.add_argument("--batch", type=int, default=32, help="samples scored per step")
    p.add_argument("--minibatch", type=int, default=128, help="replay samples per update")
    p.add_argument("--updates", type=int, default=4, help="optimizer steps per scored batch")
    p.add_argument("--replay", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=300, help="clean normal samples before the stream")
    p.add_argument("--warmup-epochs", type=int, default=20)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--float-layers", nargs="*", type=int, default=[1, 2])
    p.add_argument("--kind", default="shuffle", choices=["shuffle", "fault"], help="anomaly type")
    p.add_argument("--anom-rate", type=float, default=0.03)
    p.add_argument("--flag-rate", type=float, default=0.05, help="flag the top fraction of recent scores")
    p.add_argument("--window", type=int, default=1000, help="recent scores for the threshold")
    p.add_argument("--drift-at", type=float, default=0.5)
    p.add_argument("--eval-window", type=int, default=2000)
    p.add_argument("--tag", default="main")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--replot", metavar="JSON", help="only redraw the plot of an earlier run's json")
    args = p.parse_args()
    if args.replot:
        saved = json.loads(Path(args.replot).read_text())
        a = argparse.Namespace(**saved["args"])
        plot(saved["rows"], a.methods, a.policies, a, Path(args.replot).with_suffix(".png"))
        return

    rows = []
    for m in args.methods:
        for pol in args.policies:
            for seed in args.seeds:
                r = run_stream(m, pol, seed, args)
                rows.append(r)
                print(f"{m:10s} {pol:7s} seed {seed}: AUROC {r['auroc']:.3f} (first {r['auroc_first']:.3f}, "
                      f"post-drift {r['auroc_post_drift']:.3f}, last {r['auroc_last']:.3f}), "
                      f"contamination {r['contamination']:.1%}, {r['stream_s']:.0f} s", flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"online_{args.tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
    print(f"\n-> {out}\n\nPrequential AUROC over the whole stream (mean ± sd over seeds)\n")
    print(table(rows, args.methods, args.policies, "auroc"))
    print("\nAUROC by phase (windows of %d samples), flags and training contamination (means)\n" % args.eval_window)
    print(detail(rows, args.methods, args.policies))
    if args.plot:
        png = RUNS / f"online_{args.tag}.png"
        plot(rows, args.methods, args.policies, args, png)
        print(f"\nplot -> {png}")


if __name__ == "__main__":
    main()
