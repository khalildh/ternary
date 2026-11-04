"""Fit a healing curve bpb(T) = c + a T^-b (T in tokens) to a run's evals and extrapolate.

    uv run python scripts/research_smol/extrapolate.py RUN [--target 1.0783] [--skip-before 1e6]
    uv run python scripts/research_smol/extrapolate.py runs/smol-int/RUN --int [--floor 0.954]   # the integer trainer

--int: RUN is a hybrid_int_train run; its RUN/log.txt `val STEP TOKENS NATS SECS` lines on data/smol-int (next6's 64
windows, int_data.py: 17862 scored tokens, 70158 bytes) as bpb.

The fit is by least squares in a over a grid of (b, c); the evals of a cosine schedule before its end are
pessimistic (higher lr), so the extrapolation of the intermediate points is conservative, and the final point is shown
apart. Prints the fitted c (the curve's floor), the tokens to reach --target (next6's bpb on the 64 windows) and
float + 0.1 / 0.2."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

FLOAT64 = 0.8520   # float SmolLM2 on the 64 windows


def fit(T, y, floor=None):
    best = None
    cs = [floor] if floor is not None else np.linspace(0.0, min(y) - 1e-3, 400)
    for b in np.linspace(0.02, 1.5, 741):
        for c in cs:
            x = T ** -b
            a = np.dot(x, y - c) / np.dot(x, x)
            r = np.sum((c + a * x - y) ** 2)
            if best is None or r < best[0]:
                best = (r, a, b, c)
    return best


def tokens_to(a, b, c, target):
    return (a / (target - c)) ** (1 / b) if target > c else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--target", type=float, default=1.0783)
    ap.add_argument("--skip-before", type=float, default=1e6)
    ap.add_argument("--floor", type=float, default=FLOAT64,
                    help="c fixed (KL-only distillation cannot pass its teacher: the float model's bpb); -1: free")
    ap.add_argument("--int", action="store_true", help="a hybrid_int_train run (its log.txt)")
    a = ap.parse_args()
    if a.int:
        ev = [ln.split() for ln in open(Path(a.run) / "log.txt") if ln.startswith("val ")]
        ev = [(float(t), float(v) * 17862 / np.log(2) / 70158) for _, _, t, v, _ in ev if float(t) >= a.skip_before]
        T = np.array([t for t, _ in ev])
        y = np.array([v for _, v in ev])
    else:
        recs = [json.loads(x) for x in open(smol.RUNS / "smol" / a.run / "log.jsonl")]
        ev = [r for r in recs if r.get("eval") and r["tokens"] >= a.skip_before]
        T = np.array([r["tokens"] for r in ev], dtype=np.float64)
        y = np.array([r.get("bpb64", r["bpb"]) for r in ev])
    print("points:", ", ".join(f"{t / 1e6:.1f}M {v:.3f}" for t, v in zip(T, y)))
    for name, sel in (("all points", slice(None)), ("without the last point", slice(0, -1))):
        r, A, B, C = fit(T[sel], y[sel], None if a.floor < 0 else a.floor)
        print(f"{name}: bpb = {C:.3f} + {A:.3g} T^-{B:.3f} (rms {np.sqrt(r / len(T[sel])):.4f}); "
              f"at 100M {C + A * 1e8 ** -B:.3f}, 1B {C + A * 1e9 ** -B:.3f}, 2B {C + A * 2e9 ** -B:.3f}; "
              f"tokens to {a.target:.3f}: {tokens_to(A, B, C, a.target):.3g}, to float+0.1: "
              f"{tokens_to(A, B, C, FLOAT64 + 0.1):.3g}, float+0.2: {tokens_to(A, B, C, FLOAT64 + 0.2):.3g}")


if __name__ == "__main__":
    main()
