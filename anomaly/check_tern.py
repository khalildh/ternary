"""Run a trained latent-free anomaly detector in tern and check it against the Python model.

Trains `latentfree` on one split (default: digits, normal digit 0; `--task synth` needs no
scikit-learn), exports its trits, layer scales and the standardized test set to
data/check/anomaly/model.npz, runs examples/anomaly_score.tern (interpreter, or `--compiled`),
and compares the scores with

- `reference_scores`: the same float64 arithmetic in numpy (should agree to rounding, ~1e-12);
- the MLX model in fp32: most scores agree to ~1e-6 relative; a few differ by up to ~1e-2,
  where fp32 vs float64 rounding moves an int8 activation by one step and that propagates;

and the AUROC of all three.

    uv run --with scikit-learn python -m anomaly.check_tern
    uv run python -m anomaly.check_tern --task synth --compiled
"""

import argparse
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from phase0.model import EPS

from .data import TASKS
from .model import scores
from .run import DEFAULTS, auroc, train

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "data" / "check" / "anomaly"
PROGRAM = ROOT / "examples" / "anomaly_score.tern"


def export(model, x, path):
    arrays = {f"w{i}": np.array(l.weight).astype(np.int8) for i, l in enumerate(model.layers)}
    arrays["scales"] = np.array([l.scale.item() for l in model.layers], np.float64)
    arrays["x"] = np.asarray(x, np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return arrays


def reference_scores(arrays):
    """examples/anomaly_score.tern in numpy (float64, round half to even like tern's cast)."""
    x0 = h = arrays["x"]
    for i in range(4):
        s = (127.0 / np.maximum(np.abs(h).max(axis=1), EPS))[:, None]
        q = np.clip(np.rint(h * s), -128, 127).astype(np.int64)
        h = (q @ arrays[f"w{i}"].astype(np.int64).T).astype(np.float64) * (arrays["scales"][i] / s)
        if i in (0, 2):
            h = np.maximum(h, 0.0)
    d = h - x0
    return (d * d).sum(axis=1) / x0.shape[1]


def run_tern(model_path, out_path, compiled):
    t0 = time.perf_counter()
    if compiled:
        subprocess.run(["uv", "run", "python", "-m", "tern.compiler", str(PROGRAM), "--run", "--",
                        str(model_path), str(out_path)], check=True, cwd=ROOT)
    else:
        from tern.interp import Interpreter

        Interpreter(argv=[str(model_path), str(out_path)]).run(PROGRAM.read_text())
    return time.perf_counter() - t0, np.load(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="digits", choices=list(TASKS))
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--compiled", action="store_true", help="native ARM64 build (Apple Silicon)")
    args = p.parse_args()

    split = TASKS[args.task](seed=0)[args.split]
    model, _, _ = train("latentfree", split, args.hidden, DEFAULTS["latentfree"], 0, args.epochs)
    model_path, out_path = CHECK / "model.npz", CHECK / "tern_scores.npy"
    arrays = export(model, split.test, model_path)

    secs, s_tern = run_tern(model_path, out_path, args.compiled)
    s_ref = reference_scores(arrays)
    s_mlx = np.array(scores(model, split.test))

    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
    print(f"{split.name}: {len(s_tern)} samples, tern ({'compiled' if args.compiled else 'interpreter'}) {secs:.2f} s")
    med = float(np.median(np.abs(s_tern - s_mlx) / np.maximum(np.abs(s_mlx), 1e-12)))
    print(f"max rel diff  tern vs numpy reference: {rel(s_tern, s_ref):.2e}   "
          f"tern vs MLX fp32: {rel(s_tern, s_mlx):.2e} (median {med:.1e})")
    a_tern, a_ref, a_mlx = (auroc(s, split.labels) for s in (s_tern, s_ref, s_mlx))
    print(f"AUROC  tern {a_tern:.4f}   numpy {a_ref:.4f}   MLX {a_mlx:.4f}")
    ok = rel(s_tern, s_ref) < 1e-9 and abs(a_tern - a_mlx) < 1e-3
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
