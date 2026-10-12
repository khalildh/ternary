"""Run the HTM spatial pooler in tern (examples/htm_sp.tern) and check it bit for bit.

Builds an integer or ternary SpatialPooler (htm/core.py), encodes `--steps` values of the
series as input SDRs, runs the Python pooler with learning, runs the tern program from the same
initial state on the same inputs, and compares the winning columns of every step and the final
trits and accumulators, which must be identical.

    uv run python -m htm.check_tern                       # ternary, 1024 columns, 500 steps
    uv run python -m htm.check_tern --mode int --compiled
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

from .core import ScalarEncoder, SpatialPooler
from .series import make_series

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "data" / "check" / "htm"
PROGRAM = ROOT / "examples" / "htm_sp.tern"


def export(sp, xs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, w=sp.w, acc=sp.acc, pot=sp.pot, prio=sp.prio, xs=xs.astype(np.int8),
             params=np.array([sp.k, sp.floor], np.int64))


def python_run(sp, xs):
    return np.stack([sp.step(x, learn=True) for x in xs])


def run_tern(state, out, compiled):
    t0 = time.perf_counter()
    if compiled:
        subprocess.run(["uv", "run", "python", "-m", "tern.compiler", str(PROGRAM), "--run", "--", str(state), str(out)],
                       check=True, cwd=ROOT)
    else:
        from tern.interp import Interpreter

        Interpreter(out=lambda *_: None, argv=[str(state), str(out)]).run(PROGRAM.read_text())
    secs = time.perf_counter() - t0
    return secs, np.load(out / "tern_winners.npy"), np.load(out / "tern_w.npy"), np.load(out / "tern_acc.npy")


def check(mode, columns, k, steps, seed, out_dir, compiled=False):
    enc = ScalarEncoder()
    xs = np.stack([enc.encode(v) for v in make_series(seed, n=steps).x])
    sp = SpatialPooler(enc.n, columns, k, mode=mode, seed=seed)
    export(sp, xs, out_dir / "state.npz")
    t0 = time.perf_counter()
    win_py = python_run(sp, xs)
    py_secs = time.perf_counter() - t0
    secs, win_tern, w_tern, acc_tern = run_tern(out_dir / "state.npz", out_dir, compiled)
    same_win = np.array_equal(np.sort(win_tern, axis=1), win_py)
    same_w = np.array_equal(w_tern.astype(np.int8), sp.w)
    same_acc = np.array_equal(acc_tern, sp.acc)
    return dict(same_winners=same_win, same_trits=same_w, same_acc=same_acc, tern_s=secs, python_s=py_secs,
                inhibitory=int((sp.w == -1).sum()), connected=int((sp.w == 1).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="ternary", choices=["int", "ternary"])
    p.add_argument("--columns", type=int, default=1024)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compiled", action="store_true", help="native ARM64 build (Apple Silicon)")
    args = p.parse_args()
    r = check(args.mode, args.columns, args.k, args.steps, args.seed, CHECK, args.compiled)
    print(f"{args.mode} spatial pooler, {args.columns} columns, k={args.k}, {args.steps} steps with learning")
    print(f"tern ({'compiled' if args.compiled else 'interpreter'}) {r['tern_s']:.2f} s, Python {r['python_s']:.2f} s")
    print(f"winners identical every step: {r['same_winners']}   final trits identical: {r['same_trits']}   "
          f"accumulators identical: {r['same_acc']}")
    print(f"final synapses: {r['connected']} connected (+1), {r['inhibitory']} inhibitory (-1)")
    raise SystemExit(0 if r["same_winners"] and r["same_trits"] and r["same_acc"] else 1)


if __name__ == "__main__":
    main()
