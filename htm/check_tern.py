"""Run HTM in tern and check it bit for bit against htm/core.py.

Default: the whole detector, examples/htm.tern (encoder, spatial pooler, temporal memory,
anomaly likelihood, all learning online) on `--steps` values of the series, against
htm.core.HTM on the same values: every raw anomaly score and likelihood, and the final synapses
of the temporal memory and the spatial pooler, must be identical.

`--sp-only`: examples/htm_sp.tern, the spatial pooler alone from an exported initial state
(winning columns of every step, final trits and accumulators).

    uv run python -m htm.check_tern                              # ternary / ternary, 1024 columns, 300 steps
    uv run python -m htm.check_tern --sp int --tm int --steps 2000 --compiled
    uv run python -m htm.check_tern --sp int --tm int --sp-options learn=emeans,batch=auto   # the e-means pooler
    uv run python -m htm.check_tern --sp-only --mode int
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from .core import ScalarEncoder, SpatialPooler
from .series import make_series

CHECK = ROOT / "data" / "check" / "htm"
PROGRAM = ROOT / "examples" / "htm_sp.tern"
FULL = ROOT / "examples" / "htm.tern"


def export(sp, xs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, w=sp.w, acc=sp.acc, pot=sp.pot, prio=sp.prio, xs=xs.astype(np.int8),
             params=np.array([sp.k, sp.floor], np.int64))


def python_run(sp, xs):
    return np.stack([sp.step(x, learn=True) for x in xs])


def run_program(program, argv, compiled):
    t0 = time.perf_counter()
    if compiled:  # the executable goes to a temporary directory, not next to the program in examples/
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / program.stem
            subprocess.run([sys.executable, "-m", "tern.compiler", str(program), "-o", str(exe), "--run", "--",
                            *map(str, argv)], check=True, cwd=ROOT, timeout=1800)
    else:
        from tern.interp import Interpreter

        Interpreter(out=lambda *_: None, argv=[str(a) for a in argv]).run(program.read_text())
    return time.perf_counter() - t0


def run_tern(state, out, compiled):
    secs = run_program(PROGRAM, [state, out], compiled)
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


def tern_sp_args(sp):
    """The pooler's learning rule as examples/htm.tern's optional arguments (the tern program has the
    default constants, no boosting, and the e-means rule without annealing)."""
    if sp.boost or getattr(sp, "anneal", False) or (sp.INC, sp.DEC, sp.TAU) != (5, 1, 10):
        raise ValueError("examples/htm.tern: boosting, annealing and other constants are Python only")
    return ["emeans", sp.B, sp.shift] if sp.rule == "emeans" else []


def check_full(sp_mode, tm_mode, steps, seed, out_dir, columns=1024, k=20, cells=8, compiled=False, sp_kw=None):
    from .core import HTM

    x = make_series(seed, n=steps).x
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "values.npy", x)
    h = HTM(sp_mode, tm_mode, columns=columns, k=k, cells=cells, seed=seed, sp_kw=sp_kw)
    t0 = time.perf_counter()
    py = np.array([h.step(float(v)) for v in x])
    py_secs = time.perf_counter() - t0
    secs = run_program(FULL, [out_dir / "values.npy", out_dir, sp_mode, tm_mode, seed, columns, k, cells,
                              *tern_sp_args(h.sp)], compiled)
    load = lambda name: np.load(out_dir / f"tern_{name}.npy")
    tm = h.tm
    n = tm.n_syn
    same_syn = (len(load("syn_w")) == n and np.array_equal(load("syn_w"), tm.syn_w[:n])
                and np.array_equal(load("syn_acc"), tm.syn_acc[:n])
                and np.array_equal(load("syn_alive").astype(bool), tm.syn_alive[:n])
                and np.array_equal(load("syn_pre"), tm.syn_pre[:n]))
    return dict(same_raw=np.array_equal(load("raw"), py[:, 0]), same_lik=np.array_equal(load("lik"), py[:, 1]),
                same_synapses=same_syn, same_sp=np.array_equal(load("sp_w").astype(np.int8), h.sp.w),
                tern_s=secs, python_s=py_secs, mean_raw=float(py[:, 0].mean()), **tm.stats())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sp", default="ternary", choices=["int", "ternary"])
    p.add_argument("--tm", default="ternary", choices=["int", "ternary"])
    p.add_argument("--sp-only", action="store_true")
    p.add_argument("--mode", default="ternary", choices=["int", "ternary"], help="--sp-only: the pooler's mode")
    p.add_argument("--columns", type=int, default=1024)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compiled", action="store_true", help="native ARM64 build (Apple Silicon)")
    p.add_argument("--sp-options", default="", help="the whole detector: pooler options as in htm.run, "
                   "e.g. learn=emeans,batch=auto (n_hint defaults to --steps)")
    args = p.parse_args()
    if not args.sp_only:
        from .run import parse_sp_options

        sp_kw = parse_sp_options(args.sp_options)
        if sp_kw.get("learn") == "emeans":
            sp_kw.setdefault("n_hint", args.steps)
        r = check_full(args.sp, args.tm, args.steps, args.seed, CHECK, args.columns, args.k, compiled=args.compiled,
                       sp_kw=sp_kw)
        print(f"HTM {args.sp} / {args.tm} {args.sp_options}, {args.columns} columns, {args.steps} steps, learning online")
        print(f"tern ({'compiled' if args.compiled else 'interpreter'}) {r['tern_s']:.1f} s, Python {r['python_s']:.1f} s")
        print(f"raw anomaly identical every step: {r['same_raw']}   likelihood identical: {r['same_lik']}   "
              f"final TM synapses identical: {r['same_synapses']}   final SP trits identical: {r['same_sp']}")
        print(f"{r['segments']} segments, {r['synapses']} synapses ({r['connected']} connected, "
              f"{r['inhibitory']} inhibitory); mean raw anomaly {r['mean_raw']:.3f}")
        ok = r["same_raw"] and r["same_lik"] and r["same_synapses"] and r["same_sp"]
        raise SystemExit(0 if ok else 1)
    r = check(args.mode, args.columns, args.k, args.steps, args.seed, CHECK, args.compiled)
    print(f"{args.mode} spatial pooler, {args.columns} columns, k={args.k}, {args.steps} steps with learning")
    print(f"tern ({'compiled' if args.compiled else 'interpreter'}) {r['tern_s']:.2f} s, Python {r['python_s']:.2f} s")
    print(f"winners identical every step: {r['same_winners']}   final trits identical: {r['same_trits']}   "
          f"accumulators identical: {r['same_acc']}")
    print(f"final synapses: {r['connected']} connected (+1), {r['inhibitory']} inhibitory (-1)")
    raise SystemExit(0 if r["same_winners"] and r["same_trits"] and r["same_acc"] else 1)


if __name__ == "__main__":
    main()
