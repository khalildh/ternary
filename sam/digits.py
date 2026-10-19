"""SAM on scikit-learn's 8x8 digits (examples/sam.tern, docs/sam.md): writes the data as .npy files and runs the
tern program in every mode, or the numpy reference (sam/ref.py) with --ref. --int: the integer-only program
(examples/sam_int.tern, spec sam/intref.py; modes sam, bp, fa) on the pixels as int8.

    uv run --with scikit-learn python -m sam.digits [--modes sam,bp,fa,kp] [--epochs 60] [--hidden 64,64]
        [--widen 1] [--lr 0.005] [--seed 1] [--trits] [--int] [--compiled] [--ref] [--out runs/sam]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from sam import intref, ref

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "sam.tern"
PROG_INT = ROOT / "examples" / "sam_int.tern"
INT_SETTINGS = {"sam": (3000, 2), "bp": (1500, 6), "fa": (6000, 6)}   # eta, step: chosen on a validation split


def write_data(out, ints=False):
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xte, yte = intref.digits_int() if ints else ref.digits()
    if ints:
        xtr, xte = xtr.astype(np.int8), xte.astype(np.int8)
    paths = [out / f for f in ("xtr.npy", "ytr.npy", "xte.npy", "yte.npy")]
    for p, a in zip(paths, (xtr, ytr, xte, yte)):
        np.save(p, a)
    return [str(p) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="sam,bp,fa,kp")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", default="64,64")
    ap.add_argument("--widen", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trits", action="store_true", help="ternary weights, trained by the trit update")
    ap.add_argument("--int", action="store_true", help="the integer-only program (modes sam, bp, fa)")
    ap.add_argument("--compiled", action="store_true", help="build examples/sam.tern natively")
    ap.add_argument("--ref", action="store_true", help="run the numpy reference instead of tern")
    ap.add_argument("--out", default=str(ROOT / "runs" / "sam"))
    a = ap.parse_args()
    out = Path(a.out)
    data = write_data(out, a.int)
    prog = PROG_INT if a.int else PROG
    cmd = [sys.executable, "-m", "tern", str(prog)]
    if a.compiled:
        from tern.compiler import build

        exe = str(out / prog.stem)
        build(prog.read_text(), exe, str(prog))
        cmd = [exe]
    modes = a.modes.split(",")
    if a.int:
        modes = [m for m in modes if m in INT_SETTINGS]
    for mode in modes:
        if a.int:
            eta, step = INT_SETTINGS[mode]
            if a.ref:
                xtr, ytr, xte, yte = intref.digits_int()
                cfg = intref.Config(mode=mode, hidden=[int(h) for h in a.hidden.split(",")], eta=eta, step=step,
                                    seed=a.seed)
                intref.train(cfg, xtr, ytr, xte, yte, a.epochs)
            else:
                subprocess.run(cmd + data + [mode, str(a.epochs), a.hidden, str(a.seed), str(eta), "100", str(step)],
                               check=True, cwd=ROOT)
            continue
        if a.ref:
            xtr, ytr, xte, yte = ref.digits()
            cfg = ref.Config(mode=mode, hidden=[int(h) for h in a.hidden.split(",")], widen=a.widen, lr=a.lr,
                             seed=a.seed, trits=a.trits)
            net, _ = ref.train(cfg, xtr, ytr, xte, yte, a.epochs)
            print(f"{mode} bp cosines {net.bp_cosines(xte[:128], yte[:128])}")
            if mode == "sam":
                print(f"{mode} interstream mismatch {net.mismatch()}")
            continue
        args = data + [mode, str(a.epochs), a.hidden, str(a.widen), repr(a.lr), str(a.seed), "1" if a.trits else "0"]
        subprocess.run(cmd + args, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
