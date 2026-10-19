"""SAM on scikit-learn's 8x8 digits (examples/sam.tern, docs/sam.md): writes the data as .npy files and runs the
tern program in every mode, or the numpy reference (sam/ref.py) with --ref.

    uv run --with scikit-learn python -m sam.digits [--modes sam,bp,fa,kp] [--epochs 60] [--hidden 64,64]
        [--widen 1] [--lr 0.005] [--seed 1] [--trits] [--compiled] [--ref] [--out runs/sam]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from sam import ref

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "sam.tern"


def write_data(out):
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xte, yte = ref.digits()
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
    ap.add_argument("--compiled", action="store_true", help="build examples/sam.tern natively")
    ap.add_argument("--ref", action="store_true", help="run the numpy reference instead of tern")
    ap.add_argument("--out", default=str(ROOT / "runs" / "sam"))
    a = ap.parse_args()
    out = Path(a.out)
    data = write_data(out)
    cmd = [sys.executable, "-m", "tern", str(PROG)]
    if a.compiled:
        from tern.compiler import build

        exe = str(out / "sam")
        build(PROG.read_text(), exe, str(PROG))
        cmd = [exe]
    for mode in a.modes.split(","):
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
