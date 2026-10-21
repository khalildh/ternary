"""Write an integer hybrid checkpoint with a trit E: E.npy = t << 8 (int16 master; the forward's int8 copy rshr(P, 8)
is t), E.e.npy = round(s 2^32) (int64; real = t s), every other file symlinked from the source step, cfg.npy and
tokenizer.json copied from the source run.

    uv run python -m phase0.trit_e_ckpt SRC_STEP T.npy S.npy DST_STEP
"""
import shutil
import sys
from pathlib import Path

import numpy as np


def write(src, t_path, s_path, dst):
    src, dst = Path(src).resolve(), Path(dst)
    t = np.load(t_path).astype(np.int16)
    s = np.load(s_path).astype(np.float64).reshape(-1)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name in ("E.npy", "E.e.npy"):
            continue
        link = dst / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f)
    np.save(dst / "E.npy", (t << 8).astype(np.int16))
    np.save(dst / "E.e.npy", np.round(s * 2.0**32).astype(np.int64))
    for f in ("cfg.npy", "tokenizer.json"):
        if (src.parent / f).exists():
            shutil.copy(src.parent / f, dst.parent / f)


if __name__ == "__main__":
    write(*sys.argv[1:5])
