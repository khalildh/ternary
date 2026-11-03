"""Validation loss of a checkpoint on a fixed small slice of data/next-pile's valid files (docs/weight_space_edit.md):
W windows of L tokens per file at fixed offsets (seed 0), scored exactly by the compiled decoder (hybrid_int_gen
score=: per position the log-probability of the next token from the integer logits). Prints the mean NLL per file.

    uv run python scripts/research_wsp/valloss.py CKPT [--files valid,valid_chat] [--windows 8] [--len 512]

Python, not tern: it spawns the compiled decoder per window (tern has no process builtin).
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ternary.paths import BUILD, DATA, MAIN  # noqa: E402

GEN = next((p for p in (BUILD / "hybrid_int_gen", MAIN / "build" / "hybrid_int_gen") if p.exists()), BUILD / "hybrid_int_gen")
WDIR = ROOT / "runs" / "wsp" / "res" / "valwin"


def windows(name, n, L, bos=False):
    """The windows (bos: <|endoftext|> first, then L - 1 tokens: the start every real prompt has)."""
    a = np.memmap(DATA / "next-pile" / f"{name}.bin", dtype=np.uint32, mode="r")
    rng = np.random.default_rng(0)
    starts = np.sort(rng.integers(0, len(a) - L - 1, n))
    WDIR.mkdir(parents=True, exist_ok=True)
    out = []
    for i, s in enumerate(starts):
        f = WDIR / f"{'bos_' if bos else ''}{name}_{L}_{i}.npy"
        if not f.exists():
            w = np.asarray(a[s:s + L], np.int64)
            np.save(f, np.concatenate([[0], w[:L - 1]]) if bos else w)
        out.append(f)
    return out


def score(ckpt, f, tag):
    pre = WDIR / f"{tag}_{f.stem}"
    r = subprocess.run(["nice", str(GEN), str(ckpt), f"idsfile={f}", f"score={pre}", "tmax=2048"],
                       capture_output=True, text=True, env=dict(os.environ, TERN_DEVICE="cpu", TERN_THREADS="1"))
    lp = np.load(str(pre) + ".npy")
    os.remove(str(pre) + ".npy")
    if os.path.exists(str(pre) + "_int.npy"):
        os.remove(str(pre) + "_int.npy")
    return float(-lp.mean()), len(lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--files", default="valid,valid_chat")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--bos", action="store_true", help="each window starts with <|endoftext|>")
    a = ap.parse_args()
    tag = re.sub(r"\W", "_", a.ckpt)[-60:]
    res = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name in a.files.split(","):
            fs = windows(name, a.windows, a.len, a.bos)
            sc = list(ex.map(lambda f: score(a.ckpt, f, tag), fs))
            res[name] = round(sum(s * n for s, n in sc) / sum(n for _, n in sc), 5)
    print(json.dumps({"ckpt": a.ckpt, "nll": res}))


if __name__ == "__main__":
    main()
