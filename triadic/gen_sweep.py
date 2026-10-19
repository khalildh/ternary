"""Sampler settings of examples/tri_gen_digits.tern over several seeds (triadic/README.md section 61): every setting
run once per seed (a seed draws both the memory's random codes and the samples), scored by gen_digits.metrics, and
reported as mean +- sd over the seeds.

    guidance   the label guidance sweep: w in {0, 0.5, 1, 2, 4} at sharp 1 and 2, alone (lam 0) and with the
               (label, position) expert (lam 1), beside section 60's settings
    SETTING    any one setting: "mode sharp mix lam [w]"
    nll        the guided model's held-out loss from exact counts (no memory, no sampling): nats per pixel of the
               real held-out digits (teacher forcing) for w from -0.75 to 4, lam 0 and 1; and the bracket's mean at
               the true value by the labelled context's count

    uv run --with scikit-learn python -m triadic.gen_sweep guidance --out runs/gen_digits --seeds 1,2,3
    uv run --with scikit-learn python -m triadic.gen_sweep "full 1 0 1 1" --seeds 11,12,13

Needs OUT from `gen_digits prep`. Compiles the program once into build/ (or `--interp`); `--jobs` runs at once.
Appends one JSON line per run to OUT/sweep.jsonl.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from triadic.gen_digits import classifier, metrics

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "tri_gen_digits.tern"


def guidance_settings():
    out = ["full 1 0 0", "full 2 0 0", "full 1 0 1", "full 2 0 1"]                    # section 60 (no w)
    for lam in (0, 1):
        for sharp in (1, 2):
            out += [f"full {sharp} 0 {lam} {w}" for w in (0, 0.5, 1, 2, 4)]
    return out


def run_one(cmd, out, setting, seed, samples, timeout):
    mode, rest = setting.split()[0], setting.split()[1:]
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(Path(out) / "table.npy", d)
        args = [d, mode, str(samples), "0", str(seed)] + rest
        r = subprocess.run(cmd + args, capture_output=True, text=True, timeout=timeout, cwd=ROOT, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"{setting} seed {seed}: {r.stderr[-2000:]}")
        return np.load(Path(d) / "gen.npy"), np.load(Path(d) / "gen_labels.npy")


def guidance_nll(alpha=0.1):
    """exact counts, the tern program's back-off: where (label, position, neighbours) is unseen, (label, position)
    against (position)"""
    from collections import Counter

    from sklearn.datasets import load_digits

    from triadic.gen_digits import EDGE, load

    q, y = load()
    X, Y = load_digits(return_X_y=True)
    te = np.random.default_rng(0).permutation(len(X))[: int(len(X) * 0.33)]
    qt, yt = np.digitize(X[te], [4.5, 10.5]), Y[te]

    def ctxs(img, lab):
        g = img.reshape(8, 8)
        for r in range(8):
            for c in range(8):
                nb = (g[r, c - 1] if c else EDGE, g[r - 1, c] if r else EDGE, g[r - 1, c - 1] if r and c else EDGE)
                yield (int(lab), r * 8 + c) + tuple(int(t) for t in nb), int(g[r, c])

    cnt = {k: Counter() for k in ("c", "u", "lp", "p")}
    for img, lab in zip(q, y):
        for k, v in ctxs(img, lab):
            for name, key in (("c", k), ("u", k[1:]), ("lp", k[:2]), ("p", k[1:2])):
                cnt[name][key + (v,)] += 1

    def logp(name, key):
        f = np.array([cnt[name][key + (v,)] for v in range(3)], float)
        return np.log((f + alpha) / (f.sum() + 3 * alpha)), f.sum()

    rows = []
    for img, lab in zip(qt, yt):
        for k, v in ctxs(img, lab):
            c, n_c = logp("c", k)
            u, _ = logp("u", k[1:])
            lp, _ = logp("lp", k[:2])
            if n_c < 0.5:
                c, u = lp, logp("p", k[1:2])[0]
            rows.append((c, u, lp, v, n_c))
    c, u, lp, v, n_c = (np.array(z) for z in zip(*rows))

    def nll(L):
        L = L - np.logaddexp.reduce(L, 1, keepdims=True)
        return -L[np.arange(len(v)), v].mean()

    print(f"held-out nats per pixel, exact counts, {len(qt)} real held-out digits")
    for lam in (0, 1):
        print(f"lam {lam}: " + "  ".join(f"w {w:g}: {nll(c + w * (c - u) + lam * lp):.3f}"
                                        for w in (-0.75, -0.5, -0.25, 0, 0.5, 1, 2, 4)))
    br = (c - u)[np.arange(len(v)), v]
    for lo, hi, name in ((-1, 0.5, "unseen (back-off)"), (0.5, 2.5, "1-2"), (2.5, 10.5, "3-10"), (10.5, 1e9, "11+")):
        m = (n_c > lo) & (n_c <= hi)
        print(f"labelled context count {name}: {m.mean():.3f} of pixels, bracket at the true value {br[m].mean():+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what")
    ap.add_argument("--out", default="runs/gen_digits")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--interp", action="store_true", help="run the interpreter, not a compiled binary")
    ap.add_argument("--timeout", type=float, default=1200)
    a = ap.parse_args()
    if a.what == "nll":
        return guidance_nll()
    settings = guidance_settings() if a.what == "guidance" else [a.what]
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.interp:
        cmd = [sys.executable, "-m", "tern", str(PROG)]
    else:
        from tern.compiler import build

        exe = ROOT / "build" / "tri_gen_digits"
        exe.parent.mkdir(exist_ok=True)
        build(PROG.read_text(), str(exe), str(PROG))
        cmd = ["perl", "-e", f"alarm {int(a.timeout)}; exec @ARGV", str(exe)]
    q, y = np.load(Path(a.out) / "train.npy"), np.load(Path(a.out) / "train_labels.npy")
    clf = classifier(q, y)
    jobs = [(st, sd) for st in settings for sd in seeds]
    with ThreadPoolExecutor(a.jobs) as ex:
        gens = list(ex.map(lambda j: run_one(cmd, a.out, j[0], j[1], a.samples, a.timeout), jobs))
    res = {}
    with open(Path(a.out) / "sweep.jsonl", "a") as f:
        for (st, sd), (g, gl) in zip(jobs, gens):
            m = metrics(g, gl, q, y, clf)
            res.setdefault(st, []).append(m)
            f.write(json.dumps({"setting": st, "seed": sd, **m}) + "\n")
    print(f"seeds {seeds}, {a.samples} samples per label; mean +- sd over seeds")
    print(f"{'mode sharp mix lam [w]':24s} {'accuracy':>14s} {'nearest':>12s} {'spread':>12s} {'roughness':>15s}")
    for st, ms in res.items():
        def cell(k, f, ms=ms):
            sd = np.std([m[k] for m in ms], ddof=1) if len(ms) > 1 else 0
            return f"{np.mean([m[k] for m in ms]):{f}} +- {sd:{f}}"

        print(f"{st:24s} {cell('acc', '.3f'):>14s} {cell('nearest', '.1f'):>12s} {cell('spread', '.1f'):>12s} "
              f"{cell('rough', '.3f'):>15s}")


if __name__ == "__main__":
    main()
