"""Sampler settings of examples/tri_gen_digits.tern over several seeds (triadic/README.md section 61): every setting
run once per seed (a seed draws both the memory's random codes and the samples), scored by gen_digits.metrics, and
reported as mean +- sd over the seeds.

    guidance   the label guidance sweep: w in {0, 0.5, 1, 2, 4} at sharp 1 and 2, alone (lam 0) and with the
               (label, position) expert (lam 1), beside section 60's settings
    SETTING    any one setting: "mode sharp mix lam [w]"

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
        r = subprocess.run(cmd + args, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"{setting} seed {seed}: {r.stderr[-2000:]}")
        return np.load(Path(d) / "gen.npy"), np.load(Path(d) / "gen_labels.npy")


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
        cell = lambda k, f: f"{np.mean([m[k] for m in ms]):{f}} +- {np.std([m[k] for m in ms], ddof=1) if len(ms) > 1 else 0:{f}}"
        print(f"{st:24s} {cell('acc', '.3f'):>14s} {cell('nearest', '.1f'):>12s} {cell('spread', '.1f'):>12s} "
              f"{cell('rough', '.3f'):>15s}")


if __name__ == "__main__":
    main()
