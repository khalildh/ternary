"""Tables for docs/neuroevolution.md from runs/evo/*_test_s*.json.

    uv run python evo/analyze.py            # main table (methods at the default width)
    uv run python evo/analyze.py --tag _h1024
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the repo (run as a script)
from ternary.paths import RUNS  # noqa: E402
ORDER = ["float-adam", "ste-adam", "lf", "es-lowrank", "es-trit", "es-block", "ga", "int-es"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    runs = defaultdict(list)
    for p in glob.glob(os.path.join(RUNS, "evo", f"*{args.tag}_test_s*.json")):
        r = json.load(open(p))
        name = os.path.basename(p).split("_test_")[0]
        if args.tag == "" and name not in ORDER:
            continue
        runs[name].append(r)
    print("| method | seeds | test accuracy (mean ± sd) | steps | examples forwarded | backward |")
    print("|---|---|---|---|---|---|")
    for m in sorted(runs, key=lambda k: (ORDER.index(k.split("_")[0]) if k.split("_")[0] in ORDER else 99, k)):
        rs = runs[m]
        acc = np.array([r["final"] for r in rs]) * 100
        steps = np.mean([r.get("steps", r.get("gens", 0)) for r in rs])
        fwd = np.mean([r["fwd"] for r in rs])
        bwd = np.mean([r.get("bwd", 0) for r in rs])
        print(f"| {m} | {len(rs)} | {acc.mean():.2f} ± {acc.std(ddof=1) if len(rs) > 1 else 0:.2f} | {steps:,.0f} "
              f"| {fwd:.3g} | {bwd:.3g} |")


if __name__ == "__main__":
    main()
