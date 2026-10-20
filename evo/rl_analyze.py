"""Tables for docs/neuroevolution.md round 6 from runs/evo/rl_*.json (evo/rl.py).

Per task and method: the final greedy return (mean ± sd, per seed), how many seeds learned, and the wall
clock and environment steps until the evaluated return first reached the task's threshold.

    uv run python evo/rl_analyze.py
"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the repo (run as a script)
from ternary.paths import RUNS  # noqa: E402
THRESH = {"cartpole": 475.0, "acrobot": -150.0, "mountaincar": -150.0,   # "learned" / "solved"
          # harder MountainCar: the energy-pumping policy's return + 30 (-181 and -200 at 400 steps)
          "mountaincar-p0.0007-T400": -210.0, "mountaincar-p0.0005-T400": -230.0}


def main():
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RUNS, "evo", "rl_*.json"))):
        r = json.load(open(p))
        runs[(r["env"], r["method"] + r["settings"]["tag"])].append(r)
    for env in THRESH:
        keys = sorted(k for k in runs if k[0] == env)
        if not keys:
            continue
        th = THRESH[env]
        print(f"\n{env} (threshold {th:g})\n")
        print("| method | seeds | final return (mean ± sd) | per seed | reached | time to threshold | env steps to threshold |")
        print("|---|---|---|---|---|---|---|")
        for k in keys:
            rs = sorted(runs[k], key=lambda r: r["seed"])
            f = np.array([r["final"] for r in rs])
            hit = [next((c for c in r["curve"] if c["ret"] >= th), None) for r in rs]
            ok = [h for h in hit if h is not None]
            t = f"{np.median([h['t'] for h in ok]):.0f} s" if ok else "-"
            st = f"{np.median([h['env_steps'] for h in ok]):.3g}" if ok else "-"
            per = " / ".join(f"{x:.1f}" for x in f)
            print(f"| {k[1]} | {len(rs)} | {f.mean():.1f} ± {f.std(ddof=1) if len(rs) > 1 else 0:.1f} | {per} "
                  f"| {len(ok)} / {len(rs)} | {t} | {st} |")
    print("\n(time and env steps to threshold: medians over the seeds that reached it, at the 10 s evaluations)")


if __name__ == "__main__":
    main()
