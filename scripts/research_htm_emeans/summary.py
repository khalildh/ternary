"""Tables for docs/htm.md's e-means section from runs/htm/<tag>.json (scripts/research_htm_emeans/grid.py).

Per detector: window AUROC by the likelihood and by the raw score (mean, 95% t-interval over seeds),
the paired difference to the same mode's default pooler (same seeds), the pooler's code-book churn
(1 - Jaccard of every bucket's winners between probes 500 steps apart) early (steps 0-3000), settled
(3000-12000) and after the change of regime (12000-14000), the step after which it stays < 3%, column
usage entropy, and the pooler's time per 1000 steps.

    uv run python scripts/research_htm_emeans/summary.py [tag]
"""

import json
import sys

import numpy as np

from ternary import paths


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}  # t quantiles


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return f"{v.mean():.3f}"
    h = T975.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.3f} ± {h:.3f}"


def main():
    rows = [r for tag in (sys.argv[1:] or ["emeans"])
            for r in json.loads((paths.RUNS / "htm" / f"{tag}.json").read_text())["rows"]]
    by = {}
    for r in rows:
        by.setdefault(r["detector"], {})[r["seed"]] = r
    dets = list(dict.fromkeys(r["detector"].split(":")[0] for r in rows))
    print("| pooler | AUROC, likelihood | Δ vs default | AUROC, raw | Δ vs default | churn 0-3k | churn 3k-12k | "
          "churn 12k-14k | settled at | entropy | SP s / 1k steps |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in dets:
        base = d.split("/")[0]
        cells = []
        for which in ("likelihood", "raw"):
            me, ref = by[f"{d}:{which}"], by[f"{base}:{which}"]
            seeds = sorted(set(me) & set(ref))
            cells.append(ci([me[s]["auroc"] for s in seeds]))
            cells.append("" if d == base else ci([me[s]["auroc"] - ref[s]["auroc"] for s in seeds]))
        sel = list(by[f"{d}:raw"].values())
        ch = np.array([r["sp"]["churn"] for r in sel])
        every = sel[0]["sp"]["every"]
        seg = lambda a, b: f"{ch[:, a // every : b // every].mean():.1%}"
        # settled: the step after which every code-book change before the change of regime is < 3%
        pre = 12000 // every
        settle = [every * (1 + max([i for i, c in enumerate(row[:pre]) if c >= 0.03], default=-1)) for row in ch]
        st = "never" if np.median(settle) >= 12000 else f"{np.median(settle):.0f}"  # median over seeds
        ent = np.mean([np.mean(r["sp"]["entropy"]) for r in sel])
        secs = np.mean([r["sp_secs"] / r["steps"] * 1000 for r in sel])
        print(f"| {d} | " + " | ".join(cells) + f" | {seg(0, 3000)} | {seg(3000, 12000)} | {seg(12000, 14000)} | "
              f"{st} | {ent:.3f} | {secs:.2f} |")
    print(f"\nseeds: {sorted({r['seed'] for r in rows})}")


if __name__ == "__main__":
    main()
