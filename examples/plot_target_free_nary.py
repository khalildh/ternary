"""Plot saved Tern measurements; this script does not train or score the memory."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
rows = defaultdict(list)
for line in (ROOT / "examples/target_free_nary_memory_results.txt").read_text().splitlines():
    if not line.startswith("QUERY "):
        continue
    row = dict(field.split("=", 1) for field in line.split()[1:])
    if row["n"] == "16" and row["errors"] == "2" and row["loss"] == "0":
        rows[(row["task"], int(row["missing"]))].append(row)

fig, (quality, cost) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for task in ("parity", "copy", "exception"):
    missing = sorted(m for name, m in rows if name == task)
    f1_values = []
    time_values = []
    for m in missing:
        group = rows[(task, m)]
        tp = sum(int(r["tp"]) for r in group)
        fp = sum(int(r["fp"]) for r in group)
        fn = sum(int(r["fn"]) for r in group)
        f1_values.append(2 * tp / (2 * tp + fp + fn))
        time_values.append(
            sum(int(r["inference_us"]) for r in group)
            / sum(int(r["queries"]) for r in group)
            / 1000
        )
    quality.plot(missing, f1_values, marker="o", label=task)
    cost.plot(missing, time_values, marker="o", label=task)

quality.set(xlabel="Missing roles", ylabel="All-answer F1", ylim=(0.75, 1.03))
cost.set(xlabel="Missing roles", ylabel="Query time per cue (ms)", yscale="log")
quality.set_title("Answer-set quality")
cost.set_title("Bounded-search cost")
quality.grid(alpha=0.25)
cost.grid(alpha=0.25)
quality.legend(frameon=False)
fig.suptitle("16-role memory, two wrong observed bits, two seeds")
fig.savefig(ROOT / "docs/target_free_nary_scaling.png", dpi=170)
