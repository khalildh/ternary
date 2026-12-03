"""Plot the saved Tern trit-role experiment; no learning or scoring happens here."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
rows = defaultdict(list)
for line in (ROOT / "examples/target_free_trit_memory_results.txt").read_text().splitlines():
    if not line.startswith("QUERY "):
        continue
    row = dict(item.split("=", 1) for item in line.split()[1:])
    if row["errors"] == "2" and row["loss"] == "0":
        rows[(row["task"], int(row["n"]), int(row["missing"]))].append(row)

fig, (quality, cost) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
labels = {"sum3": "mod-3 sum", "copy3": "copy", "product3": "trit product", "random3": "random"}
for task in labels:
    missing = sorted(m for name, n, m in rows if name == task and n == 8)
    f1 = []
    for m in missing:
        group = rows[(task, 8, m)]
        tp = sum(int(r["tp"]) for r in group)
        fp = sum(int(r["fp"]) for r in group)
        fn = sum(int(r["fn"]) for r in group)
        f1.append(2 * tp / (2 * tp + fp + fn))
    quality.plot(missing, f1, marker="o", label=labels[task])

for task in ("sum3", "copy3", "product3"):
    missing = sorted(m for name, n, m in rows if name == task and n == 12)
    milliseconds = []
    for m in missing:
        group = rows[(task, 12, m)]
        milliseconds.append(
            sum(int(r["inference_us"]) for r in group)
            / sum(int(r["queries"]) for r in group)
            / 1000
        )
    cost.plot(missing, milliseconds, marker="o", label=labels[task])

quality.set(xlabel="Missing trit roles", ylabel="All-answer F1", ylim=(0.45, 1.03))
cost.set(xlabel="Missing trit roles", ylabel="Inference time per cue (ms)", yscale="log")
quality.set_title("8-role answer sets")
cost.set_title("12-role bounded search")
quality.grid(alpha=0.25)
cost.grid(alpha=0.25)
quality.legend(frameon=False)
fig.suptitle("True trit roles, two wrong observed values, two seeds")
fig.savefig(ROOT / "docs/target_free_trit_scaling.png", dpi=170)
