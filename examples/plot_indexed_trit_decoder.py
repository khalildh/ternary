"""Plot the saved Tern indexed-decoder benchmark; no learning occurs here."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
rows = defaultdict(list)
for line in (ROOT / "examples/indexed_trit_decoder_results.txt").read_text().splitlines():
    if not line.startswith("RESULT "):
        continue
    row = dict(item.split("=", 1) for item in line.split()[1:])
    if row["n"] == "12" and row["loss"] == "0":
        rows[(row["task"], int(row["missing"]))].append(row)

fig, (work, speed) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
names = {"sum3": "mod-3 sum", "copy3": "copy", "product3": "trit product"}
missing = [2, 4, 6]
baseline = [sum(int(r["baseline_candidates"]) for r in rows[("sum3", m)]) for m in missing]
work.plot(missing, baseline, marker="o", color="black", linestyle="--", label="exhaustive")
for task, label in names.items():
    leaves = [sum(int(r["indexed_leaves"]) for r in rows[(task, m)]) for m in missing]
    speedup = [
        sum(int(r["baseline_us"]) for r in rows[(task, m)])
        / sum(int(r["indexed_us"]) for r in rows[(task, m)])
        for m in missing
    ]
    work.plot(missing, leaves, marker="o", label=label)
    speed.plot(missing, speedup, marker="o", label=label)

work.set(xlabel="Missing trit roles", ylabel="Complete tuples visited, 16 cues", yscale="log")
speed.set(xlabel="Missing trit roles", ylabel="Exhaustive time / indexed time")
work.set_title("Complete-tuple work")
speed.set_title("Measured speedup")
speed.axhline(1, color="black", linestyle="--", linewidth=1)
work.grid(alpha=0.25)
speed.grid(alpha=0.25)
work.legend(frameon=False)
fig.suptitle("12 roles, two wrong observed trits, two seeds")
fig.savefig(ROOT / "docs/indexed_trit_decoder_scaling.png", dpi=170)
