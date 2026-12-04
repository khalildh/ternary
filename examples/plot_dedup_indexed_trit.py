"""Plot saved Tern semantic-dedup measurements; no learning occurs here."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
models = defaultdict(list)
results = defaultdict(list)
for line in (ROOT / "examples/dedup_indexed_trit_results.txt").read_text().splitlines():
    row = dict(item.split("=", 1) for item in line.split()[1:])
    if line.startswith("MODEL "):
        if row["task"] == "copy3":
            models[(int(row["n"]), row["variant"])].append(row)
    elif row["task"] == "copy3" and row["loss"] == "0":
        results[(int(row["n"]), int(row["missing"]), row["variant"])].append(row)

arities = [8, 10, 12, 16]
fig, (storage, speed) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
old_bytes = [sum(int(r["index_bytes"]) for r in models[(n, "original")]) / 2 for n in arities]
new_bytes = [sum(int(r["index_bytes"]) for r in models[(n, "dedup")]) / 2 for n in arities]
storage.bar([n - 0.45 for n in arities], old_bytes, width=0.9, label="original")
storage.bar([n + 0.45 for n in arities], new_bytes, width=0.9, label="deduplicated")
ratios = []
for n in arities:
    missing = 6 if n == 12 else 4
    before = sum(int(r["indexed_us"]) for r in results[(n, missing, "original")])
    after = sum(int(r["indexed_us"]) for r in results[(n, missing, "dedup")])
    ratios.append(before / after)
speed.plot(arities, ratios, marker="o", color="tab:green")
speed.axhline(1, color="black", linestyle="--", linewidth=1)

storage.set(xlabel="Trit roles", ylabel="Added logical index bytes", xticks=arities)
speed.set(xlabel="Trit roles", ylabel="Indexed time before / after", xticks=arities)
storage.set_title("Compiled copy index")
speed.set_title("Measured query speedup")
storage.legend(frameon=False)
storage.grid(axis="y", alpha=0.25)
speed.grid(alpha=0.25)
fig.suptitle("Remove affine-implied local copy factors, two seeds")
fig.savefig(ROOT / "docs/dedup_indexed_trit.png", dpi=170)
