"""One row per ties_grid.sh run (runs/q1-tm-tau*-acc*/results.json): fork recall, trit churn, merges.

    uv run python scripts/research_q1/ties_summary.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo (run as a script)
from ternary.paths import RUNS  # noqa: E402
NAME = {"-1": "float32 (published)", "0": "F = 0 (coarse)", "5": "F = 5 (fine)"}
print("| tau | accumulator | fork A / B own recall | moved A / B | both / conflict | ties | ties + heal | task + heal | avg + heal |")
print("|---|---|---|---|---|---|---|---|---|")
for tau in ("0.05", "0.2"):
    for acc in ("-1", "0", "5"):
        p = RUNS / f"q1-tm-tau{tau}-acc{acc}" / "results.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if "results" not in d:
            continue
        r, s = d["results"], d["trit_stats"]

        def m(k):
            x = r.get(k)
            return "-" if x is None else f"{x['recall_a']:.1%} / {x['recall_b']:.1%} ({x['general_loss']:.2f})"

        print(f"| {tau} | {NAME[acc]} | {r['fork A']['recall_a']:.1%} / {r['fork B']['recall_b']:.1%} "
              f"| {s['moved'][0]:.1%} / {s['moved'][1]:.1%} | {s['both_moved']:.1%} / {s['conflict']:.2%} "
              f"| {m('ties')} | {m('ties+heal')} | {m('task+heal')} | {m('avg+heal')} |")
