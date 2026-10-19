"""Totals per damage of a wire_grid.sh log (scripts/research_q1/wire_grid.sh): exact / function (test) / flips.

    uv run python scripts/research_q1/wire_summary.py wire_grid.log
"""

import re
import sys
from collections import defaultdict

sec = None
tot = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.0]))  # section -> damage -> exact, ftest, n, dist sum
order = []
for line in open(sys.argv[1]):
    if line.startswith("## "):
        sec = line[3:].strip()
        order.append(sec)
        continue
    m = re.match(r"\| (\w+) \| (k=\d|layer) \| \S+ \| (\d+)/(\d+) \| (\d+)/\d+ \| (\d+)/\d+ \| [^|]+ \| ([\d.]+) \|", line)
    if m and sec:
        _, dmg, ex, n, ftr, fte, dist = m.groups()
        t = tot[sec][dmg]
        t[0] += int(ex)
        t[1] += int(fte)
        t[2] += int(n)
        t[3] += float(dist) * int(n)
dmgs = ["k=1", "k=2", "k=4", "k=8", "layer"]
print("| run | " + " | ".join(dmgs) + " | mean final distance |")
print("|---|" + "---|" * (len(dmgs) + 1))
for s in order:
    cells = [f"{tot[s][d][0]} / {tot[s][d][1]} of {tot[s][d][2]}" for d in dmgs if d in tot[s]]
    n = sum(tot[s][d][2] for d in dmgs)
    dist = sum(tot[s][d][3] for d in dmgs) / max(n, 1)
    print(f"| `{s}` | " + " | ".join(cells) + f" | {dist:.1f} |")
