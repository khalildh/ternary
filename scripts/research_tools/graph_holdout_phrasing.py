"""Which held-out phrasings fail (docs/tools_unified.md "M5b"; usage: graph_holdout_phrasing.py ROWS.json CASES.json): per held-out item of the table (op phrases, frames, connectives, reference
wordings, the list format) the answer-right rate of the eval cases whose question contains it, against the cases
of the same family / length without it."""
import json
import re
import sys
from collections import defaultdict

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tfs import graphs as G  # noqa: E402
from tfs import tooleval as TE  # noqa: E402

rows = {r["id"]: r for r in json.load(open(sys.argv[1]))}
cases = json.load(open(sys.argv[2]))
T = G.TABLE


def rx(tmpl):
    s = re.escape(tmpl)
    for k in ("a", "b", "xs", "k", "n", "q", "j", "np", "imp", "Imp", "C", "c"):
        s = s.replace(re.escape("{" + k + "}"), r".+?")
    return re.compile(s, re.I)


items = []
for key, o in T["ops"].items():
    for m, ph in o["holdout"]:
        items.append((f"op {key}: {ph}", rx(ph)))
for kind, f in T["frames"].items():
    if "holdout" in f:
        for ph in f["holdout"]:
            core = ph.replace("{C}", "").replace("{c}", "").replace("{Imp}", "").replace("{imp}", "").replace("{np}", "").strip(" ,.")
            if len(core) >= 4:
                items.append((f"frame {kind}: {ph}", rx(core)))
for c in T["connectives"]["holdout"]:
    items.append((f"connective: {c}", re.compile(r"\b" + re.escape(c) + r"\b", re.I)))
for kind, r in T["refs"].items():
    for ph in r["holdout"]:
        items.append((f"ref {kind}: {ph}", rx(ph)))
items.append(("list format (a, b, c)", re.compile(r"(?<![a-z])\(\d")))
train_sets = {k for k, _ in items}
stats = defaultdict(lambda: [0, 0])
for c in cases:
    r = rows[c["id"]]
    if "heldout_phrasing" not in c["family"]:
        continue
    for name, p in items:
        if p.search(c["text"]):
            stats[name][0] += r["answer_ok"]
            stats[name][1] += 1
base = [r["answer_ok"] for c in cases for r in [rows[c["id"]]] if "train_phrasing" in c["family"]]
print(f"train_phrasing families: {100 * sum(base) / len(base):.1f}% ({len(base)})")
hp = [r["answer_ok"] for c in cases for r in [rows[c["id"]]] if "heldout_phrasing" in c["family"]]
print(f"heldout_phrasing families: {100 * sum(hp) / len(hp):.1f}% ({len(hp)})")
print("\nper held-out item (answer right / cases containing it, heldout_phrasing families):")
for name, (k, n) in sorted(stats.items(), key=lambda kv: (kv[1][0] / max(kv[1][1], 1))):
    if n >= 5:
        print(f"  {100 * k / n:5.1f}%  {k:3d}/{n:3d}  {name}")
# the same by length 1 only (one phrase per question: the cleanest attribution)
print("\nlength-1 cases, heldout_phrasing, by held-out op phrase:")
one = defaultdict(lambda: [0, 0])
for c in cases:
    if "heldout_phrasing" not in c["family"] or c["length"] != 1:
        continue
    r = rows[c["id"]]
    for name, p in items:
        if name.startswith("op ") and p.search(c["text"]):
            one[name][0] += r["answer_ok"]
            one[name][1] += 1
for name, (k, n) in sorted(one.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1)):
    print(f"  {100 * k / n:5.1f}%  {k:2d}/{n:2d}  {name}")
