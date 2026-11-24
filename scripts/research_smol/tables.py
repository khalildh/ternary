"""Markdown tables of the study's results (runs/smol/*.jsonl, runs/smol/RUN/log.jsonl) for docs/smollm_conversion.md.

    uv run python scripts/research_smol/tables.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

S = smol.RUNS / "smol"


def task_cells(t):
    return [f"{t['hellaswag']['acc_norm'] * 100:.1f}", f"{t['arc_easy']['acc'] * 100:.1f}",
            f"{t['arc_challenge']['acc'] * 100:.1f}", f"{t['piqa']['acc'] * 100:.1f}",
            f"{t['winogrande']['acc'] * 100:.1f}"]


def main():
    hdr = "| HS (2000) acc_norm | ARC-E | ARC-C | PIQA | Wino |"
    if (S / "stage1.jsonl").exists():
        print("| variant | bpb (64) | bpb (256) | KL to float | same top % " + hdr)
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for line in open(S / "stage1.jsonl"):
            r = json.loads(line)
            print(f"| {r['variant']} | {r['bpb64']:.3f} | {r['bpb']:.3f} | {r.get('kl64', 0):.3f} | "
                  f"{r.get('same_top64', 1) * 100:.1f} | " + " | ".join(task_cells(r['tasks'])) + " |")
        print()
    if (S / "stage1b.jsonl").exists():
        print("| init | bpb (64) | bpb (256) " + hdr)
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for line in open(S / "stage1b.jsonl"):
            r = json.loads(line)
            cells = task_cells(r["tasks"]) if "tasks" in r else ["-"] * 5
            print(f"| {r['method']} | {r['bpb64']:.3f} | {r['bpb']:.3f} | " + " | ".join(cells) + " |")
        print()
    for log in sorted(S.glob("*/log.jsonl")):
        recs = [json.loads(x) for x in open(log)]
        ev = [r for r in recs if r.get("eval")]
        tr = [r for r in recs if "loss" in r]
        curve = ", ".join(f"{r['tokens'] / 1e6:.1f}M: {r.get('bpb64', r['bpb']):.3f}" for r in ev)
        print(f"{log.parent.name}: tok/s {tr[-1]['tok_s']:.0f} | {curve}" if tr else f"{log.parent.name}: {curve}")
        fin = [r for r in ev if "tasks" in r]
        if fin:
            print(f"    final bpb (256) {fin[-1]['bpb']:.3f}, bpb (64) {fin[-1]['bpb64']:.3f} | " +
                  " | ".join(task_cells(fin[-1]["tasks"])))


if __name__ == "__main__":
    main()
