"""Tables and the pre-registered verdict for the Phase 3 equal-memory experiment
(docs/equal_memory.md; runs from phase2/run_equal_memory.py).

Prints, per memory budget:
  1. the comparison table: model, seeds, final val loss mean [min, max], steps, tokens seen,
     tokens/s, peak training memory, and whether every run stayed within the budget;
  2. val loss vs training wall time: mean [min, max] over seeds, interpolated linearly between
     each run's evaluations at common time points, with the tokens seen by then;
  3. val loss vs tokens seen, up to the smallest token count any method reached;
  4. the verdict, by the rule fixed before any data existed (verdict() below; the doc has it
     in words).

    uv run python -m phase2.analyze_equal_memory                     # runs/equal_memory
    uv run python -m phase2.analyze_equal_memory --dir runs/equal_memory --json verdict.json
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ternary.paths import RUNS

METHODS = ["float-adamw", "bitnet", "lf-fused"]
CHALLENGER, BASELINES = "lf-fused", ["float-adamw", "bitnet"]
MIN_SEEDS = 3
NOISE = 0.4  # single-seed reading: gaps below this are within the GPU run-to-run noise (docs/rounding.md)
# A run is not a valid timing if it started with the 1-min load above MAX_LOAD or the GPU above
# MAX_GPU % (median of 3 readings), or if the mean 1-min load at its evaluations was above MAX_LOAD.
MAX_LOAD, MAX_GPU = 8.0, 50.0


def compare(lf, other):
    """Pre-registered rule for one pair: lists of final val losses (one per seed, diverged = inf).
    WIN if lf-fused's worst seed beats the other method's best seed, LOSS if lf-fused's best seed
    is worse than the other's worst seed, otherwise INCONCLUSIVE."""
    if max(lf) < min(other):
        return "WIN"
    if min(lf) > max(other):
        return "LOSS"
    return "INCONCLUSIVE"


def verdict(finals):
    """finals: method -> list of valid final val losses for one budget. Returns (verdict, detail).
    SUPPORTED: lf-fused WINs against every baseline. CONTRADICTED: it LOSEs to at least one.
    INCONCLUSIVE otherwise. INCOMPLETE if a method has fewer than MIN_SEEDS valid runs."""
    missing = [m for m in [CHALLENGER, *BASELINES] if len(finals.get(m, [])) < MIN_SEEDS]
    if missing:
        return "INCOMPLETE", {m: f"{len(finals.get(m, []))} valid runs < {MIN_SEEDS}" for m in missing}
    pairs = {b: compare(finals[CHALLENGER], finals[b]) for b in BASELINES}
    if all(v == "WIN" for v in pairs.values()):
        return "SUPPORTED", pairs
    if any(v == "LOSS" for v in pairs.values()):
        return "CONTRADICTED", pairs
    return "INCONCLUSIVE", pairs


def load_runs(root, include_busy=False):
    runs = []
    for s in sorted(Path(root).glob("*/summary.json")):
        summ = json.loads(s.read_text())
        log = [json.loads(l) for l in (s.parent / "log.jsonl").read_text().splitlines() if l.strip()]
        start = summ.get("machine_start") or {}
        load = (start.get("load_avg") or [0])[0]
        gpu = start.get("gpu_util_pct")
        problems = []
        if summ["stopped_by"] not in ("time", "nan"):
            problems.append(f"stopped by {summ['stopped_by']}")
        if not summ["within_budget"]:
            problems.append(f"peak {summ['train_peak_gb']:.3f} GB over budget")
        loads = [r["load1"] for r in log if "load1" in r]
        mean_load = float(np.mean(loads)) if loads else 0.0
        if (load > MAX_LOAD or (gpu is not None and gpu > MAX_GPU)) and not include_busy:
            problems.append(f"started busy (load {load}, GPU {gpu}%)")
        if mean_load > MAX_LOAD and not include_busy:
            problems.append(f"busy during the run (mean load {mean_load:.1f} at its evaluations)")
        final = summ["final_val_loss"]
        if summ["stopped_by"] == "nan" or not math.isfinite(final):
            final = math.inf  # a diverged run is a result for its method, not a discarded run
        cfg = json.loads((s.parent / "config.json").read_text())
        runs.append(dict(summ, log=log, final=final, problems=problems, eval_every_s=cfg["eval_every_s"]))
    return runs


def interp(log, key, x):
    """Val loss (and tokens) at x of `key` (train_time_s or tokens), linear between evaluations."""
    xs = [r[key] for r in log]
    if x > xs[-1] + 1e-9:
        return None
    return float(np.interp(x, xs, [r["val_loss"] for r in log])), float(np.interp(x, xs, [r["tokens"] for r in log]))


def fmt_spread(vals, nd=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if any(math.isinf(v) for v in vals):
        return f"diverged ({sum(math.isinf(v) for v in vals)}/{len(vals)})"
    return f"{np.mean(vals):.{nd}f} [{min(vals):.{nd}f}, {max(vals):.{nd}f}]"


def report(runs, out=print):
    by_budget = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by_budget[r["budget_gb"]][r["method"]].append(r)
    verdicts = {}
    for budget in sorted(by_budget, reverse=True):
        groups = by_budget[budget]
        methods = [m for m in METHODS if m in groups]
        out(f"\n## Budget {budget:g} GB\n")
        out("| method | d | params | runs (valid) | final val loss mean [min, max] | steps | tokens | tokens/s "
            "| peak train GB (max) | within budget |")
        out("|---|---:|---:|---|---|---:|---:|---:|---:|---|")
        finals = {}
        for m in methods:
            rs = groups[m]
            valid = [r for r in rs if not r["problems"]]
            finals[m] = [r["final"] for r in valid]
            out(f"| {m} | {rs[0]['dim']} | {rs[0]['n_params'] / 1e6:.0f}M | {len(rs)} ({len(valid)}) | "
                f"{fmt_spread(finals[m])} | {np.mean([r['steps'] for r in rs]):.0f} | "
                f"{np.mean([r['tokens'] for r in rs]) / 1e6:.2f}M | {np.mean([r['tokens_per_s'] for r in rs]):.0f} | "
                f"{max(r['train_peak_gb'] for r in rs):.3f} | {'yes' if all(r['within_budget'] for r in rs) else 'NO'} |")
        for r in runs:
            if r["budget_gb"] == budget and r["problems"]:
                out(f"- excluded {r['run']}: {'; '.join(r['problems'])}")

        horizon = min(r["minutes"] for m in methods for r in groups[m]) * 60
        every = min(r["eval_every_s"] for m in methods for r in groups[m])
        grid = list(np.arange(0, horizon - 1e-6, every)) + [horizon]
        out(f"\nval loss vs training time, mean [min, max] over valid seeds (tokens seen, mean):\n")
        out("| time | " + " | ".join(methods) + " |")
        out("|---:|" + "---|" * len(methods))
        for t in grid:
            cells = []
            for m in methods:
                pts = [interp(r["log"], "train_time_s", t) for r in groups[m] if not r["problems"]]
                pts = [q for q in pts if q is not None]
                cells.append(f"{fmt_spread([q[0] for q in pts])} ({np.mean([q[1] for q in pts]) / 1e6:.2f}M)"
                             if pts else "-")
            out(f"| {t:.0f} s | " + " | ".join(cells) + " |")

        # descriptive only: how fast each curve is still falling at the end of the budget
        win = min(60.0, horizon / 3)
        out(f"\nval loss slope over the last {win:.0f} s of training, per minute (descriptive, not part of the verdict):\n")
        out("| method | slope (nats/min) mean [min, max] | over the last third |")
        out("|---|---|---|")
        for m in methods:
            sl, sl3 = [], []
            for r in groups[m]:
                if r["problems"]:
                    continue
                end = interp(r["log"], "train_time_s", horizon)
                a = interp(r["log"], "train_time_s", horizon - win)
                b = interp(r["log"], "train_time_s", horizon * 2 / 3)
                if end and a and b:
                    sl.append((end[0] - a[0]) / (win / 60))
                    sl3.append((end[0] - b[0]) / (horizon / 3 / 60))
            out(f"| {m} | {fmt_spread(sl)} | {fmt_spread(sl3)} |")

        max_tok = min((r["tokens"] for m in methods for r in groups[m]), default=0)
        if max_tok:
            out(f"\nval loss vs tokens seen, up to {max_tok / 1e6:.2f}M (the fewest any run saw), mean [min, max]:\n")
            out("| tokens | " + " | ".join(methods) + " |")
            out("|---:|" + "---|" * len(methods))
            # start at the latest first evaluation, so no value is a line drawn from the init loss
            lo = max(r["log"][1]["tokens"] for m in methods for r in groups[m] if len(r["log"]) > 1)
            for k in np.linspace(lo, max_tok, 6) if lo < max_tok else [max_tok]:
                cells = []
                for m in methods:
                    pts = [interp(r["log"], "tokens", k) for r in groups[m] if not r["problems"]]
                    cells.append(fmt_spread([q[0] for q in pts if q is not None]))
                out(f"| {k / 1e6:.2f}M | " + " | ".join(cells) + " |")

        v, detail = verdict(finals)
        verdicts[budget] = dict(verdict=v, detail=detail, finals=finals)
        out(f"\n**Verdict at {budget:g} GB (pre-registered rule): {v}** — {detail}")
        if v == "INCOMPLETE" and all(finals.get(m) for m in [CHALLENGER, *BASELINES]):
            out(f"- fewer than {MIN_SEEDS} seeds: reading by the noise threshold instead (identical MLX GPU runs "
                f"differed by up to 0.36, so |gap| < {NOISE} is INCONCLUSIVE):")
            for b in BASELINES:
                gap = np.mean(finals[CHALLENGER]) - np.mean(finals[b])
                call = "INCONCLUSIVE" if abs(gap) < NOISE else ("lf-fused better" if gap < 0 else "lf-fused worse")
                out(f"  - lf-fused minus {b}: {gap:+.3f} -> {call}")
        if v != "INCOMPLETE":
            for b in BASELINES:
                gap = np.mean(finals[CHALLENGER]) - np.mean(finals[b])
                out(f"- lf-fused minus {b}, mean final val loss: {gap:+.3f}")
    return verdicts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=str(RUNS / "equal_memory"))
    p.add_argument("--json", help="also write the verdicts here")
    p.add_argument("--include-busy", action="store_true",
                   help="keep runs that started on a busy machine (dry runs only: their timings are not valid)")
    args = p.parse_args()
    runs = load_runs(args.dir, args.include_busy)
    if not runs:
        raise SystemExit(f"no runs with a summary.json under {args.dir}")
    verdicts = report(runs)
    if args.json:
        Path(args.json).write_text(json.dumps({str(k): v for k, v in verdicts.items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
