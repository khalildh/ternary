"""Reproduce exact value-sharing tests for product-factor all-answer retrieval.

Run from the repository root:
  python experiments/sparse_associative_memory/factorized_nway_mdd_benchmark.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from factorized_nway_mdd import decode_values, factor_values


def clocked(fn, *args, **kwargs):
    start = time.perf_counter_ns()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter_ns() - start) / 1e6


def exhaustive(theta, gain, threshold, cue, allowed_errors):
    """Independent vectorized reference for the original threshold rule."""
    n = len(cue)
    known = np.array([i for i, char in enumerate(cue) if char != "."], dtype=int)
    free = np.array([i for i, char in enumerate(cue) if char == "."], dtype=int)
    count = 1 << len(free)
    assignments = ((np.arange(count)[:, None]
                    >> np.arange(len(free) - 1, -1, -1)) & 1).astype(np.int8)
    base = np.zeros((count, n), dtype=np.int8)
    base[:, known] = [int(cue[i]) for i in known]
    base[:, free] = assignments
    copies = [base]
    if allowed_errors:
        for role in known:
            changed = base.copy()
            changed[:, role] ^= 1
            copies.append(changed)
    candidates = np.concatenate(copies)
    factors = factor_values(theta)
    selected = factors[np.arange(n)[None, :], candidates]
    energy = -(np.prod(selected, axis=1) * gain[None]).sum(axis=1)
    returned = sorted("".join(map(str, row)) for row in candidates[energy <= threshold + 1e-9])
    return dict(returned=returned)


def learned_queries(models: Path, seeds: list[int], repetitions: int):
    rng = np.random.default_rng(25019)
    for task in ("copy8", "double_parity8", "parity8", "parity12", "parity16"):
        for seed in seeds:
            with np.load(models / f"{task}_seed{seed}.npz") as saved:
                theta, gain = saved["theta"], saved["gain"]
                threshold = float(saved["threshold"])
            n = len(theta)
            for missing in (1, 2, 4, 6, 8, 10, 12):
                if missing > n:
                    continue
                for rep in range(repetitions):
                    bits = rng.integers(0, 2, n)
                    free = set(map(int, rng.choice(n, missing, replace=False)))
                    cue = "".join("." if i in free else str(bits[i]) for i in range(n))
                    for errors in (0, 1):
                        if errors and missing == n:
                            continue
                        expected, reference_ms = clocked(
                            exhaustive, theta, gain, threshold, cue, errors)
                        actual, mdd_ms = clocked(
                            decode_values, factor_values(theta), gain,
                            threshold, cue, errors)
                        if actual["returned"] != expected["returned"]:
                            raise AssertionError((task, seed, cue, errors))
                        yield dict(group="learned", task=task, seed=seed,
                                   repetition=rep, missing=missing, errors=errors,
                                   cue=cue, candidates=(1 + errors * (n - missing)) * (1 << missing),
                                   returned=actual["count"],
                                   terminal_evaluations=actual["terminal_energy_evaluations"],
                                   value_states=actual["distinct_value_states"],
                                   value_merges=actual["value_merges"],
                                   diagram_nodes=actual["distinct_diagram_nodes"],
                                   exhaustive_ms=reference_ms, mdd_ms=mdd_ms,
                                   count_only_ms="")


def discrete_queries():
    for kind in ("and", "parity"):
        n = 16
        factors = np.empty((n, 2, 1), dtype=np.float64)
        if kind == "and":
            factors[:, 0, 0] = 0
            factors[:, 1, 0] = 1
            threshold = -.5
        else:
            factors[:, 0, 0] = 1
            factors[:, 1, 0] = -1
            threshold = 0
        for missing in (1, 2, 4, 6, 8, 10, 12, 14, 16):
            cue = "1" * (n - missing) + "." * missing
            result, mdd_ms = clocked(
                decode_values, factors, np.ones(1), threshold, cue)
            counted, count_only_ms = clocked(
                decode_values, factors, np.ones(1), threshold, cue, emit=False)
            expected = 1 if kind == "and" else 1 << (missing - 1)
            assert result["count"] == counted["count"] == expected
            assert len(result["returned"]) == expected
            assert all(x.startswith("1" * (n - missing)) for x in result["returned"])
            assert len(result["returned"]) == len(set(result["returned"]))
            yield dict(group="discrete", task=kind, seed="", repetition=0,
                       missing=missing, errors=0, cue=cue,
                       candidates=1 << missing, returned=result["count"],
                       terminal_evaluations=result["terminal_energy_evaluations"],
                       value_states=result["distinct_value_states"],
                       value_merges=result["value_merges"],
                       diagram_nodes=result["distinct_diagram_nodes"],
                       exhaustive_ms="", mdd_ms=mdd_ms,
                       count_only_ms=count_only_ms)


def random_exactness_checks(count: int):
    rng = np.random.default_rng(8824)
    for _ in range(count):
        n = int(rng.choice((3, 5, 8, 10)))
        rank = int(rng.integers(1, 6))
        theta = rng.uniform(-8, 8, (n, rank)).astype(np.float32)
        gain = rng.normal(0, 3, rank).astype(np.float32)
        free = set(map(int, rng.choice(n, int(rng.integers(n + 1)), replace=False)))
        bits = rng.integers(0, 2, n)
        cue = "".join("." if i in free else str(bits[i]) for i in range(n))
        errors = int(rng.integers(2))
        # Cutoffs near real energies expose changes in numeric evaluation.
        factors = factor_values(theta)
        state = rng.integers(0, 2, n)
        energy = -float((np.prod(factors[np.arange(n), state], axis=0) * gain).sum())
        threshold = energy + float(rng.uniform(-1e-6, 1e-6))
        expected = exhaustive(theta, gain, threshold, cue, errors)
        actual = decode_values(factor_values(theta), gain, threshold, cue, errors)
        if expected["returned"] != actual["returned"]:
            raise AssertionError((n, rank, cue, errors, threshold))


def chart(rows: list[dict], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for task, color in (("and", "#217a50"), ("parity", "#c45a30")):
        subset = [r for r in rows if r["task"] == task]
        x = [r["candidates"] for r in subset]
        axes[0].plot(x, [r["terminal_evaluations"] for r in subset],
                     "o-", color=color, label=task)
        axes[1].plot(x, [r["mdd_ms"] for r in subset], "o-", color=color,
                     label=f"{task}, enumerate")
        axes[1].plot(x, [r["count_only_ms"] for r in subset], "--", color=color,
                     label=f"{task}, count only")
    learned = [r for r in rows if r["task"] == "parity16" and r["errors"] == 0]
    for missing in sorted({r["missing"] for r in learned}):
        subset = [r for r in learned if r["missing"] == missing]
        x = subset[0]["candidates"]
        axes[0].scatter(x, np.median([r["terminal_evaluations"] for r in subset]),
                        color="#4755ae", marker="x")
        axes[1].scatter(x, np.median([r["mdd_ms"] for r in subset]),
                        color="#4755ae", marker="x")
    axes[0].scatter([], [], color="#4755ae", marker="x", label="learned parity16")
    axes[1].scatter([], [], color="#4755ae", marker="x", label="learned parity16")
    axes[0].plot([1, 65536], [1, 65536], ":", color="gray", label="one score per completion")
    axes[0].set_ylabel("terminal energy evaluations")
    axes[1].set_ylabel("Python time (ms)")
    for ax in axes:
        ax.set_xlabel("cue completions")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    base = Path(__file__).parent
    p.add_argument("--models", type=Path,
                   default=base / "factorized_nway_energy_results/models")
    p.add_argument("--output", type=Path,
                   default=base / "factorized_nway_mdd_results")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--random-checks", type=int, default=500)
    args = p.parse_args()
    random_exactness_checks(args.random_checks)
    rows = list(learned_queries(args.models, args.seeds, args.repetitions))
    rows.extend(discrete_queries())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    learned = [r for r in rows if r["group"] == "learned"]
    summary = dict(random_exactness_checks=args.random_checks,
                   learned_queries=len(learned), exact_matches=len(learned),
                   learned_value_merges=sum(r["value_merges"] for r in learned),
                   learned_by_task={task: dict(
                       queries=len(subset),
                       value_merges=sum(r["value_merges"] for r in subset),
                       median_exhaustive_ms=float(np.median([r["exhaustive_ms"] for r in subset])),
                       median_mdd_ms=float(np.median([r["mdd_ms"] for r in subset])))
                       for task in sorted({r["task"] for r in learned})
                       for subset in [[r for r in learned if r["task"] == task]]})
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    chart(rows, args.output / "mdd_cost.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
