"""Exactness and cost sweep for the product-factor branch-and-bound decoder.

Run from the repository root:
  python experiments/sparse_associative_memory/factorized_nway_decoder_benchmark.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from factorized_nway_energy import (TASKS, arity, decode_factorized,
                                   enumerate_candidates, positive_split,
                                   product_energy)


def missing_counts(n: int) -> list[int]:
    if n <= 8:
        return list(range(1, n + 1))
    return [1, 2, 4, 6, 8, 10, 12] if n == 16 else [1, 2, 4, 6, 8, 10]


def timed_decode(theta: np.ndarray, gain: np.ndarray, threshold: float,
                 cue: str, errors: int, decoder: str) -> tuple[dict, float]:
    start = time.perf_counter_ns()
    result = decode_factorized(theta, gain, threshold, cue, errors, decoder)
    return result, (time.perf_counter_ns() - start) / 1e6


def random_exactness_checks(count: int) -> None:
    rng = np.random.default_rng(882)
    for _ in range(count):
        n = int(rng.choice((3, 5, 8, 10)))
        rank = int(rng.integers(1, 6))
        theta = rng.uniform(-8, 8, (n, rank)).astype(np.float32)
        gain = rng.normal(0, 3, rank).astype(np.float32)
        bits = rng.integers(0, 2, n, dtype=np.int8)
        missing = int(rng.integers(0, n + 1))
        free = set(map(int, rng.choice(n, missing, replace=False)))
        cue = "".join("." if i in free else str(bits[i]) for i in range(n))
        errors = int(rng.integers(0, 2))
        known = np.array([i for i in range(n) if i not in free], dtype=int)
        candidates = enumerate_candidates(dict(target=bits, known=known,
                                                values=bits[known], errors=errors))
        energies = product_energy(candidates, theta, gain)
        threshold = float(rng.choice(energies)) + float(rng.uniform(-1e-6, 1e-6))
        expected = decode_factorized(theta, gain, threshold, cue, errors, "exhaustive")
        for decoder in ("bounded", "auto"):
            actual = decode_factorized(theta, gain, threshold, cue, errors, decoder)
            assert actual["returned"] == expected["returned"], (n, cue, errors, decoder)


def run(args: argparse.Namespace) -> None:
    random_exactness_checks(args.random_checks)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in args.tasks:
        n = arity(task)
        for seed in args.seeds:
            source = Path(args.model_dir) / f"{task}_seed{seed}.npz"
            with np.load(source) as saved:
                theta = saved["theta"]
                gain = saved["gain"]
                threshold = float(saved["threshold"])
            rng = np.random.default_rng(seed)
            _, _, test = positive_split(task, rng)
            for missing in missing_counts(n):
                for repetition in range(args.repetitions):
                    target = test[(repetition * 37) % len(test)]
                    free = set(map(int, rng.choice(n, missing, replace=False)))
                    cue = "".join("." if i in free else str(target[i])
                                  for i in range(n))
                    noisy = list(cue)
                    observed = [i for i, c in enumerate(cue) if c != "."]
                    if observed:
                        wrong = int(rng.choice(observed))
                        noisy[wrong] = "1" if noisy[wrong] == "0" else "0"
                    for kind, query, errors in (("valid", cue, 0),
                                                ("one_error", "".join(noisy), 1)):
                        if kind == "one_error" and missing == n:
                            continue
                        exhaustive, exhaustive_ms = timed_decode(
                            theta, gain, threshold, query, errors, "exhaustive")
                        bounded, bounded_ms = timed_decode(
                            theta, gain, threshold, query, errors, "bounded")
                        automatic, auto_ms = timed_decode(
                            theta, gain, threshold, query, errors, "auto")
                        assert exhaustive["returned"] == bounded["returned"], (
                            task, seed, query, errors)
                        assert exhaustive["returned"] == automatic["returned"]
                        rows.append(dict(task=task, seed=seed, rank=len(gain),
                                         kind=kind, missing=missing, cue=query,
                                         candidates=bounded["candidate_completions"],
                                         returned=len(bounded["returned"]),
                                         complete_scores=bounded["complete_energy_evaluations"],
                                         pruned=bounded["pruned_completions"],
                                         accepted_without_scoring=bounded["accepted_without_scoring"],
                                         nodes_visited=bounded["nodes_visited"],
                                         exhaustive_ms=exhaustive_ms,
                                         bounded_ms=bounded_ms, auto_ms=auto_ms,
                                         auto_decoder=automatic["decoder"]))
            if task == "copy8":
                # Both linked roles are clamped inconsistently. If the learned
                # energy separates them, an entire large subtree can be pruned.
                for missing in (2, 4, 6):
                    cue = "0" + "." * missing + "0" * (6 - missing) + "1"
                    exhaustive, exhaustive_ms = timed_decode(
                        theta, gain, threshold, cue, 0, "exhaustive")
                    bounded, bounded_ms = timed_decode(
                        theta, gain, threshold, cue, 0, "bounded")
                    automatic, auto_ms = timed_decode(
                        theta, gain, threshold, cue, 0, "auto")
                    assert exhaustive["returned"] == bounded["returned"]
                    assert exhaustive["returned"] == automatic["returned"]
                    rows.append(dict(task=task, seed=seed, rank=len(gain),
                                     kind="contradiction", missing=missing, cue=cue,
                                     candidates=bounded["candidate_completions"],
                                     returned=len(bounded["returned"]),
                                     complete_scores=bounded["complete_energy_evaluations"],
                                     pruned=bounded["pruned_completions"],
                                     accepted_without_scoring=bounded["accepted_without_scoring"],
                                     nodes_visited=bounded["nodes_visited"],
                                     exhaustive_ms=exhaustive_ms,
                                     bounded_ms=bounded_ms, auto_ms=auto_ms,
                                     auto_decoder=automatic["decoder"]))
            print(f"checked {task} seed {seed}", flush=True)
    with (output / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for task in args.tasks:
        for kind in ("valid", "one_error", "contradiction"):
            for missing in sorted({r["missing"] for r in rows if r["task"] == task
                                   and r["kind"] == kind}):
                subset = [r for r in rows if r["task"] == task and r["kind"] == kind
                          and r["missing"] == missing]
                summary.append(dict(task=task, kind=kind, missing=missing,
                                    queries=len(subset),
                                    mean_candidates=float(np.mean([r["candidates"] for r in subset])),
                                    mean_complete_scores=float(np.mean([r["complete_scores"] for r in subset])),
                                    score_reduction=float(1 - np.mean([
                                        r["complete_scores"] / r["candidates"] for r in subset])),
                                    mean_pruned=float(np.mean([r["pruned"] for r in subset])),
                                    mean_nodes=float(np.mean([r["nodes_visited"] for r in subset])),
                                    mean_returned=float(np.mean([r["returned"] for r in subset])),
                                    median_exhaustive_ms=float(np.median([r["exhaustive_ms"] for r in subset])),
                                    median_bounded_ms=float(np.median([r["bounded_ms"] for r in subset])),
                                    median_auto_ms=float(np.median([r["auto_ms"] for r in subset])),
                                    auto_bounded_fraction=float(np.mean([
                                        r["auto_decoder"] == "bounded" for r in subset]))))
    (output / "results.json").write_text(json.dumps(dict(config=vars(args),
        saved_model_exact_matches=len(rows), random_exact_matches=args.random_checks,
        summary=summary), indent=2) + "\n")
    fig, (ax, timing) = plt.subplots(1, 2, figsize=(11, 4.3))
    for task in ("copy8", "double_parity8", "parity8", "parity16", "random8"):
        if task not in args.tasks:
            continue
        points = [s for s in summary if s["task"] == task and s["kind"] == "valid"]
        ax.plot([p["missing"] for p in points], [p["score_reduction"] for p in points],
                marker="o", label=task)
        timing.plot([p["missing"] for p in points],
                    [p["median_auto_ms"] / p["median_exhaustive_ms"] for p in points],
                    marker="o", label=task)
    ax.set(xlabel="Missing roles", ylabel="Full energy scores avoided",
           ylim=(-.02, 1.02), title="Safe bound pruning")
    timing.axhline(1, color="black", lw=.8, ls="--")
    timing.set(xlabel="Missing roles", ylabel="Auto / exhaustive time",
               title="Python query latency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "decoder_cost.png", dpi=180)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--random-checks", type=int, default=500)
    p.add_argument("--model-dir", default="experiments/sparse_associative_memory/factorized_nway_energy_results/models")
    p.add_argument("--output", default="experiments/sparse_associative_memory/factorized_nway_decoder_results")
    run(p.parse_args())
