"""Held-out N-way associations: pairwise versus sparse higher-order energy.

Run from the repository root:
  python experiments/sparse_associative_memory/nway_energy_generalization.py

The higher-order terms are factorized Boolean monomials with learned sparse
coefficients. This is a controlled small-N experiment, not a scalable CP model.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


TASKS = ("parity5", "parity8", "copy8", "double_parity8")


def make_task(name: str) -> tuple[np.ndarray, np.ndarray]:
    n = 5 if name == "parity5" else 8
    states = np.indices((2,) * n, dtype=np.int8).reshape(n, -1).T
    if name.startswith("parity"):
        valid = states.sum(axis=1) % 2 == 0
    elif name == "copy8":
        valid = states[:, 0] == states[:, 7]
    elif name == "double_parity8":
        valid = ((states[:, :4].sum(axis=1) % 2 == 0)
                 & (states[:, 4:].sum(axis=1) % 2 == 0))
    else:
        raise ValueError(name)
    return states, valid


def masks(n: int, degree: int) -> np.ndarray:
    return np.asarray([m for m in range(1, 1 << n) if m.bit_count() <= degree],
                      dtype=np.int64)


def features(states: np.ndarray, term_masks: np.ndarray) -> np.ndarray:
    """Walsh products: each term is a product over its participating roles."""
    n = states.shape[1]
    signs = (1 - 2 * states).astype(np.float64)
    incidence = ((term_masks[:, None] >> np.arange(n)) & 1).astype(bool)
    # n <= 8 here; the table is evaluation scratch, not stored model state.
    return np.prod(np.where(incidence[None, :, :], signs[:, None, :], 1), axis=2)


def state_indices(states: np.ndarray) -> np.ndarray:
    n = states.shape[1]
    return states.astype(np.int64) @ (1 << np.arange(n - 1, -1, -1))


def fit_energy(states: np.ndarray, train: np.ndarray, degree: int,
               c: float) -> dict:
    n = states.shape[1]
    terms = masks(n, degree)
    table = features(states, terms)
    pos = state_indices(train)
    differences = np.concatenate([table[pos ^ (1 << i)] - table[pos]
                                  for i in range(n)], axis=0)
    # If E(x)=w·phi(x), pseudolikelihood prefers E(flip_i x)>E(x).
    # Mirrored examples turn the one-class conditional objective into a
    # standard balanced logistic fit with exactly the same optimum.
    x = np.concatenate((differences, -differences), axis=0)
    y = np.concatenate((np.ones(len(differences)), np.zeros(len(differences))))
    model = LogisticRegression(penalty="l1", solver="liblinear", C=c,
                               fit_intercept=False, random_state=0, max_iter=2000,
                               tol=1e-7)
    model.fit(x, y)
    weights = model.coef_[0]
    return dict(degree=degree, c=c, masks=terms, weights=weights,
                energies=table @ weights,
                nonzero=int(np.count_nonzero(weights)))


def split_valid(states: np.ndarray, valid: np.ndarray,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positives = states[valid][rng.permutation(valid.sum())]
    a = int(0.65 * len(positives))
    b = int(0.80 * len(positives))
    return positives[:a], positives[a:b], positives[b:]


def make_queries(rows: np.ndarray, rng: np.random.Generator,
                 repeats: int) -> list[dict]:
    n = rows.shape[1]
    clue_counts = [2, 3] if n == 5 else [3, 5, 7]
    out = []
    for target in rows:
        for count in clue_counts:
            for _ in range(repeats):
                known = rng.choice(n, count, replace=False)
                out.append(dict(kind="partial", clues=count, known=known,
                                values=target[known].copy(), target=target.copy(),
                                errors=0))
        # One missing role and one incorrect observed role. The decoder may
        # tolerate at most one mismatch; it is not told which cue is wrong.
        for _ in range(repeats):
            missing = int(rng.integers(n))
            known = np.array([i for i in range(n) if i != missing])
            values = target[known].copy()
            values[rng.integers(len(values))] ^= 1
            out.append(dict(kind="noisy", clues=n - 1, known=known,
                            values=values, target=target.copy(), errors=1))
    return out


def candidates(states: np.ndarray, query: dict) -> np.ndarray:
    mismatch = np.count_nonzero(states[:, query["known"]] != query["values"], axis=1)
    return np.flatnonzero(mismatch <= query["errors"])


def validation_examples(valid: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Held-out positives and labeled one/two-cell corruptions only."""
    n = val.shape[1]
    positives = state_indices(val)
    negatives = set()
    for row in val:
        for i in range(n):
            for j in (-1, *range(i + 1, n)):
                corrupted = row.copy()
                corrupted[i] ^= 1
                if j >= 0:
                    corrupted[j] ^= 1
                index = int(state_indices(corrupted[None, :])[0])
                if not valid[index]:
                    negatives.add(index)
    ids = np.r_[positives, sorted(negatives)].astype(int)
    labels = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    return ids, labels


def choose_model(states: np.ndarray, train: np.ndarray,
                 validation_ids: np.ndarray, validation_labels: np.ndarray,
                 max_degree: int,
                 c_values: list[float]) -> tuple[dict, list[dict]]:
    n = states.shape[1]
    degrees = [2] if max_degree == 2 else sorted({2, min(4, n), n})
    trials = []
    best = None
    for degree in degrees:
        for c in c_values:
            model = fit_energy(states, train, degree, c)
            score = float(average_precision_score(
                validation_labels, -model["energies"][validation_ids]))
            trials.append(dict(degree=degree, c=c, val_ap=score,
                               nonzero=model["nonzero"]))
            # Validation selection; ties favor fewer active terms and lower degree.
            key = (round(score, 8), -model["nonzero"], -degree, -c)
            if best is None or key > best[0]:
                best = (key, model)
    assert best is not None
    return best[1], trials


def evaluate_query(states: np.ndarray, valid: np.ndarray, train: np.ndarray,
                   model: dict | None, query: dict) -> dict:
    start = time.perf_counter_ns()
    ids = candidates(states, query)
    truth = valid[ids]
    target_id = int(state_indices(query["target"][None, :])[0])
    if model is None:
        stored = np.zeros(len(states), dtype=bool)
        stored[state_indices(train)] = True
        chosen = stored[ids]
        scores = chosen.astype(float)
        param_bytes = int(train.nbytes)
    else:
        # Recompute feature values on the candidates to time inference, rather
        # than indexing precomputed energy scores. Scratch table is discarded.
        energy = features(states[ids], model["masks"]) @ model["weights"]
        chosen = energy <= model["threshold"] + 1e-9
        scores = -energy
        param_bytes = int(model["weights"].nbytes + model["masks"].nbytes)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    tp = int(np.count_nonzero(chosen & truth))
    predicted = int(chosen.sum())
    positives = int(truth.sum())
    precision = tp / predicted if predicted else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    target_at = np.flatnonzero(ids == target_id)
    assert len(target_at) == 1 and truth[target_at[0]]
    ap = float(average_precision_score(truth, scores)) if not truth.all() else None
    return dict(ap=ap, precision=precision, recall=recall, f1=f1,
                target_included=int(chosen[target_at[0]]),
                true_answers=positives, returned=predicted,
                candidate_evaluations=len(ids), elapsed_ms=elapsed_ms,
                parameter_bytes=param_bytes)


def target_accuracy(states: np.ndarray, valid: np.ndarray, train: np.ndarray,
                    test: np.ndarray, model: dict | None) -> float:
    n = states.shape[1]
    if model is None:
        # An exact lookup abstains on every unseen full input tuple here.
        found = {tuple(row[:-1]): int(row[-1]) for row in train}
        return float(np.mean([found.get(tuple(row[:-1]), -1) == row[-1]
                              for row in test]))
    energies = model["energies"]
    correct = []
    for row in test:
        a = row.copy()
        b = row.copy()
        a[-1], b[-1] = 0, 1
        prediction = int(energies[state_indices(a[None, :])[0]]
                         > energies[state_indices(b[None, :])[0]])
        correct.append(prediction == row[-1])
    return float(np.mean(correct))


def run(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    raw = []
    models = []
    examples = {}
    for task in args.tasks:
        states, valid = make_task(task)
        assert np.array_equal(state_indices(states), np.arange(len(states)))
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            train, val, test = split_valid(states, valid, rng)
            validation_ids, validation_labels = validation_examples(valid, val)
            assert not np.intersect1d(validation_ids, state_indices(test)).size
            assert not np.intersect1d(state_indices(train), state_indices(test)).size
            test_queries = make_queries(test, rng, args.test_repeats)
            for name, degree in (("pairwise", 2), ("higher_order", len(states[0])),
                                 ("exact_lookup", 0)):
                if degree:
                    model, trials = choose_model(states, train, validation_ids,
                                                 validation_labels, degree, args.c_values)
                    model["threshold"] = float(np.max(model["energies"][state_indices(train)]))
                    active = [(int(m), float(w)) for m, w in
                              zip(model["masks"], model["weights"]) if w != 0]
                    model_info = dict(task=task, seed=seed, model=name,
                                      degree=model["degree"], c=model["c"],
                                      candidate_terms=len(model["masks"]),
                                      active_terms=active, threshold=model["threshold"],
                                      trials=trials)
                else:
                    model = None
                    model_info = dict(task=task, seed=seed, model=name,
                                      stored_associations=len(train))
                model_info.update(train_n=len(train), val_n=len(val), test_n=len(test),
                                  target_accuracy=target_accuracy(states, valid, train, test, model))
                models.append(model_info)
                for q in test_queries:
                    result = evaluate_query(states, valid, train, model, q)
                    if (task == "double_parity8" and seed == 0
                            and q["kind"] == "partial" and q["clues"] == 5
                            and result["true_answers"] > 1):
                        key = "double_parity8_seed0_five_clues"
                        cue = "".join("." if i not in q["known"] else
                                      str(q["values"][list(q["known"]).index(i)])
                                      for i in range(states.shape[1]))
                        if key not in examples:
                            ids = candidates(states, q)
                            examples[key] = dict(cue=cue,
                                heldout_target="".join(map(str, q["target"])),
                                valid_answers=["".join(map(str, states[i]))
                                               for i in ids if valid[i]], returns={})
                        if cue == examples[key]["cue"] and name not in examples[key]["returns"]:
                            ids = candidates(states, q)
                            if model is None:
                                stored = {tuple(row) for row in train}
                                chosen = [i for i in ids if tuple(states[i]) in stored]
                            else:
                                scores = features(states[ids], model["masks"]) @ model["weights"]
                                chosen = ids[scores <= model["threshold"] + 1e-9]
                            examples[key]["returns"][name] = ["".join(map(str, states[i]))
                                                               for i in chosen]
                    raw.append(dict(task=task, seed=seed, model=name, kind=q["kind"],
                                    clues=q["clues"], target="".join(map(str, q["target"])),
                                    cue="".join("." if i not in q["known"] else
                                                str(q["values"][list(q["known"]).index(i)])
                                                for i in range(states.shape[1])),
                                    **result))
            print(f"{task} seed {seed}: {len(train)} train, {len(test)} unseen",
                  flush=True)
    with (out / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw)
    summary = []
    for task in args.tasks:
        for model in ("pairwise", "higher_order", "exact_lookup"):
            for kind in ("partial", "noisy"):
                for clues in sorted({r["clues"] for r in raw if r["task"] == task
                                     and r["kind"] == kind}):
                    rows = [r for r in raw if r["task"] == task and r["model"] == model
                            and r["kind"] == kind and r["clues"] == clues]
                    aps = [r["ap"] for r in rows if r["ap"] is not None]
                    summary.append(dict(task=task, model=model, kind=kind, clues=clues,
                                        queries=len(rows), mean_ap=float(np.mean(aps)) if aps else None,
                                        mean_f1=float(np.mean([r["f1"] for r in rows])),
                                        mean_recall=float(np.mean([r["recall"] for r in rows])),
                                        target_included=float(np.mean([r["target_included"] for r in rows])),
                                        median_ms=float(np.median([r["elapsed_ms"] for r in rows])),
                                        mean_candidates=float(np.mean([r["candidate_evaluations"] for r in rows]))))
    (out / "results.json").write_text(json.dumps(dict(config=vars(args),
         models=models, summary=summary), indent=2) + "\n")
    (out / "example_queries.json").write_text(json.dumps(examples, indent=2) + "\n")
    fig, axes = plt.subplots(1, len(args.tasks), figsize=(4 * len(args.tasks), 3.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, task in zip(axes, args.tasks):
        for model, marker in (("pairwise", "o"), ("higher_order", "s"),
                              ("exact_lookup", "^")):
            rows = [r for r in summary if r["task"] == task and r["model"] == model
                    and r["kind"] == "partial"]
            ax.plot([r["clues"] for r in rows], [r["mean_f1"] for r in rows],
                    marker=marker, label=model.replace("_", " "))
        ax.set(title=task.replace("_", " "), xlabel="Observed roles", ylim=(0, 1.05))
    axes[0].set_ylabel("All-answer F1")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "recovery.png", dpi=180)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--c-values", type=float, nargs="+", default=[0.005, 0.01, 0.03, 0.1])
    p.add_argument("--test-repeats", type=int, default=3)
    p.add_argument("--output", default="experiments/sparse_associative_memory/nway_energy_generalization_results")
    run(p.parse_args())
