"""Learn N-way product factors without enumerating subsets of roles.

Run from the repository root:
  python experiments/sparse_associative_memory/factorized_nway_energy.py

This tests learned CP-style categorical energy factors on planted binary rules.
The optional bound decoder prunes some completion subtrees; worst-case and
output-size costs remain exponential in the number of missing binary roles.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


TASKS = ("parity5", "parity8", "copy8", "double_parity8", "random8",
         "parity12", "parity16")
RANDOM8_TABLE = np.random.default_rng(20261119).integers(0, 2, size=128, dtype=np.int8)


def arity(task: str) -> int:
    return int(task.removeprefix("parity")) if task.startswith("parity") else 8


def valid_states(task: str, states: np.ndarray) -> np.ndarray:
    if task.startswith("parity"):
        return states.sum(axis=1) % 2 == 0
    if task == "copy8":
        return states[:, 0] == states[:, -1]
    if task == "double_parity8":
        return ((states[:, :4].sum(axis=1) % 2 == 0)
                & (states[:, 4:].sum(axis=1) % 2 == 0))
    if task == "random8":
        source_index = index(states[:, :7])
        return states[:, -1] == RANDOM8_TABLE[source_index]
    raise ValueError(task)


def index(states: np.ndarray) -> np.ndarray:
    n = states.shape[1]
    return states.astype(np.int64) @ (1 << np.arange(n - 1, -1, -1))


def positive_split(task: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = arity(task)
    if n <= 12:
        states = np.indices((2,) * n, dtype=np.int8).reshape(n, -1).T
        positives = states[valid_states(task, states)]
        positives = positives[rng.permutation(len(positives))]
        if n == 12:
            positives = positives[:1536]
    else:
        # Sample distinct 15-bit inputs directly; no 2^16 state table.
        numbers = rng.choice(1 << (n - 1), size=1536, replace=False)
        x = ((numbers[:, None] >> np.arange(n - 2, -1, -1)) & 1).astype(np.int8)
        positives = np.column_stack((x, x.sum(axis=1) % 2)).astype(np.int8)
    if n >= 12:
        return positives[:1024], positives[1024:1280], positives[1280:1536]
    a, b = int(.65 * len(positives)), int(.80 * len(positives))
    return positives[:a], positives[a:b], positives[b:]


def product_energy(states: np.ndarray, theta: np.ndarray,
                   gain: np.ndarray) -> np.ndarray:
    scale = np.sqrt(2.0)
    f0 = scale * np.cos(theta)
    f1 = scale * np.sin(theta)
    selected = np.where(states[:, :, None] == 0, f0[None], f1[None])
    return -(np.prod(selected, axis=1) * gain[None]).sum(axis=1)


def fit(train: np.ndarray, rank: int, init_seed: int, steps: int,
        lr: float, weight_decay: float) -> dict:
    n = train.shape[1]
    torch.manual_seed(init_seed)
    x = torch.as_tensor(train.astype(np.int64))
    theta = torch.nn.Parameter(torch.rand(n, rank) * (2 * torch.pi))
    gain = torch.nn.Parameter(torch.randn(rank) * .1)
    optimizer = torch.optim.Adam([theta, gain], lr=lr, weight_decay=weight_decay)
    sqrt2 = 2 ** .5
    first_loss = None
    for _ in range(steps):
        optimizer.zero_grad()
        c = sqrt2 * torch.cos(theta)
        s = sqrt2 * torch.sin(theta)
        selected = torch.where(x[:, :, None] == 0, c[None], s[None])
        alternate = torch.where(x[:, :, None] == 0, s[None], c[None])
        # Prefix/suffix products compute all one-cell substitutions in O(BNR).
        one = torch.ones(len(x), 1, rank)
        prefix = torch.cumprod(torch.cat((one, selected[:, :-1]), dim=1), dim=1)
        suffix = torch.cumprod(torch.cat((one, selected[:, 1:].flip(1)), dim=1), dim=1).flip(1)
        e_positive = -(torch.prod(selected, dim=1) * gain).sum(dim=1)
        e_flipped = -(prefix * suffix * alternate * gain).sum(dim=2)
        loss = F.softplus(e_positive[:, None] - e_flipped).mean()
        if first_loss is None:
            first_loss = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta, gain], 10)
        optimizer.step()
    return dict(theta=theta.detach().numpy().copy(),
                gain=gain.detach().numpy().copy(),
                initial_pl=first_loss, final_pl=float(loss.detach()), rank=rank,
                parameter_bytes=theta.numel() * 4 + gain.numel() * 4)


def validation_set(task: str, val: np.ndarray,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = val.shape[1]
    negatives: dict[int, np.ndarray] = {}
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
    for row in val:
        for i in range(n):
            flipped = row.copy()
            flipped[i] ^= 1
            negatives[int(index(flipped[None])[0])] = flipped
        # Two-role errors distinguish separate constraints from a shortcut
        # that merely checks the parity of all roles together.
        chosen = pairs if n <= 8 else pairs[rng.choice(len(pairs), min(24, len(pairs)), replace=False)]
        for i, j in chosen:
            flipped = row.copy()
            flipped[i] ^= 1
            flipped[j] ^= 1
            negatives[int(index(flipped[None])[0])] = flipped
    neg = np.asarray(list(negatives.values()), dtype=np.int8)
    neg = neg[~valid_states(task, neg)]
    examples = np.concatenate((val, neg), axis=0)
    labels = np.r_[np.ones(len(val), dtype=bool), np.zeros(len(neg), dtype=bool)]
    return examples, labels


def threshold_on_validation(energies: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    # Decide the energy cutoff using validation labels only. Ties favor the
    # stricter threshold to limit false answers.
    order = np.argsort(energies, kind="stable")
    sorted_energy = energies[order]
    sorted_labels = labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_energy) != 0), len(order) - 1]
    true_positive = np.cumsum(sorted_labels)[ends]
    selected = ends + 1
    f1 = 2 * true_positive / (selected + labels.sum())
    best = int(np.argmax(f1))
    return float(sorted_energy[ends[best]]), float(f1[best])


def choose_model(task: str, train: np.ndarray, val: np.ndarray,
                 rng: np.random.Generator, args: argparse.Namespace,
                 split_seed: int) -> tuple[dict, list[dict]]:
    examples, labels = validation_set(task, val, rng)
    trials = []
    best = None
    for rank in args.ranks:
        for restart in range(args.restarts):
            init_seed = split_seed * 1000 + rank * 100 + restart
            fit_start = time.perf_counter_ns()
            model = fit(train, rank, init_seed, args.steps, args.lr, args.weight_decay)
            fit_ms = (time.perf_counter_ns() - fit_start) / 1e6
            energies = product_energy(examples, model["theta"], model["gain"])
            ap = float(average_precision_score(labels, -energies))
            threshold, val_f1 = threshold_on_validation(energies, labels)
            trial = dict(rank=rank, restart=restart, init_seed=init_seed,
                         val_ap=ap, val_f1=val_f1, initial_pl=model["initial_pl"],
                         final_pl=model["final_pl"], fit_ms=fit_ms)
            trials.append(trial)
            key = (round(ap, 8), round(val_f1, 8), -rank, -restart)
            if best is None or key > best[0]:
                model["threshold"] = threshold
                model["validation_ap"] = ap
                model["validation_f1"] = val_f1
                model["restart"] = restart
                model["init_seed"] = init_seed
                model["fit_ms"] = fit_ms
                best = (key, model)
    assert best is not None
    return best[1], trials


def queries(test: np.ndarray, rng: np.random.Generator,
            repeats: int) -> list[dict]:
    n = test.shape[1]
    clue_counts = {5: (2, 3, 4), 8: (3, 5, 7),
                   12: (6, 9, 11), 16: (8, 12, 15)}[n]
    out = []
    for target in test:
        for clues in clue_counts:
            for _ in range(repeats):
                known = np.sort(rng.choice(n, clues, replace=False))
                out.append(dict(kind="partial", known=known,
                                values=target[known].copy(), target=target.copy(),
                                errors=0))
        for _ in range(repeats):
            missing = int(rng.integers(n))
            known = np.array([i for i in range(n) if i != missing])
            values = target[known].copy()
            values[rng.integers(len(values))] ^= 1
            out.append(dict(kind="noisy", known=known, values=values,
                            target=target.copy(), errors=1))
    return out


def enumerate_candidates(query: dict) -> np.ndarray:
    n = len(query["target"])
    free = np.setdiff1d(np.arange(n), query["known"])
    count = 1 << len(free)
    assignments = ((np.arange(count)[:, None]
                    >> np.arange(len(free) - 1, -1, -1)) & 1).astype(np.int8)
    base = np.zeros((count, n), dtype=np.int8)
    base[:, query["known"]] = query["values"]
    base[:, free] = assignments
    if not query["errors"]:
        return base
    copies = [base]
    for role in query["known"]:
        corrupted = base.copy()
        corrupted[:, role] ^= 1
        copies.append(corrupted)
    return np.concatenate(copies, axis=0)


def score_query(task: str, query: dict, model: dict,
                stored: set[int]) -> list[dict]:
    candidates = enumerate_candidates(query)
    truth = valid_states(task, candidates)
    target_id = int(index(query["target"][None])[0])
    assert np.count_nonzero(index(candidates) == target_id) == 1
    records = []
    for name in ("factorized", "exact_lookup"):
        start = time.perf_counter_ns()
        if name == "factorized":
            energies = product_energy(candidates, model["theta"], model["gain"])
            returned = energies <= model["threshold"] + 1e-9
            scores = -energies
        else:
            returned = np.isin(index(candidates), list(stored))
            scores = returned.astype(float)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        tp = int(np.count_nonzero(returned & truth))
        precision = tp / returned.sum() if returned.any() else 0.0
        recall = tp / truth.sum() if truth.any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        target_at = np.flatnonzero(index(candidates) == target_id)[0]
        ap = (float(average_precision_score(truth, scores))
              if truth.any() and not truth.all() else None)
        records.append(dict(model=name, ap=ap, f1=f1, precision=precision,
                            recall=recall, target_included=int(returned[target_at]),
                            valid_answers=int(truth.sum()), returned=int(returned.sum()),
                            candidate_evaluations=len(candidates), elapsed_ms=elapsed_ms))
    return records


def target_accuracy(test: np.ndarray, model: dict) -> float:
    low = test.copy()
    high = test.copy()
    low[:, -1], high[:, -1] = 0, 1
    predicted = product_energy(high, model["theta"], model["gain"]) < product_energy(
        low, model["theta"], model["gain"])
    return float(np.mean(predicted == test[:, -1]))


def decode_factorized(theta: np.ndarray, gain: np.ndarray, threshold: float,
                      cue: str, allowed_errors: int = 0,
                      decoder: str = "bounded") -> dict:
    """Return exactly the states under the learned energy cutoff.

    The bounded decoder uses safe independent intervals for each product term.
    It prunes or accepts a whole partial-assignment subtree only when its
    energy bound clears the cutoff; unresolved leaves are scored in a batch.
    Worst-case work and output size remain exponential in missing roles.
    """
    if allowed_errors not in (0, 1):
        raise ValueError("allowed_errors must be 0 or 1")
    if not cue or any(c not in "01." for c in cue):
        raise ValueError("cue must contain only 0, 1, and .")
    if len(cue) != len(theta):
        raise ValueError(f"cue has {len(cue)} roles; model has {len(theta)}")
    if decoder not in ("auto", "bounded", "exhaustive", "mdd"):
        raise ValueError("decoder must be auto, bounded, exhaustive, or mdd")
    known = np.array([i for i, c in enumerate(cue) if c != "."], dtype=int)
    values = np.array([int(cue[i]) for i in known], dtype=np.int8)
    variants = [(known, values)]
    if allowed_errors:
        for j in range(len(known)):
            changed = values.copy()
            changed[j] ^= 1
            variants.append((known, changed))
    free = np.array([i for i in range(len(cue)) if i not in set(known)], dtype=int)
    candidate_count = len(variants) * (1 << len(free))
    requested_decoder = decoder
    if decoder == "mdd":
        from factorized_nway_mdd import decode as decode_mdd

        result = decode_mdd(theta, gain, threshold, cue, allowed_errors)
        result.update(requested_decoder=requested_decoder,
                      candidate_completions=candidate_count,
                      complete_energy_evaluations=result["terminal_energy_evaluations"],
                      nodes_visited=result["distinct_value_states"],
                      pruned_completions=None,
                      accepted_without_scoring=None)
        return result
    if decoder == "auto" and candidate_count <= 256:
        decoder = "exhaustive"
    if decoder == "auto":
        # Root-only screening avoids paying Python tree overhead on parity-like
        # queries where intervals stay ambiguous until the final role.
        f0 = np.sqrt(2.0) * np.cos(theta)
        f1 = np.sqrt(2.0) * np.sin(theta)
        factor_values = np.stack((f0, f1), axis=1).astype(np.float64)
        weights = gain.astype(np.float64)
        lower = np.ones(len(gain), dtype=np.float64)
        upper = np.ones(len(gain), dtype=np.float64)
        for i in free:
            products = np.stack((lower * factor_values[i, 0],
                                 lower * factor_values[i, 1],
                                 upper * factor_values[i, 0],
                                 upper * factor_values[i, 1]))
            lower, upper = products.min(axis=0), products.max(axis=0)
        outcomes = []
        for _, variant_values in variants:
            fixed = np.ones(len(gain), dtype=np.float64)
            for i, value in zip(known, variant_values):
                fixed *= factor_values[i, value]
            a, b = -weights * fixed * lower, -weights * fixed * upper
            lo, hi = np.minimum(a, b).sum(), np.maximum(a, b).sum()
            margin = 1e-5 * (1 + np.maximum(np.abs(a), np.abs(b)).sum())
            if lo > threshold + 1e-9 + margin:
                outcomes.append(-1)
            elif hi < threshold + 1e-9 - margin:
                outcomes.append(1)
            else:
                outcomes.append(0)
                break
        if outcomes and 0 not in outcomes and len(outcomes) == len(variants):
            accepted = []
            count = 1 << len(free)
            assignments = ((np.arange(count)[:, None]
                >> np.arange(len(free) - 1, -1, -1)) & 1).astype(np.int8)
            for outcome, (_, variant_values) in zip(outcomes, variants):
                if outcome != 1:
                    continue
                batch = np.zeros((count, len(cue)), dtype=np.int8)
                batch[:, known] = variant_values
                batch[:, free] = assignments
                accepted.extend("".join(map(str, row)) for row in batch)
            return dict(cue=cue, allowed_errors=allowed_errors,
                        decoder="bounded", requested_decoder=requested_decoder,
                        candidate_completions=candidate_count,
                        complete_energy_evaluations=0,
                        nodes_visited=len(variants),
                        pruned_completions=count * outcomes.count(-1),
                        accepted_without_scoring=count * outcomes.count(1),
                        returned=sorted(accepted))
        decoder = "exhaustive"
    if decoder == "exhaustive":
        query = dict(target=np.zeros(len(cue), dtype=np.int8), known=known,
                     values=values, errors=allowed_errors)
        candidates = enumerate_candidates(query)
        scores = product_energy(candidates, theta, gain)
        selected = candidates[scores <= threshold + 1e-9]
        return dict(cue=cue, allowed_errors=allowed_errors, decoder=decoder,
                    requested_decoder=requested_decoder,
                    candidate_completions=candidate_count,
                    complete_energy_evaluations=candidate_count,
                    nodes_visited=0, pruned_completions=0,
                    accepted_without_scoring=0,
                    returned=sorted("".join(map(str, row)) for row in selected))

    # Compute each factor's two values exactly as product_energy does, then
    # use float64 interval arithmetic with an outward safety margin.
    f0 = np.sqrt(2.0) * np.cos(theta)
    f1 = np.sqrt(2.0) * np.sin(theta)
    factors = np.stack((f0, f1), axis=1).astype(np.float64)
    weights = gain.astype(np.float64)
    rank = len(gain)
    # Resolve high-impact roles early. This can expose a constraint before
    # branching on roles that barely affect the energy.
    impact = np.sum(np.abs(weights)[None, :] * np.abs(f0 - f1), axis=1)
    free = np.array(sorted(free, key=lambda i: (-impact[i], i)), dtype=int)
    lower_suffix = np.ones((len(free) + 1, rank), dtype=np.float64)
    upper_suffix = np.ones((len(free) + 1, rank), dtype=np.float64)
    for depth in range(len(free) - 1, -1, -1):
        i = free[depth]
        products = np.stack((lower_suffix[depth + 1] * factors[i, 0],
                             lower_suffix[depth + 1] * factors[i, 1],
                             upper_suffix[depth + 1] * factors[i, 0],
                             upper_suffix[depth + 1] * factors[i, 1]))
        lower_suffix[depth] = products.min(axis=0)
        upper_suffix[depth] = products.max(axis=0)

    accepted_chunks: list[np.ndarray] = []
    pending_leaves: list[np.ndarray] = []
    nodes_visited = 0
    pruned_completions = 0
    accepted_without_scoring = 0

    def emit_subtree(board: np.ndarray, depth: int) -> None:
        remaining = free[depth:]
        count = 1 << len(remaining)
        rows = np.repeat(board[None, :], count, axis=0)
        if len(remaining):
            rows[:, remaining] = ((np.arange(count)[:, None]
                >> np.arange(len(remaining) - 1, -1, -1)) & 1).astype(np.int8)
        accepted_chunks.append(rows)

    def visit(board: np.ndarray, prefix: np.ndarray, depth: int) -> None:
        nonlocal nodes_visited, pruned_completions, accepted_without_scoring
        nodes_visited += 1
        if depth == len(free):
            pending_leaves.append(board.copy())
            return
        a = prefix * lower_suffix[depth]
        b = prefix * upper_suffix[depth]
        term_a = -weights * a
        term_b = -weights * b
        low = np.minimum(term_a, term_b).sum()
        high = np.maximum(term_a, term_b).sum()
        # float32 trigonometry/product_energy can round differently from the
        # float64 interval; close calls descend to an exact leaf score.
        margin = 1e-5 * (1 + np.maximum(np.abs(term_a), np.abs(term_b)).sum())
        remaining_count = 1 << (len(free) - depth)
        if low > threshold + 1e-9 + margin:
            pruned_completions += remaining_count
            return
        if high < threshold + 1e-9 - margin:
            accepted_without_scoring += remaining_count
            emit_subtree(board, depth)
            return
        i = free[depth]
        for value in (0, 1):
            board[i] = value
            visit(board, prefix * factors[i, value], depth + 1)

    for _, variant_values in variants:
        board = np.zeros(len(cue), dtype=np.int8)
        board[known] = variant_values
        fixed = np.ones(rank, dtype=np.float64)
        for i in known:
            fixed *= factors[i, board[i]]
        visit(board, fixed, 0)
    if pending_leaves:
        leaves = np.asarray(pending_leaves, dtype=np.int8)
        scores = product_energy(leaves, theta, gain)
        accepted_chunks.append(leaves[scores <= threshold + 1e-9])
    selected = np.concatenate(accepted_chunks) if accepted_chunks else np.empty((0, len(cue)), dtype=np.int8)
    assert (pruned_completions + accepted_without_scoring + len(pending_leaves)
            == candidate_count)
    return dict(cue=cue, allowed_errors=allowed_errors, decoder=decoder,
                requested_decoder=requested_decoder,
                candidate_completions=candidate_count,
                complete_energy_evaluations=len(pending_leaves),
                nodes_visited=nodes_visited,
                pruned_completions=pruned_completions,
                accepted_without_scoring=accepted_without_scoring,
                returned=sorted("".join(map(str, row)) for row in selected))


def retrieve(model_file: str, cue: str, allowed_errors: int = 0,
             decoder: str = "bounded") -> dict:
    with np.load(model_file) as saved:
        return decode_factorized(saved["theta"], saved["gain"],
                                 float(saved["threshold"]), cue,
                                 allowed_errors, decoder)


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    raw = []
    fits = []
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    for task in args.tasks:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            train, val, test = positive_split(task, rng)
            train_ids = set(map(int, index(train)))
            val_ids = set(map(int, index(val)))
            test_ids = set(map(int, index(test)))
            assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
            model, trials = choose_model(task, train, val, rng, args, seed)
            np.savez_compressed(model_dir / f"{task}_seed{seed}.npz",
                                theta=model["theta"], gain=model["gain"],
                                threshold=np.float64(model["threshold"]))
            fit_info = dict(task=task, seed=seed, train_n=len(train), val_n=len(val),
                            test_n=len(test), rank=model["rank"], restart=model["restart"],
                            init_seed=model["init_seed"], parameter_bytes=model["parameter_bytes"],
                            selected_fit_ms=model["fit_ms"],
                            validation_ap=model["validation_ap"],
                            validation_f1=model["validation_f1"],
                            threshold=model["threshold"],
                            target_accuracy=target_accuracy(test, model),
                            initial_pl=model["initial_pl"], final_pl=model["final_pl"],
                            trials=trials)
            fits.append(fit_info)
            for q in queries(test, rng, args.query_repeats):
                cue = ["."] * len(q["target"])
                for role, value in zip(q["known"], q["values"]):
                    cue[role] = str(value)
                for record in score_query(task, q, model, train_ids):
                    raw.append(dict(task=task, seed=seed, kind=q["kind"],
                                    clues=len(q["known"]), model=record.pop("model"),
                                    cue="".join(cue),
                                    target="".join(map(str, q["target"])), **record))
            print(f"{task} seed {seed}: rank {model['rank']}, val AP "
                  f"{model['validation_ap']:.3f}, target {fit_info['target_accuracy']:.3f}",
                  flush=True)
    with (out / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw)
    summary = []
    for task in args.tasks:
        for name in ("factorized", "exact_lookup"):
            for kind in ("partial", "noisy"):
                clue_counts = sorted({r["clues"] for r in raw if r["task"] == task
                                      and r["kind"] == kind})
                for clues in clue_counts:
                    rows = [r for r in raw if r["task"] == task and r["model"] == name
                            and r["kind"] == kind and r["clues"] == clues]
                    aps = [r["ap"] for r in rows if r["ap"] is not None]
                    summary.append(dict(task=task, model=name, kind=kind, clues=clues,
                                        queries=len(rows), mean_ap=float(np.mean(aps)) if aps else None,
                                        mean_f1=float(np.mean([r["f1"] for r in rows])),
                                        mean_recall=float(np.mean([r["recall"] for r in rows])),
                                        target_included=float(np.mean([r["target_included"] for r in rows])),
                                        median_ms=float(np.median([r["elapsed_ms"] for r in rows])),
                                        mean_candidates=float(np.mean([r["candidate_evaluations"] for r in rows]))))
    (out / "results.json").write_text(json.dumps(dict(config=vars(args), fits=fits,
         summary=summary), indent=2) + "\n")
    fig, (ax, cost_ax) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(args.tasks))
    means_target = [np.mean([f["target_accuracy"] for f in fits if f["task"] == task])
                    for task in args.tasks]
    means_f1 = []
    for task in args.tasks:
        n = arity(task)
        middle = {5: 3, 8: 5, 12: 9, 16: 12}[n]
        means_f1.append(next(s["mean_f1"] for s in summary if
                             s["task"] == task and s["model"] == "factorized"
                             and s["kind"] == "partial" and s["clues"] == middle))
    ax.bar(x - .18, means_target, .36, label="Held-out target")
    ax.bar(x + .18, means_f1, .36, label="All-answer F1")
    ax.set(xticks=x, xticklabels=args.tasks, ylim=(0, 1.05), ylabel="Fraction",
           title="Direct factor recovery")
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(fontsize=8, loc="lower left")
    parity_tasks = [t for t in args.tasks if t.startswith("parity")]
    ns = [arity(t) for t in parity_tasks]
    ranks = [np.mean([f["rank"] for f in fits if f["task"] == t]) for t in parity_tasks]
    cost_ax.plot(ns, [r * (n + 1) for n, r in zip(ns, ranks)], "o-",
                 label="Selected product parameters")
    cost_ax.plot(ns, [(1 << n) - 1 for n in ns], "s--",
                 label="Exhaustive subset terms")
    cost_ax.set(xlabel="Roles", ylabel="Parameter or candidate count",
                yscale="log", xticks=ns, title="Factor discovery search space")
    cost_ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=180)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=.05)
    p.add_argument("--weight-decay", type=float, default=.0001)
    p.add_argument("--query-repeats", type=int, default=2)
    p.add_argument("--model-file")
    p.add_argument("--cue")
    p.add_argument("--decoder", choices=["auto", "bounded", "exhaustive", "mdd"], default="bounded")
    p.add_argument("--allowed-errors", type=int, choices=[0, 1], default=0)
    p.add_argument("--output", default="experiments/sparse_associative_memory/factorized_nway_energy_results")
    options = p.parse_args()
    if options.cue is not None:
        if options.model_file is None:
            p.error("--cue requires --model-file")
        print(json.dumps(retrieve(options.model_file, options.cue,
                                  options.allowed_errors, options.decoder), indent=2))
    else:
        run(options)
