"""Small CPU test of CRAM's pairwise energy and pseudolikelihood.

Run: python experiments/sparse_associative_memory/cram_mini_sudoku.py
This is a 4x4 method probe, not a replication of the paper's 9x9 benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def all_boards() -> np.ndarray:
    groups = []
    for r in range(4):
        for c in range(4):
            groups.append({4 * r + k for k in range(4)})
            groups.append({4 * k + c for k in range(4)})
            groups.append({4 * (2 * (r // 2) + u) + 2 * (c // 2) + v
                           for u in range(2) for v in range(2)})
    peers = [set().union(*(g for g in groups if i in g)) - {i} for i in range(16)]
    board = [-1] * 16
    out = []

    def fill(i: int) -> None:
        if i == 16:
            out.append(board.copy())
            return
        used = {board[j] for j in peers[i] if board[j] >= 0}
        for value in range(4):
            if value not in used:
                board[i] = value
                fill(i + 1)
        board[i] = -1

    fill(0)
    return np.asarray(out, dtype=np.int8)


def is_valid(board: np.ndarray) -> bool:
    x = board.reshape(4, 4)
    return all(len(set(group)) == 4 for group in
               [*x, *x.T, *(x[r:r + 2, c:c + 2].ravel()
                            for r in (0, 2) for c in (0, 2))])


def train(boards: np.ndarray, steps: int, lr: float, l1: float) -> tuple[np.ndarray, np.ndarray, list[float]]:
    # Unstructured pair costs: no row, column, or box rules are supplied.
    y = torch.as_tensor(boards.astype(np.int64))
    onehot = F.one_hot(y, 4).float()
    raw = torch.nn.Parameter(torch.zeros(16, 16, 4, 4))
    bias = torch.nn.Parameter(torch.zeros(16, 4))
    mask = (1 - torch.eye(16)).reshape(16, 16, 1, 1)
    optimizer = torch.optim.SGD([raw, bias], lr=lr, momentum=0.5)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        weights = 0.5 * (raw + raw.permute(1, 0, 3, 2)) * mask
        field = torch.einsum("ijab,njb->nia", weights, onehot) + bias
        loss = F.cross_entropy(-field.reshape(-1, 4), y.reshape(-1))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            raw.copy_(0.5 * (raw + raw.permute(1, 0, 3, 2)) * mask)
            # Paper uses a post-update L1 soft threshold on pair costs.
            raw.copy_(raw.sign() * (raw.abs() - lr * l1).clamp_min(0))
        losses.append(float(loss.detach()))
    return raw.detach().numpy(), bias.detach().numpy(), losses


def energy(board: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> float:
    idx = np.arange(16)
    return float(0.5 * weights[idx[:, None], idx[None, :],
                               board[:, None], board[None, :]].sum()
                 + bias[idx, board].sum())


def search(cue: np.ndarray, weights: np.ndarray, bias: np.ndarray,
           threshold: float, rng: np.random.Generator, chains: int,
           moves: int, temperature: float) -> tuple[np.ndarray, int, bool, float]:
    free = np.flatnonzero(cue < 0)
    best_board = None
    best_energy = float("inf")
    for chain in range(chains):
        board = cue.copy()
        board[free] = rng.integers(0, 4, size=len(free))
        for step in range(moves + 1):
            e = energy(board, weights, bias)
            if e < best_energy:
                best_energy, best_board = e, board.copy()
            if e <= threshold + 1e-3:
                return board, chain * moves + step, True, e
            if step == moves or not len(free):
                break
            # Focus on a free cell whose current value has a high local cost.
            current_fields = np.empty(len(free))
            for k, i in enumerate(free):
                current_fields[k] = bias[i, board[i]] + weights[i, np.arange(16), board[i], board].sum()
            bad = np.flatnonzero(current_fields > np.median(current_fields))
            i = int(free[rng.choice(bad)]) if len(bad) else int(rng.choice(free))
            fields = bias[i] + weights[i, np.arange(16), :, board].sum(axis=0)
            probs = np.exp(-(fields - fields.min()) / temperature)
            probs /= probs.sum()
            board[i] = rng.choice(4, p=probs)
    assert best_board is not None
    return best_board, chains * moves, False, best_energy


def parity_probe(steps: int = 300) -> dict:
    """Balanced 5-role parity: a pure higher-order relation with no pair signal."""
    inputs = np.array([[int(c) for c in f"{i:04b}"] for i in range(16)], dtype=np.int64)
    data = torch.as_tensor(np.column_stack((inputs, inputs.sum(axis=1) % 2)))
    onehot = F.one_hot(data, 2).float()
    raw = torch.nn.Parameter(torch.zeros(5, 5, 2, 2))
    bias = torch.nn.Parameter(torch.zeros(5, 2))
    mask = (1 - torch.eye(5)).reshape(5, 5, 1, 1)
    optimizer = torch.optim.SGD([raw, bias], lr=1.0, momentum=0.5)
    for _ in range(steps):
        optimizer.zero_grad()
        weights = 0.5 * (raw + raw.permute(1, 0, 3, 2)) * mask
        field = torch.einsum("ijab,njb->nia", weights, onehot) + bias
        loss = F.cross_entropy(-field.reshape(-1, 2), data.reshape(-1))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        weights = 0.5 * (raw + raw.permute(1, 0, 3, 2)) * mask
        field = torch.einsum("ijab,njb->nia", weights, onehot) + bias
        target_logits = -field[:, 4]
        # Pairwise fields see each source role separately; they cannot express XOR4.
        accuracy = float((target_logits.argmax(axis=1) == data[:, 4]).float().mean())
    return dict(relation="fifth_bit = xor(first_four_bits)", examples=16,
                pairwise_target_accuracy=accuracy, exact_five_way_accuracy=1.0,
                final_pseudolikelihood=float(loss.detach()),
                max_abs_pair_cost=float(weights.abs().max()),
                max_abs_bias=float(bias.detach().abs().max()))


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    boards = all_boards()
    assert len(boards) == 288
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    training = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(boards))
        train_boards = boards[perm[:args.train_size]]
        test_boards = boards[perm[args.train_size:]][:args.test_size]
        weights, bias, losses = train(train_boards, args.steps, args.lr, args.l1)
        train_energies = np.array([energy(x, weights, bias) for x in train_boards])
        threshold = float(train_energies.max())
        training.append(dict(seed=seed, loss_first=losses[0], loss_last=losses[-1],
                             threshold=threshold, nonzero_weights=int(np.count_nonzero(weights)),
                             train_energy_std=float(train_energies.std())))
        for clues in args.clues:
            for target in test_boards:
                for _ in range(args.masks_per_board):
                    cue = np.full(16, -1, dtype=np.int8)
                    known = rng.choice(16, size=clues, replace=False)
                    cue[known] = target[known]
                    compatible = int(np.all(boards[:, known] == target[known], axis=1).sum())
                    found, steps, halted, final_energy = search(
                        cue, weights, bias, threshold, rng, args.chains,
                        args.moves, args.temperature)
                    rows.append(dict(seed=seed, clues=clues, compatible=compatible,
                                     unique=int(compatible == 1), valid=int(is_valid(found)),
                                     exact=int(np.array_equal(found, target)), halted=int(halted),
                                     wrong_halt=int(halted and not is_valid(found)),
                                     moves=steps, energy=final_energy,
                                     cue="".join("." if x < 0 else str(x + 1) for x in cue),
                                     output="".join(str(x + 1) for x in found)))
        print(f"seed {seed}: PL {losses[0]:.4f} -> {losses[-1]:.4f}; threshold {threshold:.4f}", flush=True)
    with (out / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for clues in args.clues:
        subset = [r for r in rows if r["clues"] == clues]
        unique = [r for r in subset if r["unique"]]
        summary.append(dict(clues=clues, n=len(subset), unique_n=len(unique),
                            valid_rate=float(np.mean([r["valid"] for r in subset])),
                            exact_rate=float(np.mean([r["exact"] for r in subset])),
                            unique_exact_rate=float(np.mean([r["exact"] for r in unique])) if unique else None,
                            halted_rate=float(np.mean([r["halted"] for r in subset])),
                            wrong_halts=sum(r["wrong_halt"] for r in subset),
                            median_moves=float(np.median([r["moves"] for r in subset]))))
    parity = parity_probe(args.steps)
    (out / "results.json").write_text(json.dumps(dict(config=vars(args),
        total_boards=len(boards), training=training, summary=summary,
        parity_probe=parity), indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(args.clues, [s["valid_rate"] for s in summary], "o-", label="Valid completion")
    ax.plot(args.clues, [s["exact_rate"] for s in summary], "s-", label="Exact original")
    ax.plot(args.clues, [s["unique_exact_rate"] for s in summary], "^-", label="Exact when unique")
    ax.set(xlabel="Clues revealed (of 16)", ylabel="Fraction", ylim=(0, 1.05),
           title="CRAM-style pairwise energy on unseen 4x4 Sudoku")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "recovery.png", dpi=180)
    print(json.dumps(summary, indent=2))
    print("parity probe:", json.dumps(parity))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--train-size", type=int, default=180)
    p.add_argument("--test-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--l1", type=float, default=0.0003)
    p.add_argument("--clues", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    p.add_argument("--masks-per-board", type=int, default=2)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--moves", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--output", default="experiments/sparse_associative_memory/cram_mini_sudoku_results")
    run(p.parse_args())
