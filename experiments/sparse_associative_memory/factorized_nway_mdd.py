"""Exact value-sharing decision graph for a binary product-factor energy.

Adapted from Tern's ``ic_mdd_run`` idea in commit c659ec71: memoize each
distinct intermediate value and hash-cons equivalent decision nodes. Here an
intermediate value is the float64 vector of partial factor products. Values
must match bit-for-bit; approximate merging would change answers near the
energy cutoff. The Tern runtime itself operates on integers and is not used.
"""

from __future__ import annotations

import numpy as np


def factor_values(theta: np.ndarray) -> np.ndarray:
    """The same promoted float64 factors and role order as product_energy."""
    return np.stack((np.sqrt(2.0) * np.cos(theta),
                     np.sqrt(2.0) * np.sin(theta)), axis=1)


def decode_values(factors: np.ndarray, gain: np.ndarray, threshold: float,
                  cue: str, allowed_errors: int = 0,
                  emit: bool = True) -> dict:
    if allowed_errors not in (0, 1):
        raise ValueError("allowed_errors must be 0 or 1")
    if not cue or any(c not in "01." for c in cue):
        raise ValueError("cue must contain only 0, 1, and .")
    n, values, rank = factors.shape
    if values != 2 or len(cue) != n or gain.shape != (rank,):
        raise ValueError("factor dimensions and cue must agree")
    factors = np.asarray(factors, dtype=np.float64)
    gain = np.asarray(gain, dtype=np.float64)

    # Terminals 0 and 1 are reject and accept. Nonterminal nodes store two
    # children, one per bit at the current role. A zero child is not visited.
    nodes: dict[int, tuple[int, int]] = {}
    unique: dict[tuple[int, int, int], int] = {}
    memo: dict[tuple[int, int, bytes], int] = {}
    transitions = 0
    value_merges = 0
    terminal_evaluations = 0

    def build(depth: int, mismatches: int, product: np.ndarray) -> int:
        nonlocal transitions, value_merges, terminal_evaluations
        key = (depth, mismatches, product.tobytes())
        cached = memo.get(key)
        if cached is not None:
            value_merges += 1
            return cached
        if depth == n:
            terminal_evaluations += 1
            energy = float(-(product * gain).sum())
            node = int(energy <= threshold + 1e-9)
        else:
            children = [0, 0]
            for bit in (0, 1):
                wrong = cue[depth] != "." and bit != int(cue[depth])
                if mismatches + wrong > allowed_errors:
                    continue
                transitions += 1
                following = product * factors[depth, bit]
                children[bit] = build(depth + 1, mismatches + wrong, following)
            if children == [0, 0]:
                node = 0
            else:
                signature = (depth, children[0], children[1])
                node = unique.get(signature)
                if node is None:
                    node = len(nodes) + 2
                    nodes[node] = (children[0], children[1])
                    unique[signature] = node
        memo[key] = node
        return node

    root = build(0, 0, np.ones(rank, dtype=np.float64))

    counts = {0: 0, 1: 1}

    def count(node: int) -> int:
        if node not in counts:
            a, b = nodes[node]
            counts[node] = count(a) + count(b)
        return counts[node]

    answer_count = count(root)
    returned = []
    if emit and answer_count:
        path = ["0"] * n

        def walk(node: int, depth: int) -> None:
            if node == 0:
                return
            if depth == n:
                assert node == 1
                returned.append("".join(path))
                return
            a, b = nodes[node]
            if a:
                path[depth] = "0"
                walk(a, depth + 1)
            if b:
                path[depth] = "1"
                walk(b, depth + 1)

        walk(root, 0)
    return dict(cue=cue, allowed_errors=allowed_errors, decoder="mdd",
                returned=returned, count=answer_count,
                terminal_energy_evaluations=terminal_evaluations,
                distinct_value_states=len(memo), value_merges=value_merges,
                distinct_diagram_nodes=len(nodes) + 2,
                transitions=transitions)


def decode(theta: np.ndarray, gain: np.ndarray, threshold: float,
           cue: str, allowed_errors: int = 0, emit: bool = True) -> dict:
    return decode_values(factor_values(theta), gain, threshold,
                         cue, allowed_errors, emit)
