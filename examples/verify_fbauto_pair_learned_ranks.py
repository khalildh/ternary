"""Independently replay pair updates and check full-entity ranks on sampled queries.

This Python script is a verifier. The reported experiment trains and evaluates
the model in Tern; this code recomputes a small, deterministic sample.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def read_facts(path: Path, values: int) -> list[tuple[int, int, tuple[int, ...]]]:
    lines = path.read_text().splitlines()
    assert int(lines[0]) == len(lines) - 1
    out = []
    for line in lines[1:]:
        p = list(map(int, line.split()))
        role, value, n = p[:3]
        assert len(p) == 3 + 2 * n
        cues = tuple(p[i] * values + p[i + 1] for i in range(3, len(p), 2))
        out.append((role, value, cues))
    return out


def read_filters(path: Path) -> list[set[int]]:
    lines = path.read_text().splitlines()
    assert int(lines[0]) == len(lines) - 1
    out = []
    for line in lines[1:]:
        p = list(map(int, line.split()))
        assert p[0] == len(p) - 1
        out.append(set(p[1:]))
    return out


def bucket(count: int) -> int:
    return min(8, count.bit_length())


def pair_keys(role: int, cues: tuple[int, ...], candidate: int):
    for a, b in combinations(cues, 2):
        yield role, min(a, b), max(a, b), candidate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=(903101, 903102, 903103))
    ap.add_argument("--variant", choices=("pair_learned", "pair_aligned"),
                    default="pair_learned")
    ap.add_argument("--data-root", type=Path, default=Path("/tmp"))
    ap.add_argument("--samples", type=int, default=36)
    args = ap.parse_args()
    values = 3388
    data = args.data_root / f"tern_fbauto_resplit_{args.seed}_nary"
    train = read_facts(data / "train.facts.txt", values)
    test = read_facts(data / "test.facts.txt", values)
    filters = read_filters(data / "test.filter.txt")
    assert len(test) == len(filters) == 8564

    domain: dict[int, list[int]] = defaultdict(list)
    seen: dict[int, set[int]] = defaultdict(set)
    priors: Counter[tuple[int, int]] = Counter()
    counts: Counter[tuple[int, int, int]] = Counter()
    pairs: Counter[tuple[int, int, int, int]] = Counter()
    for role, value, cues in train:
        if value not in seen[role]:
            seen[role].add(value)
            domain[role].append(value)
        priors[role, value] += 1
        for cue in cues:
            counts[role, cue, value] += 1
        pairs.update(pair_keys(role, cues, value))
    learned = {key: 4 * bucket(n) for key, n in pairs.items()}

    def score(
        fact: tuple[int, int, tuple[int, ...]], candidate: int,
        *, inference: bool = False,
    ) -> int:
        role, _, cues = fact
        base = bucket(priors[role, candidate])
        # The frozen mode uses q0, which excludes cue[0]. The exploratory
        # pair update used all cues; replay that difference exactly here.
        base += sum(2 * bucket(counts[role, cue, candidate])
                    for cue in (cues[1:] if inference else cues))
        return base + sum(learned.get(key, 0) for key in pair_keys(role, cues, candidate))

    last_updates = 0
    for epoch in range(10):
        updates = 0
        for index, fact in enumerate(train):
            role, value, cues = fact
            if len(cues) < 2:
                continue
            candidates = domain[role]
            hardest = None
            hardest_score = -10**9
            for j in range(16):
                pick = ((index % len(candidates)) * 13 + epoch * 19 + j * 7 + 17) % len(candidates)
                candidate = candidates[pick]
                if candidate != value:
                    s = score(fact, candidate,
                              inference=args.variant == "pair_aligned")
                    if s > hardest_score:
                        hardest, hardest_score = candidate, s
            if hardest is not None and score(
                fact, value, inference=args.variant == "pair_aligned"
            ) <= hardest_score:
                updates += 1
                for positive, negative in zip(
                    pair_keys(role, cues, value),
                    pair_keys(role, cues, hardest),
                    strict=True,
                ):
                    learned[positive] = learned.get(positive, 0) + 1
                    learned[negative] = learned.get(negative, 0) - 1
        last_updates = updates

    log = Path(f"examples/fbauto_resplit_{args.seed}_{args.variant}_test.log.gz")
    queries: dict[int, dict[str, int]] = {}
    with gzip.open(log, "rt") as handle:
        for line in handle:
            if line.startswith("TRAIN epoch=10 "):
                f = dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))
                assert int(f["updates"]) == last_updates
                assert int(f["learned_pairs"]) == len(learned)
            if line.startswith("QUERY "):
                f = dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))
                queries[int(f["index"])] = {k: int(v) for k, v in f.items()}
    assert len(queries) == 8564
    rng = random.Random(args.seed)
    selected = [i for i, q in queries.items() if q["selected_mode"] == 15]
    others = [i for i, q in queries.items() if q["selected_mode"] != 15]
    indices = rng.sample(selected, min(args.samples // 2, len(selected)))
    indices += rng.sample(others, args.samples - len(indices))
    for index in indices:
        fact = test[index]
        role, target, _ = fact
        own = score(fact, target, inference=True)
        greater = tied = 0
        for candidate in range(values):
            if candidate == target or candidate in filters[index]:
                continue
            s = score(fact, candidate, inference=True)
            greater += s > own
            tied += s == own
        best = 1 + greater
        worst = best + tied
        expected = best + worst
        q = queries[index]
        if q["learned_pair"] != expected:
            print(json.dumps({"mismatch_index": index, "role": role,
                              "target": target, "own_score": own,
                              "greater": greater, "tied": tied,
                              "expected": expected,
                              "reported": q["learned_pair"]}))
        assert q["learned_pair"] == expected, (args.seed, index, q, expected)
        if q["selected_mode"] == 15:
            assert (q["selected_best"], q["selected_worst"]) == (best, worst)
    result = {
        "seed": args.seed,
        "variant": args.variant,
        "training_facts": len(train),
        "pair_entries": len(learned),
        "epoch10_updates": last_updates,
        "checked_queries": len(indices),
        "checked_selected_learned_mode": sum(
            queries[i]["selected_mode"] == 15 for i in indices
        ),
        "full_entity_candidates": values,
        "status": "matched",
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
