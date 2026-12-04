"""Independently replay sampled Tern three-edge filtered ranks in Python."""

from __future__ import annotations

import collections
import argparse
import gzip
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).parent
DATA = Path("/tmp")
VALUES = 3388
ROLES = 21
USE_CORRECTED = False


def counted(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    return lines[1:]


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def fact(line: str) -> tuple[int, int, list[int]]:
    p = list(map(int, line.split()))
    return p[0], p[1], [role * VALUES + value for role, value in
                        zip(p[3::2], p[4::2], strict=True)]


def bucket(count: int) -> int:
    return sum(count >= 1 << k for k in range(12))


def round_div(num: int, den: int) -> int:
    return (num + den // 2) // den


def packed_label(role: int, endpoint: int) -> int:
    if USE_CORRECTED:
        return role
    # Reproduce original Tern packed-edge division, which rounds.
    return round_div(role * VALUES + endpoint, VALUES)


def build(data: Path) -> dict:
    facts = list(map(fact, counted(data / "train.facts.txt")))
    kinds = counted(data / "train.kind.txt")
    out: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    pair_roles: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    prior: collections.Counter[tuple[int, int]] = collections.Counter()
    domains: dict[int, set[int]] = collections.defaultdict(set)
    exact: set[tuple[int, int, int]] = set()
    for (role, value, cues), kind in zip(facts, kinds, strict=True):
        if kind not in ("h", "t"):
            continue
        source = cues[0] % VALUES
        edge = (source, role, value)
        if edge not in exact:
            exact.add(edge)
            out[source].append((role, value))
            pair_roles[source, value].append(role)
        prior[role, value] += 1
        domains[role].add(value)
    total: collections.Counter[tuple[int, int, int]] = collections.Counter()
    support: collections.Counter[tuple[int, int, int, int]] = collections.Counter()
    enumerated = 0
    for source, first in out.items():
        if len(first) > 256:
            continue
        for actual_r1, middle in first:
            r1 = packed_label(actual_r1, middle)
            second = out.get(middle, [])
            if len(second) > 256:
                continue
            for actual_r2, step2 in second:
                r2 = packed_label(actual_r2, step2)
                third = out.get(step2, [])
                if len(third) > 256:
                    continue
                for actual_r3, target in third:
                    r3 = packed_label(actual_r3, target)
                    if target == source:
                        continue
                    total[r1, r2, r3] += 1
                    for role in pair_roles.get((source, target), []):
                        support[role, r1, r2, r3] += 1
                    enumerated += 1
    return dict(out=out, prior=prior, domains=domains, exact=exact,
                total=total, support=support, enumerated=enumerated)


def replay(q: tuple[int, int, list[int]], filtered: set[int], model: dict) -> dict:
    role, value, cues = q
    known = cues[0] % VALUES
    out = model["out"]
    paths: collections.Counter[int] = collections.Counter()
    raw = 0
    first = out.get(known, [])
    if len(first) <= 256:
        for actual_r1, middle in first:
            r1 = packed_label(actual_r1, middle)
            second = out.get(middle, [])
            if len(second) > 256:
                continue
            for actual_r2, step2 in second:
                r2 = packed_label(actual_r2, step2)
                third = out.get(step2, [])
                if len(third) > 256:
                    continue
                for actual_r3, candidate in third:
                    r3 = packed_label(actual_r3, candidate)
                    if candidate == value:
                        raw += 1
                    if candidate == known:
                        continue
                    support = model["support"][role, r1, r2, r3]
                    total = model["total"][r1, r2, r3]
                    if support >= 10 and total >= 20:
                        weight = round_div(1024 * support, total)
                        if weight > 0:
                            paths[candidate] += weight
    active = set(model["domains"].get(role, set())) | set(paths) | {value}
    prior = model["prior"]
    exact = model["exact"]

    def score(candidate: int, mode: str) -> int:
        ps = paths[candidate]
        if mode == "path":
            return ps
        direct = int((known, role, candidate) in exact)
        return 10000 * direct + (4 if mode == "direct4" else 1) * ps + bucket(
            prior[role, candidate])

    ranks = {}
    for mode in ("path", "direct1", "direct4"):
        own = score(value, mode)
        candidates = [c for c in active if c != value and c not in filtered]
        greater = sum(score(c, mode) > own for c in candidates)
        tied = sum(score(c, mode) == own for c in candidates)
        outside = VALUES - len(active) - len(filtered - active)
        if own == 0:
            tied += outside
        elif own < 0:
            greater += outside
        ranks[mode] = 2 + 2 * greater + tied
    return {**ranks, "target_path_score": paths[value], "raw_target_paths": raw}


def main() -> None:
    global USE_CORRECTED
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    USE_CORRECTED = args.corrected
    variant = "three_edge_rule_corrected" if USE_CORRECTED else "three_edge_rule"
    result = {"method": "Independent Python replay of Tern three-edge path and full-rank logic",
              "corrected_relation_labels": USE_CORRECTED,
              "samples": {}}
    for seed in (903101, 903102, 903103):
        data = DATA / f"tern_fbauto_resplit_{seed}_nary"
        model = build(data)
        with gzip.open(HERE / f"fbauto_resplit_{seed}_{variant}_full.log.gz", "rt") as f:
            lines = f.readlines()
        reported = {row["split"]: row for row in (fields(line) for line in lines)
                    if "split" in row and "queries" in row}
        train = fields(next(line for line in lines if line.startswith("TRAIN ")))
        assert model["enumerated"] == int(train["paths"])
        assert len(model["total"]) == int(train["path_types"])
        assert len(model["support"]) == int(train["supported_rules"])
        samples = []
        rng = random.Random(seed)
        for split in ("valid", "test"):
            facts = list(map(fact, counted(data / f"{split}.facts.txt")))
            filters = [set(map(int, s.split()[1:])) for s in
                       counted(data / f"{split}.filter.txt")]
            rows = [{k: int(v) for k, v in fields(line).items() if k != "split"}
                    for line in lines if line.startswith(f"QUERY split={split} ")]
            assert len(rows) == int(reported[split]["queries"])
            selected = rng.sample(rows, 12)
            for row in selected:
                index = row["index"]
                own = replay(facts[index], filters[index], model)
                assert all(own[key] == row[key] for key in own), (seed, split, index, own, row)
                samples.append({"split": split, "index": index, **own})
        result["samples"][str(seed)] = {
            "sample_count": len(samples),
            "build": {"paths": model["enumerated"], "path_types": len(model["total"]),
                      "supported_rules": len(model["support"])},
            "ranks": samples,
        }
    suffix = "_corrected" if USE_CORRECTED else ""
    path = HERE / f"fbauto_three_edge_rule{suffix}_verify.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified 72 sampled full-entity ranks across 3 resplits; wrote {path}")


if __name__ == "__main__":
    main()
