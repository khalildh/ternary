"""Check induced schemas against unseen transitions and independent bitset BFS."""
from collections import deque
import json
import random

from tfs.discovery import discover
from tfs.relational_world import compile_task, fit, ground, solve

BITS = 7
N = 1 << BITS


def dynamics(rng):
    # Random masks, no meanings attached to predicate or action names.
    rules = {}
    for i in range(12):
        a, b, effect = rng.sample(range(BITS), 3)
        mask = (1 << a) | (1 << b)
        rules[f"a{i}"] = (mask, rng.randrange(N) & mask, 1 << effect, rng.randrange(2))
    return rules


def step(rule, x):
    mask, match, bit, value = rule
    if x & mask != match:
        return None
    return x | bit if value else x & ~bit


def facts(x, obj):
    return [f"p{i} {obj}" for i in range(BITS) if x & (1 << i)]


def distances(rules, start):
    queue = deque([start])
    dist = {start: 0}
    while queue:
        x = queue.popleft()
        for rule in rules.values():
            y = step(rule, x)
            if y is not None and y not in dist:
                dist[y] = dist[x]+1
                queue.append(y)
    return dist


def observation(verb, rule, x, obj):
    y = step(rule, x)
    return dict(action=f"{verb} {obj}", before=facts(x, obj),
                after=None if y is None else facts(y, obj))


def predict(rule, before):
    s = set(before)
    if not set(rule["require"]) <= s or s.intersection(rule["exclude"]):
        return None
    return sorted((s-set(rule["remove"])) | set(rule["add"]))


def active(rules, order, result):
    # Training pool excludes the reserved quarter even for counterfactuals.
    def seeds(action):
        v = action.split()[0]
        for x in order[v][:96]:
            yield facts(x, "source")

    def available(action, state):
        x = sum(1 << int(atom.split()[0][1:]) for atom in state)
        return x in order[action.split()[0]][:96]

    def probe(action, before):
        result["probes"] += 1
        x = sum(1 << int(atom.split()[0][1:]) for atom in before)
        v = action.split()[0]
        assert x in order[v][:96]
        return observation(v, rules[v], x, "source")["after"]

    return discover({v+" source": facts(N-1, "source") for v in rules}, probe, seeds, available)


def trial(seed, count):
    rng = random.Random(seed)
    rules = dynamics(rng)
    order = {v: rng.sample(range(N), N) for v in rules}
    rows = [observation(v, r, x, f"train{x}") for v, r in rules.items() for x in order[v][:count]]
    # Select the longest reachable task from eight fixed starts independently of the fit.
    candidates = []
    for start in rng.sample(range(N), 8):
        d = distances(rules, start)
        target = max(d, key=d.get)
        candidates.append((d[target], start, target))
    distance, start, target = max(candidates)
    task = dict(initial=facts(start, "new"), require=facts(target, "new"),
                exclude=facts(N-1-target, "new"), actions=[v+" new" for v in rules])
    result = dict(seed=seed, distance=distance, exact=0, valid_exact=0, valid=0,
                  held_out=0, probes=len(rows), optimal=False, status="insufficient")
    # Keep the same held-out quarter for every training size.
    for verb, rule in rules.items():
        hidden = order[verb][-N//4:]
        result["held_out"] += len(hidden)
        result["valid"] += sum(step(rule, x) is not None for x in hidden)
    if not count:
        try:
            model, rows = active(rules, order, result)
            assert result["probes"] == len(rows)
        except ValueError as exc:
            if "insufficient probe coverage" not in str(exc):
                raise
            return result
    elif any(not any(step(rule, x) is not None for x in order[v][:count]) for v, rule in rules.items()):
        return result
    else:
        model = fit(rows)
    for v, rule in rules.items():
        induced = ground(model, v+" new")
        for x in order[v][-N//4:]:
            expected = observation(v, rule, x, "new")
            ok = predict(induced, expected["before"]) == expected["after"]
            result["exact"] += ok
            result["valid_exact"] += ok and expected["after"] is not None
    plan = solve(compile_task(model, task))
    x = start
    for action in plan["plan"]:
        x = step(rules[action.split()[0]], x)
        if x is None:
            break
    success = plan["reached"] and x == target
    result.update(status="reached" if success else "failed",
                  optimal=success and len(plan["plan"]) == distance)
    return result


def evaluate(n=50):
    for count in (24, 48, 96, 0):
        results = [trial(seed, count) for seed in range(n)]
        totals = {k: sum(row[k] for row in results)
                  for k in ("exact", "held_out", "valid_exact", "valid", "optimal", "distance", "probes")}
        totals["insufficient"] = sum(row["status"] == "insufficient" for row in results)
        totals["worlds"] = n
        totals["samples_per_action"] = count or "active"
        totals["missed_seeds"] = [row["seed"] for row in results if not row["optimal"]]
        print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    evaluate()
