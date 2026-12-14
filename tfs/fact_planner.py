"""Finite deterministic planning from grounded facts, preconditions and effects."""
import argparse
import json
from pathlib import Path

from .goal_planner import Graph, compile_planner, problem


def names(values):
    if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
        raise ValueError("expected a list of nonempty fact names")
    return frozenset(values)


def prepare(spec, limit=256):
    """Enumerate the reachable model without using goals to choose transitions."""
    if set(spec) - {"initial", "actions", "require", "exclude"}:
        raise ValueError("unknown problem fields")
    initial = names(spec["initial"])
    require, exclude = names(spec.get("require", [])), names(spec.get("exclude", []))
    if require & exclude or not (require or exclude):
        raise ValueError("empty or conflicting goal")
    actions = spec["actions"]
    if not isinstance(actions, dict) or not 1 <= len(actions) <= 64:
        raise ValueError("expected 1 to 64 named actions")
    rules = []
    fields = ("require", "exclude", "add", "remove")
    for label, rule in actions.items():
        if not label or not isinstance(rule, dict) or set(rule)-set(fields):
            raise ValueError("invalid action")
        yes, no, add, remove = [names(rule.get(k, [])) for k in fields]
        if yes & no or add & remove:
            raise ValueError("contradictory action")
        rules.append((yes, no, add, remove))
    states = [initial]
    index = {initial: 0}
    edges = []
    for s in states:
        row = []
        for yes, no, add, remove in rules:
            if not yes <= s or no & s:
                row.append(-1)
                continue
            nxt = (s - remove) | add
            if nxt not in index:
                if len(states) >= limit:
                    raise ValueError("reachable state limit exceeded")
                index[nxt] = len(states)
                states.append(nxt)
            row.append(index[nxt])
        edges.append(row)
    goals = [i for i, s in enumerate(states) if require <= s and not exclude & s]
    if not goals:
        # An isolated target represents a logically possible but inaccessible goal.
        goals = [len(states)]
        edges.append([-1]*len(actions))
    graph = compile_planner(len(edges), len(actions))
    graph.initial.update(problem(edges, 0, goals))
    graph.meta.update(labels=list(actions), facts=[sorted(s) for s in states])
    return graph


def solve(graph):
    s = graph.fresh()
    plan = []
    for _ in range(graph.meta["states"]):
        s, obs = graph(s)
        if not obs["active"].item():
            return dict(reached=bool(obs["reached"].item()), plan=plan,
                        final=graph.meta["facts"][s["current"].item()])
        plan.append(graph.meta["labels"][obs["action"].item()])
    raise RuntimeError("non-decreasing path")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("problem", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    graph = prepare(json.loads(args.problem.read_text()))
    if args.export:
        args.export.mkdir(exist_ok=False)
        graph.save(args.export)
        graph = Graph.load(args.export)
    print(json.dumps(solve(graph)))
