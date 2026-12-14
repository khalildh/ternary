"""Induce reusable action schemas from fully observed, deterministic transitions.

Atoms and calls are space-separated predicate and object names. Objects in a
call bind by position. A null after-state denotes a rejected action.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .fact_planner import names, prepare, solve

FIELDS = ("require", "exclude", "add", "remove")


def tokens(text):
    if not isinstance(text, str) or not text or text != " ".join(text.split()):
        raise ValueError("expected single-spaced names")
    return text.split()


def call(text):
    verb, *args = tokens(text)
    if len(set(args)) != len(args):
        raise ValueError("action arguments must be distinct")
    return verb, args


def local(facts, args):
    """Discard unrelated context. Retain zero-argument facts and argument roles."""
    roles = {v: i for i, v in enumerate(args)}
    for fact in facts:
        pred, *objects = tokens(fact)
        if all(o in roles for o in objects):
            yield (pred, *(roles[o] for o in objects))


def guards(conflicts):
    """Greedy cover of observed failures, followed by redundant guard removal."""
    left = conflicts
    selected = []
    while left:
        candidates = set().union(*left)
        if not candidates:
            raise ValueError("failure indistinguishable from success")
        best = min(candidates, key=lambda x: (-sum(x in row for row in left), x))
        selected.append(best)
        left = [row for row in left if best not in row]
    result = set(selected)
    for item in reversed(selected):
        if all(row & (result - {item}) for row in conflicts):
            result.remove(item)
    return result


def fit(samples):
    groups = defaultdict(list)
    for sample in samples:
        verb, args = call(sample["action"])
        before = names(sample["before"])
        after = sample["after"]
        if after is not None:
            after = names(after)
            if len(set(local(before ^ after, args))) != len(before ^ after):
                raise ValueError("effect outside action arguments")
            after = set(local(after, args))
        groups[verb].append((len(args), set(local(before, args)), after))
    if not groups:
        raise ValueError("empty observations")
    model = {}
    for verb, rows in sorted(groups.items()):
        arity = rows[0][0]
        if any(n != arity for n, _, _ in rows):
            raise ValueError("inconsistent action arity")
        ok = [(s, t) for _, s, t in rows if t is not None]
        if not ok:
            raise ValueError(f"no successes for {verb}")
        common = set.intersection(*(s for s, _ in ok))
        possible = set.union(*(s for s, _ in ok))
        add = set.union(*(t-s for s, t in ok))
        remove = set.union(*(s-t for s, t in ok))
        if add & remove or any((s-remove) | add != t for s, t in ok):
            raise ValueError("inconsistent unconditional effects")
        # Only a literal constant across all successes can be a precondition.
        conflicts = [{(True, f) for f in common-s} | {(False, f) for f in s-possible}
                     for _, s, t in rows if t is None]
        if any(not row for row in conflicts):
            raise ValueError("failure indistinguishable from success")
        chosen = guards(conflicts)
        yes = {f for positive, f in chosen if positive} if conflicts else common
        no = {f for positive, f in chosen if not positive}
        rule = {k: [list(atom) for atom in sorted(v)]
                for k, v in zip(FIELDS, (yes, no, add, remove))}
        model[verb] = dict(arity=arity, **rule)
    return model


def ground(model, action):
    verb, args = call(action)
    if verb not in model or model[verb]["arity"] != len(args):
        raise ValueError(f"unknown action or wrong arity: {action}")
    def bind(atom):
        pred, *indices = atom
        if any(type(i) is not int or not 0 <= i < len(args) for i in indices):
            raise ValueError("invalid parameter index")
        return " ".join([pred, *(args[i] for i in indices)])
    return {key: [bind(atom) for atom in model[verb][key]] for key in FIELDS}


def compile_task(model, task, limit=256):
    """The task supplies available calls and goals, never preconditions or effects."""
    actions = task["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
        raise ValueError("provide 1 to 64 calls")
    for key in ("initial", "require", "exclude"):
        for atom in names(task.get(key, [])):
            tokens(atom)
    rules = {action: ground(model, action) for action in actions}
    return prepare(dict(task, actions=rules), limit=limit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("task", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    model = fit(json.loads(args.observations.read_text()))
    graph = compile_task(model, json.loads(args.task.read_text()))
    if args.export:
        args.export.mkdir(exist_ok=False)
        graph.save(args.export)
        (args.export / "rules.json").write_text(json.dumps(model, indent=2)+"\n")
    print(json.dumps(solve(graph)))
