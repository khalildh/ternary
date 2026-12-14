"""Learn single-key transformations, then specialize compound plans to Git snapshots."""
import re

from tfs import numeric_edit, path_edit
from tfs.config_contract import parse
from tfs.edit_language import extend, interpret, train
from .config_requests import render
from .git_config_plan import learn
from .git_discovery import bind_changes


def number(line):
    value = line.partition(b"=")[2].strip()
    if not re.fullmatch(rb"[0-9]{1,6}", value):
        raise ValueError("expected a numeric setting")
    return int(value)


def teach(examples, rules, observations):
    """Each record contains a clause and the files before and after one change."""
    label = f"numeric-{len(rules)}"
    if label in rules or any(op == label for _, op, _ in examples):
        raise ValueError("duplicate rule")
    pairs = []
    for phrase, before, after in observations:
        sections, lines = parse(before)
        updated = dict(parse(after)[1])
        changed = [(k, line) for k, line in lines if k and updated.get(k) != line]
        if len(changed) != 1 or "." not in changed[0][0] or changed[0][0] not in updated:
            raise ValueError("expected one numeric change")
        (address, line), = changed
        scope, key = address.split(".")
        value = number(updated[address])
        if render(before, [("set", key, str(value))], sections[int(scope)-1]) != after:
            raise ValueError("unexpected additional changes")
        if not pairs:
            examples = extend(examples, phrase, (label, key))
            grammar = train(examples)
        try:
            inferred = interpret(grammar, phrase)
        except ValueError as exc:
            raise ValueError("inconsistent wording") from exc
        if inferred != [(label, key)]:
            raise ValueError("inconsistent wording")
        pairs.append((number(line), value))
    return examples, {**rules, label: numeric_edit.train(pairs)}


def prepare(graph, rules, request, original, options, *, section=None):
    edits = interpret(graph, request)
    names = [key for action, key, *_ in edits if action == "rename"]
    if len(names) > 1 or (names and section is not None):
        raise ValueError("conflicting section instructions")
    scope = names[0] if names else section
    sections, lines = parse(original)
    if scope not in sections:
        raise ValueError("expected a known section")
    prefix = str(sections.index(scope)+1) + "."
    source = dict(lines)
    concrete = []
    for action, key, *args in edits:
        if action in rules and rules[action].meta.get("kind") == "path":
            path = source.get(prefix + key, b"").partition(b"=")[2].strip().decode()
            concrete.append(("path", key, path_edit.predict(rules[action], path)))
        elif action in rules:
            current = number(source.get(prefix + key, b""))
            result = numeric_edit.predict(rules[action], current)
            concrete.append(("set", key, str(result)))
        else:
            concrete.append((action, key, *args))
    target = render(original, concrete, section)
    slots = bind_changes([(scope, edit) for edit in concrete], options)
    plan = learn(slots, [(original, target)])
    if plan["status"] != "solved":
        raise ValueError("no verified plan")
    return slots, plan["ids"], lambda x, y: x == original and y == target
