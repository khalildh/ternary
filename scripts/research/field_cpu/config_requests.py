"""Compose language clauses into Git config goals in disposable repositories."""
import json
import re

from tfs.path_edit import components
from tfs.config_contract import parse, train
from tfs.edit_language import ground, interpret, train as language
from .contract_eval import fixture
from .git_config_plan import REVIEW, git, head, learn, propose, repository
from .git_discovery import bind, changes, discover

EXAMPLES = (
    ("rename legacy to worker", "rename", ("legacy", "worker")),
    ("call the cache section storage", "rename", ("cache", "storage")),
    ("remove trace", "remove", ("trace",)),
    ("drop the debug setting", "remove", ("debug",)),
    ("set retries to 3", "set", ("retries", "3")),
    ("use 512 for capacity", "set", ("capacity", "512")),
)


class NeedsSection(ValueError):
    def __init__(self, choices):
        self.choices = choices
        super().__init__("Which section should change? " + ", ".join(choices))


def render(original, edits, section=None):
    """Apply changes only in the explicitly named section."""
    sections, lines = parse(original)
    names = [args for op, *args in edits if op == "rename"]
    if not names and section is None:
        raise NeedsSection(sections)
    if len(names) > 1 or (names and section is not None):
        raise ValueError("conflicting section instructions")
    old, new = names[0] if names else (section, None)
    if old not in sections or (new and (new in sections or not re.fullmatch("[a-z][a-z0-9-]*", new))):
        raise ValueError("invalid or conflicting section name")
    scope = str(sections.index(old)+1)
    changes = {scope:f"[{new}]\n".encode()} if new else {}
    for op, key, *args in edits:
        if op == "rename":
            continue
        address = f"{scope}.{key}"
        if address in changes or address not in dict(lines):
            raise ValueError("unknown or repeated setting")
        if op == "remove":
            changes[address] = b""
        elif op == "path":
            components(args[0])
            changes[address] = f"\t{key} = {args[0]}\n".encode()
        elif op == "set" and re.fullmatch("[0-9]{1,6}", args[0]):
            changes[address] = f"\t{key} = {args[0]}\n".encode()
        else:
            raise ValueError("expected a numeric setting")
    return b"".join(changes.get(k, line) for k, line in lines)


def learn_request(examples, request, pairs):
    """Require all demonstrated changes to replay in a single section."""
    observed = list(changes(train(pairs)))
    if len({name for name, _ in observed}) != 1:
        raise ValueError("expected changes in one section")
    edits = [edit for _, edit in observed]
    section = None if any(e[0] == "rename" for e in edits) else observed[0][0]
    learned = ground(examples, request, edits)
    inferred = interpret(language(learned), request)
    if any(render(before, inferred, section) != after for before, after in pairs):
        raise ValueError("cannot replay demonstration")
    return learned


def prepare(graph, request, inputs, options, *, section=None):
    edits = interpret(graph, request)
    examples = [(x, render(x, edits, section)) for x in inputs]
    contract = train(examples)
    slots = bind(contract, options)
    plan = learn(slots, examples)
    if plan["status"] != "solved":
        raise ValueError("no verified plan")
    return slots, plan["ids"], lambda x, y: render(x, edits, section) == y


def evaluate():
    graph = language(EXAMPLES)
    _, options = discover()
    case = ("backend", "queue", "logging", "threads", "16")
    inputs = [fixture(case, i) for i in range(2)]
    tasks = (
        "Please rename backend to queue, remove logging and set threads to 16.",
        "Use 16 for threads then call the backend section queue and drop the logging setting",
        "Remove logging, set threads to 16, then rename backend to queue",
        "Call the backend section queue and use 16 for threads and remove logging",
    )
    unsupported = (
        "do not rename backend to queue", "rename backend to queue unless busy",
        "rename backend to queue and remove logging only on weekends",
        "rename backend to other", "rename backend to queue and set threads to 16 or 20",
        "rename backend to queue and remove password", "set threads to 16 if safe",
        "rename backend to queue and remove logging and remove logging",
        "rename backend to queue and set threads to 16 and set threads to 32",
        "rename backend to queue and push the changes",
    )
    correct = declined = 0
    for request in tasks:
        slots, ids, verifier = prepare(graph, request, inputs, options)
        for i in range(2, 5):
            with repository(fixture(case, i)) as root:
                result = propose(root, head(root), slots, ids, verifier=verifier)
                correct += int(result == "created" and
                               git(root, "show", REVIEW+":service.conf").stdout == fixture(case, i, True))
    for request in unsupported:
        try:
            render(inputs[0], interpret(graph, request))
        except ValueError:
            declined += 1
    request = "set threads to 16"
    try:
        prepare(graph, request, inputs, options)
    except NeedsSection as question:
        if "backend" not in question.choices:
            raise
    else:
        raise AssertionError("missing section did not trigger clarification")
    slots, ids, verifier = prepare(graph, request, inputs, options, section="backend")
    clarified = 0
    for i in range(2, 5):
        original = fixture(case, i)
        expected = original.replace(f"threads = {i+10}\n".encode(), b"threads = 16\n")
        with repository(original) as root:
            status = propose(root, head(root), slots, ids, verifier=verifier)
            clarified += int(status == "created" and git(root, "show", REVIEW+":service.conf").stdout == expected)
    return dict(clarified=clarified, templates=len(EXAMPLES), requests=len(tasks), files_per_request=3,
                correct=correct, unsupported=len(unsupported), declined=declined)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
