"""Revalidate numeric assumptions after Git edits and before creating a review ref."""
import json

from tfs import numeric_edit, rule_monitor
from tfs.edit_language import extend, train
from .active_numeric import MODES, POOL, measure
from .config_requests import EXAMPLES
from .git_config_plan import REVIEW, git, head, propose, repository
from .git_discovery import discover
from .relative_requests import prepare

CHECKS = (5, 11, 16)


def guarded_proposal(root, grammar, request, options, observe, rules, active, attempts=3):
    """Keep the base pinned across retries. Return an updated immutable rule bank."""
    graph = rule_monitor.controller(rules, CHECKS, active, attempts)
    state = graph.fresh()
    base = head(root)
    original = git(root, "show", base+":service.conf").stdout
    events = []

    def step(read, candidate=None):
        nonlocal state, rules
        state, obs = rule_monitor.advance(graph, state, read)
        if obs["write"].item():
            rules = (*rules, candidate)
        event = rule_monitor.EVENTS[obs["event"].item()]
        if event:
            events.append(event)

    def validate(before, after):
        if not verify(before, after):
            return False
        step(observe)
        return state["phase"].item() == rule_monitor.ACCEPT

    while True:
        active = state["active"].item()-1
        phase = state["phase"].item()
        if phase == rule_monitor.STOP:
            return "unstable", rules, active, events
        if phase == rule_monitor.DISCOVER:
            try:
                candidate, _ = numeric_edit.discover(POOL, observe)
            except ValueError:
                step(None)
            else:
                step(lambda x: numeric_edit.predict(candidate, x), candidate)
            continue
        slots, ids, verify = prepare(grammar, {"measure": rules[active]}, request, original, options)
        previous = state
        status = propose(root, base, slots, ids, verifier=validate)
        if status != "rejected" or state is previous or state["phase"].item() == rule_monitor.ACCEPT:
            return status, rules, state["active"].item()-1, events


def evaluate():
    _, options = discover()
    grammar = train(extend(EXAMPLES, "size capacity", ("measure", "capacity")))
    request = "size buffer, remove trace and rename client to service"
    before = b"[client]\n\tbuffer = 13\n\ttrace = 1\n[other]\n\tbuffer = 4\n"
    rows = []
    for first in range(len(MODES)):
        seed, _ = numeric_edit.discover(POOL, lambda x: measure(MODES[first], x))
        for delay in range(len(CHECKS)):
            rules, active = (seed,), 0
            correct = calls = 0
            events = []
            previous = first
            for offset in (1, 2, 0, 1):
                current = (first+offset) % len(MODES)
                seen = []

                def observe(x):
                    mode = previous if len(seen) < delay else current
                    seen.append(x)
                    return measure(MODES[mode], x)

                with repository(before) as root:
                    status, rules, active, trace = guarded_proposal(
                        root, grammar, request, options, observe, rules, active)
                    events.extend(trace)
                    calls += len(seen)
                    size = measure(MODES[current], 13)
                    expected = f"[service]\n\tbuffer = {size}\n[other]\n\tbuffer = 4\n".encode()
                    correct += int(status == "created" and
                                   git(root, "show", REVIEW+":service.conf").stdout == expected)
                previous = current
            rows.append(dict(first=first, delay=delay, correct=correct, calls=calls, events=events))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
