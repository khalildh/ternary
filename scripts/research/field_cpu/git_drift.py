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
    if not 0 <= active < len(rules):
        raise ValueError("invalid active rule")
    base = head(root)
    original = git(root, "show", base+":service.conf").stdout
    events = []
    for attempt in range(attempts):
        monitor = rule_monitor.compile_monitor(rules, CHECKS)
        slots, ids, verify = prepare(grammar, {"measure": rules[active]}, request, original, options)
        decision = None

        def validate(before, after):
            nonlocal decision
            if not verify(before, after):
                return False
            decision = rule_monitor.check(monitor, active, observe)
            return decision[0]

        status = propose(root, base, slots, ids, verifier=validate)
        if status != "rejected" or decision is None or decision[0]:
            return status, rules, active, events
        if attempt+1 == attempts:
            break
        _, route = decision
        if route >= 0:
            active = route
            events.append("reuse")
            continue
        try:
            candidate, _ = numeric_edit.discover(POOL, observe)
        except ValueError:
            events.append("inconclusive")
            continue
        # A transient measurement error can lead back to the same rule.
        _, match = rule_monitor.check(monitor, active, lambda x: numeric_edit.predict(candidate, x))
        if match >= 0:
            active = match
            events.append("reconfirm")
        else:
            active = len(rules)
            rules = (*rules, candidate)
            events.append("learn")
    return "unstable", rules, active, events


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
