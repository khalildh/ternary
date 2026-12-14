"""Learn Git output sizes by probing disposable inputs under measurement errors."""
import json

from tfs import numeric_edit
from tfs.edit_language import extend, train
from .config_requests import EXAMPLES
from .git_config_plan import REVIEW, git, head, propose, repository
from .git_discovery import discover
from .relative_requests import prepare

POOL = (2, 4, 3, 7, 9, 12, 19, 23)
MODES = (("--get-all",), ("--get-regexp",), ("--name-only", "--get-regexp"))


def measure(mode, count):
    data = b"[feed]\n" + b"\trow = abc\n"*count
    return len(git("/", "config", "--file", "-", *mode, "feed.row", data=data).stdout)


def evaluate():
    _, options = discover()
    grammar = train(extend(EXAMPLES, "size capacity", ("measure", "capacity")))
    results = []
    for mode in MODES:
        clean = {x: measure(mode, x) for x in (13, 17)}
        calls = fixed = confirmed = correct = proposals = 0
        for fault in range(3):
            for delta in (1, 2, 4, 8):
                seen = []

                def observe(x):
                    seen.append(x)
                    return measure(mode, x) + (delta if len(seen)-1 == fault else 0)

                fast, pairs = numeric_edit.discover(POOL, observe, assume_affine=True)
                calls += len(pairs)
                seen.clear()
                graph, verified = numeric_edit.discover(POOL, observe)
                confirmed += len(verified)
                seen.clear()
                baseline = [(x, observe(x)) for x in POOL[:2]]
                for x in POOL[2:4]:
                    baseline.append((x, observe(x)))
                    check = numeric_edit.probe_graph(baseline, POOL)
                    if check(check.fresh())[1]["count"].item() == 1:
                        break
                fixed += len(baseline)
                if any(numeric_edit.predict(g, x) != y for g in (check, fast) for x, y in clean.items()):
                    raise AssertionError("comparison failed")
                correct += sum(numeric_edit.predict(graph, x) == clean[x] for x in (13, 17))
                if delta != 1:
                    continue
                request = "size buffer, remove trace and rename client to service"
                before = b"[client]\n\tbuffer = 13\n\ttrace = 1\n[other]\n\tbuffer = 4\n"
                expected = f"[service]\n\tbuffer = {clean[13]}\n[other]\n\tbuffer = 4\n".encode()
                slots, ids, verify = prepare(grammar, {"measure": graph}, request, before, options)
                with repository(before) as root:
                    status = propose(root, head(root), slots, ids, verifier=verify)
                    proposals += int(status == "created" and
                                     git(root, "show", REVIEW+":service.conf").stdout == expected)
        results.append(dict(mode=list(mode), trials=12, active_calls=calls, fixed_calls=fixed,
                            confirmed_calls=confirmed, correct=correct, predictions=24, proposals=proposals))
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
