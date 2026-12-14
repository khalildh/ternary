"""Infer migration checks and select Git actions from the same examples."""
from functools import partial
import json
import random

from tfs.config_contract import accepts, train
from .git_config_plan import REVIEW, git, head, learn, propose, repository

CASES = (("legacy", "worker", "trace", "retries", "3"),
         ("cache", "storage", "debug", "capacity", "512"),
         ("frontend", "service", "verbose", "timeout", "45"))


def fixture(case, i, migrated=False):
    old, new, obsolete, setting, value = case
    removed = "" if migrated else f"\t{obsolete} = {i%2}\n"
    preserved = f"\textra{i} = untouched\n# held out\n" if i >= 2 else ""
    return (f"# config {i}\n[{new if migrated else old}]\n\tpath = /opt/service{i}\n"
            f"{removed}{preserved}\t{setting} = {value if migrated else i+10}\n"
            f"[other]\n\t{setting} = keep{i}\n").encode()


def evaluate(seed=702):
    rng = random.Random(seed)
    results = []
    for case in CASES:
        old, new, obsolete, setting, value = case
        slots = [("--unset", f"{old}.{obsolete}"), ("--rename-section", old, new),
                 ("--replace-all", f"{new}.{setting}", value), ("--unset", f"{new}.path"),
                 ("--replace-all", f"other.{setting}", value)]
        rng.shuffle(slots)
        examples = [(fixture(case, i), fixture(case, i, True)) for i in range(2)]
        verifier = partial(accepts, train(examples))
        plan = learn(slots, examples)
        if plan["status"] != "solved":
            raise ValueError(plan["status"])
        correct = rejected = 0
        for i in range(2, 6):
            before, after = fixture(case, i), fixture(case, i, True)
            with repository(before) as root:
                base = head(root)
                status = propose(root, base, slots, plan["ids"], verifier=verifier)
                correct += int(status == "created" and head(root) == base
                               and git(root, "show", REVIEW+":service.conf").stdout == after)
            corruptions = [after.replace(a, b) for a, b in (
                (b"untouched", b"overwritten"), (b"# held out\n", b""),
                (b"keep", b"wrong"), (b"/opt/", b"/tmp/"),
                (b" = "+value.encode()+b"\n", b" = 0\n"))]
            rejected += sum(not verifier(before, wrong) for wrong in corruptions)
        results.append(dict(section=old, steps=len(plan["ids"]), verified=correct, rejected=rejected))
    return dict(seed=seed, examples_per_task=2, files_per_task=4, corruptions_per_file=5, results=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
