"""Ground Git config help options on private probes, then bind learned edit rules."""
from functools import partial
import json
import re

import numpy as np

from tfs.config_contract import accepts, train
from tfs.tensor_recurrence import Graph
from .contract_eval import CASES, fixture
from .git_config_plan import REVIEW, edit, git, head, learn, propose, repository

# Execution boundary for the installed Git binary. No editor, paths or shell.
ALLOWED = frozenset(("--get", "--get-all", "--add", "--unset", "--unset-all",
                     "--replace-all", "--rename-section", "--remove-section"))
PROBE = b"[sample]\n\tcolor = blue\n\tdepth = 7\n"
EFFECTS = (PROBE.replace(b"[sample]", b"[fresh]"),
           PROBE.replace(b"\tcolor = blue\n", b""),
           PROBE.replace(b"blue", b"green"))
ARGUMENTS = (("sample", "fresh"), ("sample.color",), ("sample.color", "green"))


def signatures(manual):
    """Extract required argument counts from the C-locale Action section."""
    actions = manual.partition("\nAction\n")[2].partition("\n\n")[0]
    result = {}
    for line in actions.splitlines():
        match = re.fullmatch(r"\s*(--[a-z-]+)\s+[^:]+:\s+([^\[]+)(?:\[.*)?", line)
        if match and match[1] in ALLOWED:
            result[match[1]] = len(match[2].split())
    return result


def effect_graph(count, width):
    """Match command outputs to desired example edits. Prefer the first exact match."""
    g = Graph()
    op, c = g.op, g.const
    replies = g.state("replies", np.zeros((3, count, width), np.int64))
    targets = g.state("targets", np.zeros((3, 1, width), np.int64))
    g.outputs.update(replies=replies, targets=targets)
    mismatch = op("max", op("abs", op("sub", replies, targets)), axis=2)
    match = op("sub", c(1), op("sign", mismatch))
    priority = op("max", op("mul", match, c(np.arange(count, 0, -1))), axis=1)
    g.observers.update(choice=op("where", priority, op("sub", c(count), priority), c(-1)))
    return g


def discover():
    result = git("/", "config", "--file", "/dev/null", "-h", check=False)
    options = signatures((result.stdout+result.stderr).decode())
    if not options:
        raise ValueError("no supported Git config signatures")
    graph = effect_graph(len(options), 128)
    state = graph.fresh()
    for i, args in enumerate(ARGUMENTS):
        state["targets"][i, 0, :len(EFFECTS[i])] = np.frombuffer(EFFECTS[i], np.uint8).astype(np.int64)+1
        for j, (option, arity) in enumerate(options.items()):
            if arity == len(args):
                output = edit((option, *args), PROBE)
                if len(output) <= 128:
                    state["replies"][i, j, :len(output)] = np.frombuffer(output, np.uint8).astype(np.int64)+1
    chosen = graph(state)[1]["choice"]
    return options, [list(options)[i] if i >= 0 else None for i in chosen]


def bind(contract, options):
    """Instantiate the discovered interfaces using only the learned contract."""
    keys = contract.meta["keys"]
    sections = contract.meta["sections"]
    rules = contract(dict(addresses=np.arange(1, len(keys)+1)))[1]["rule"]
    renamed = sections.copy()
    slots = []
    for address, rule in zip(keys, rules):
        if "." not in address and rule > 0:
            index = int(address)-1
            renamed[index] = contract.meta["literals"][str(rule)].strip()[1:-1]
            slots.append((options[0], sections[index], renamed[index]))
    for address, rule in zip(keys, rules):
        if "." not in address or rule < 0:
            continue
        section, key = address.split(".")
        index = int(section)-1
        for name in dict.fromkeys((sections[index], renamed[index])):
            qualified = f"{name}.{key}"
            if not rule:
                slots.append((options[1], qualified))
            else:
                line = contract.meta["literals"][str(rule)]
                value = line.partition("=")[2].strip()
                if not value or value.startswith("-"):
                    raise ValueError("unsupported value")
                slots.append((options[2], qualified, value))
    if not slots or any(slot[0] not in ALLOWED for slot in slots):
        raise ValueError("missing required edit capability")
    return slots


def evaluate():
    signatures_found, options = discover()
    results = []
    for case in CASES:
        examples = [(fixture(case, i), fixture(case, i, True)) for i in range(2)]
        contract = train(examples)
        slots = bind(contract, options)
        plan = learn(slots, examples)
        if plan["status"] != "solved":
            raise ValueError(plan["status"])
        correct = 0
        for i in range(2, 6):
            with repository(fixture(case, i)) as root:
                status = propose(root, head(root), slots, plan["ids"], verifier=partial(accepts, contract))
                correct += int(status == "created" and
                               git(root, "show", REVIEW+":service.conf").stdout == fixture(case, i, True))
        results.append(dict(program=[slots[i] for i in plan["ids"]], correct=correct))
    return dict(signatures=signatures_found, selected=options, results=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
