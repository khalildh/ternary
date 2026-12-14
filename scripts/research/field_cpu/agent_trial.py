"""Outcome-supervised continual action selection with Tern's compiled skills."""
import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from tfs.actor_graph_curriculum import D, OPS, V, leaf, region, state_features
from .continual import Replay, fit
from .continual_trial import features
from .pilot import ROOT, Stream, encode, tokenizer

TOOLS = [OPS[k] for k in (("calc", "add"), ("calc", "sub"), ("calc", "mul"),
                          ("sort", "min"), ("sort", "max"))]
# All one- and two-call programs. Step two consumes step one's return and 2.
PROGRAMS = [(a,) for a in TOOLS] + [(a, b) for a in TOOLS for b in TOOLS]
TRAIN = ((5, 2), (4, 1), (3, 3), (6, 2), (2, 1), (1, 1), (0, 0))
TEST = ((7, 2), (5, 3), (4, 3), (6, 1), (3, 2), (7, 1), (5, 1), (4, 2))
# Keep scoring specifications separate from the deployment interface.
TASKS = (
    ("add the numbers", "sum the two values", "compute the total", "combine by addition"),
    ("subtract the second number", "take the difference", "subtract right from left", "deduct the latter"),
    ("multiply the numbers", "multiply both values", "compute the product", "find their product"),
    ("pick the smaller number", "take the minimum", "return the lower value", "choose the lesser"),
    ("pick the larger number", "take the maximum", "return the higher value", "choose the greater"),
    ("double the sum", "add and then double", "twice the total", "multiply their sum by two"),
    ("double the difference", "subtract and then double", "twice the difference", "multiply their difference by two"),
    ("double the smaller number", "take the minimum and double it", "twice the lower value", "double the lesser"),
)
FRAMES = ("Please {}.", "I need you to {}.", "Can you {}?", "Task: {}.", "First, {}.",
          "Your job is to {}.", "For this pair, {}.", "Could you {}?")
HELD = ("Now {}.", "For these inputs, {}.", "Would you {}?", "Please go ahead and {}.")


def prompts(task):
    train = [frame.format(phrase) for phrase in TASKS[task][:3] for frame in FRAMES]
    familiar = [frame.format(phrase) for phrase in TASKS[task][:3] for frame in HELD]
    novel = [frame.format(TASKS[task][3]) for frame in HELD]
    return train + familiar + novel


def prepare(model, library, out):
    out.mkdir(exist_ok=False)
    skill = out / "skill"
    skill.mkdir()
    subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_multi_skill_net.tern"),
                    str(skill.resolve())], check=True, cwd=ROOT)
    stream = Stream(model, library)
    tok = tokenizer(model)
    data = [[features(stream, encode(tok, q)) for q in prompts(i)] for i in range(len(TASKS))]
    np.save(out / "states.npy", np.array(data))


def reference(task, a, b):
    return (a+b, a-b, a*b, min(a, b), max(a, b), 2*(a+b), 2*(a-b), 2*min(a, b))[task]


def circuit(directory):
    net = region.NumericCircuit(directory / "skill", V)
    net.fast = bool(shutil.which("clang"))
    return net


def execute(net, program, a, b):
    if not 0 <= a <= 30 or not 0 <= b <= 30:
        raise ValueError("operands outside circuit")
    trace = []
    for op in program:
        if op not in TOOLS:
            raise ValueError("unknown tool")
        frame = leaf(a, op, b, 2) + [D.PUBLISH]
        result = net(live=1, token_mode=0, **state_features([]),
                     **{f"t{i}": token for i, token in enumerate(frame)})
        value = int(result["sum"]) if result["valid"] else None
        trace.append((op, a, b, value))
        if value is None:
            break
        a, b = value, 2
    return trace


def discover(net, examples):
    """Admit a program only when the observed rewards identify a single action."""
    examples = tuple(examples)
    if not examples or any(type(v) is not int or not 0 <= v <= 30
                           for a, b, expected in examples for v in (a, b, expected)):
        raise ValueError("provide numeric outcomes in range 0..30")
    winners = []
    for action, program in enumerate(PROGRAMS):
        if all(execute(net, program, a, b)[-1][-1] == expected for a, b, expected in examples):
            winners.append(action)
    if len(winners) != 1:
        raise ValueError(f"ambiguous or unsatisfied outcomes {winners}")
    return winners[0]


def identify(net, task):
    samples = [(a, b, reference(task, a, b)) for a, b in TRAIN]
    return discover(net, samples)


# Evaluation only. The policy has no access to the operation sequence or reward.
GOLD = [(15,), (85,), (86,), (87,), (88,), (15, 86), (85, 86), (87, 86)]


def assess(net, head, states, task):
    predictions = head.predict(states[task, 24:]).ravel()
    counts = [0, 0, 0, 0]
    for i, prediction in enumerate(predictions):
        a, b = TEST[i % len(TEST)]
        trace = execute(net, PROGRAMS[prediction], a, b)
        answer = trace[-1][-1] == reference(task, a, b)
        exact = answer and tuple(t[0] for t in trace) == GOLD[task]
        counts[0] += int(exact and i < 12)
        counts[1] += int(exact and i >= 12)
        counts[2] += int(answer)
        counts[3] += int(trace[-1][-1] is None)
    return counts


def train(data, out):
    out.mkdir(exist_ok=False)
    net = circuit(data)
    states = np.load(data / "states.npy")
    rows = []
    for seed in (17, 31, 53):
        order = list(range(len(TASKS)))
        random.Random(seed).shuffle(order)
        arms = {"sequential": None, "recent": Replay(48, 30), "balanced": Replay(48, 30, True),
                "full": Replay(192, 30)}
        previous = None
        for stage in range(1, 5):
            tasks = order[2*stage-2:2*stage]
            labels = [identify(net, t) for t in tasks]
            x = states[tasks, :24].reshape(-1, 768)
            y = np.repeat(labels, 24)[:, None]
            keys = np.arange(48) + 48*(stage-1)
            for arm, memory in arms.items():
                if memory is None:
                    head = previous = fit(x, y, len(PROGRAMS), previous)
                else:
                    head = memory.update(keys, x, y)
                    path = out / f"{arm}-{seed}.npz"
                    memory.save(path)
                    arms[arm] = Replay.load(path)
                    if not np.array_equal(arms[arm].head.weights, head.weights):
                        raise ValueError("weight drift across restart")
                    head = arms[arm].head
                scores = [assess(net, head, states, t) for t in order[:2*stage]]
                rows.append(dict(seed=seed, stage=stage, order=order, arm=arm, scores=scores))
                if stage == 4:
                    head.export(out / f"{arm}-{seed}.npy")
                    print(seed, arm, np.sum(scores, axis=0), flush=True)
    (out / "results.json").write_text(json.dumps(rows)+"\n")


def native_actions(model, reader, binary, checkpoint, requests):
    tok = tokenizer(model)
    with TemporaryDirectory() as tmp:
        queries = Path(tmp) / "requests"
        rows = []
        for request in requests:
            tokens = encode(tok, request)
            if not 1 <= len(tokens) <= 64:
                raise ValueError("request must have 1 to 64 tokens")
            rows.append(",".join(map(str, tokens)))
        queries.write_text("\n".join(rows)+"\n")
        output = subprocess.check_output([reader.resolve(), binary, checkpoint, queries], text=True)
    actions = list(map(int, output.splitlines()))
    if len(actions) != len(rows) or any(not 0 <= a < len(PROGRAMS) for a in actions):
        raise ValueError("invalid policy result")
    return actions


def run(model, reader, binary, data, checkpoint, request, a, b):
    action, = native_actions(model, reader, binary, checkpoint, [request])
    trace = execute(circuit(data), PROGRAMS[action], a, b)
    print(json.dumps(dict(trace=trace, answer=trace[-1][-1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, names in ((prepare, ("model", "library", "out")), (train, ("data", "out")),
                      (run, ("model", "reader", "binary", "data", "checkpoint"))):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        for name in names:
            cmd.add_argument(name, type=Path)
        if fn == run:
            cmd.add_argument("request")
            cmd.add_argument("a", type=int)
            cmd.add_argument("b", type=int)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
