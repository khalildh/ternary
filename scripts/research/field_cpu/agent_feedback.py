"""Follow-up correction episodes. Keep both original evaluation panels untouched."""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent_trial import (GOLD, PROGRAMS, TEST, TRAIN, assess, circuit, discover, execute,
                          features, prompts, reference)
from .continual import Replay
from .pilot import Stream, encode, tokenizer

ALIASES = ("give me the combined amount", "remove the right value from the left",
           "work out the multiplication", "keep the lesser number", "keep the greater number",
           "add them together twice", "double what remains after subtraction",
           "multiply the lesser by two")
FEEDBACK = ("Kindly {}.", "I want you to {}.", "For this task, {}.", "My request is to {}.")
CHECK = ("Go ahead and {}.", "Will you {}?", "Using these numbers, {}.", "Just {}.")


def correct(net, policy, key, feature, examples):
    """The learner only sees the request state and numeric outcomes."""
    action = policy.head.predict(feature[None]).item()
    if examples and all(execute(net, PROGRAMS[action], a, b)[-1][-1] == expected for a, b, expected in examples):
        return False
    verified = discover(net, examples)
    policy.update([key], feature[None], np.array([[verified]]))
    return True


def evaluate(net, policy, states, checks):
    old = np.sum([assess(net, policy.head, states, i) for i in range(len(ALIASES))], axis=0)
    new = 0
    for i, cases in enumerate(checks):
        for j, action in enumerate(policy.head.predict(cases).ravel()):
            a, b = TEST[(i+j) % len(TEST)]
            trace = execute(net, PROGRAMS[action], a, b)
            new += int(trace[-1][-1] == reference(i, a, b) and PROGRAMS[action] == GOLD[i])
    return [int(old[0]+old[1]), new]


def trial(model, library, data, trained, out):
    out.mkdir(exist_ok=False)
    stream = Stream(model, library)
    tok = tokenizer(model)
    states = np.load(data / "states.npy")
    net = circuit(data)
    texts = [[frame.format(alias) for frame in FEEDBACK+CHECK] for alias in ALIASES]
    old = {q for i in range(len(ALIASES)) for q in prompts(i)}
    flat = [q for row in texts for q in row]
    if old.intersection(flat) or len(set(flat)) != len(flat):
        raise ValueError("prompt overlap")
    inputs = np.array([[features(stream, encode(tok, q)) for q in row] for row in texts])
    results = []
    for seed in (17, 31, 53):
        for arm in ("balanced", "full"):
            policy = Replay.load(trained / f"{arm}-{seed}.npz")
            before = evaluate(net, policy, states, inputs[:, 4:])
            corrected = []
            for j in range(4):
                for i in range(len(ALIASES)):
                    examples = [(a, b, reference(i, a, b)) for a, b in TRAIN]
                    key = 192 + 8*j + i
                    if correct(net, policy, key, inputs[i, j], examples):
                        corrected.append(key)
            path = out / f"{arm}-{seed}.npz"
            policy.save(path)
            policy = Replay.load(path)
            policy.head.export(path.with_suffix(".npy"))
            after = evaluate(net, policy, states, inputs[:, 4:])
            row = dict(arm=arm, seed=seed, before=before, after=after, corrections=corrected)
            print(row, flush=True)
            results.append(row)
    (out / "feedback.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "data", "trained", "out"):
        parser.add_argument(name, type=Path)
    trial(**vars(parser.parse_args()))
