"""Outcome-trained text readouts for short requests and explicit sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .agent_trial import circuit, identify, prompts, PROGRAMS
from .continual import fit
from .continual_trial import features
from .pilot import Stream, encode, tokenizer

EXTRA = (
    ("perform addition", "give the sum", "total both inputs", "add both quantities"),
    ("perform subtraction", "give the difference", "deduct the second value", "subtract these values"),
    ("calculate their product", "perform multiplication", "multiply both inputs", "product of these values"),
    ("choose the lesser value", "select the smaller", "get the minimum", "use the lower one"),
    ("choose the greater value", "select the larger", "get the maximum", "use the higher one"),
    ("give twice the sum", "double their total", "double after addition", "scale the sum by two"),
    ("give twice the difference", "double after subtraction", "scale the difference by two", "double the subtraction result"),
    ("give twice the minimum", "double the lesser value", "double the lower one", "twice the smaller number"),
)
TAIL = (
    ("add two", "increase by two", "plus two", "add 2"),
    ("subtract two", "decrease by two", "minus two", "subtract 2"),
    ("double it", "multiply by two", "times two", "multiply by 2"),
    ("cap at two", "minimum with two", "pick the smaller of it and two", "limit to 2"),
    ("floor at two", "maximum with two", "pick the larger of it and two", "raise to at least 2"),
)
# Separate phrases for the new evaluation, kept out of both training heads.
NEW = (
    "find the sum of both inputs", "compute the difference in order", "multiply the two inputs together",
    "which input is smaller", "which input is larger", "give double their sum",
    "return twice the difference", "give me double the minimum",
)
NEXT = ("increase the result by two", "subtract two from that", "double the result",
        "cap the result at two", "raise the result to at least two")


FIRST = ("put the two values together", "take the second away from the first",
         "find the product of both", "select whichever is less", "keep whichever is bigger")
REST = ("increment by 2", "take away 2", "make that twice as large",
        "use the smaller of that and 2", "choose the bigger of that and 2")


def lexical(text):
    """Stable signed hashing with no dictionary of actions."""
    vector = np.zeros(768, np.int32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        parts = [word] + ["#"+word[i:i+4] for i in range(len(word)-3)]
        for i, part in enumerate(parts):
            key = int.from_bytes(hashlib.blake2s(part.encode(), digest_size=4).digest(), "little")
            vector[key % 768] += (1 if key & 1024 else -1)*(95 if i == 0 else 20)
    return vector


def combine(text, residual):
    return np.clip(lexical(text) + residual.astype(np.int32)//6, -127, 127).astype(np.int8)


def request(stream, tok, text):
    return combine(text, features(stream, encode(tok, text)))


def train(model, library, data, out, feedback=False, replay=False):
    out.mkdir(exist_ok=False)
    stream = Stream(model, library)
    tok = tokenizer(model)
    net = circuit(data)
    states = np.load(data / "states.npy")
    cache = {}
    def embed(text):
        if text not in cache:
            cache[text] = request(stream, tok, text)
        return cache[text]
    labels = [identify(net, i) for i in range(8)]
    rows, targets, panel = [], [], []
    for i in range(8):
        for j, text in enumerate(prompts(i)):
            x = combine(text, states[i, j])
            if j < 24:
                rows.append(x)
                targets.append(labels[i])
            else:
                panel.append(x)
        for phrase in EXTRA[i]:
            for frame in ("{}", "Please {}.", "Can you {}?"):
                rows.append(embed(frame.format(phrase)))
                targets.append(labels[i])
    head = fit(np.stack(rows), np.array(targets)[:, None], len(PROGRAMS))
    head.export(out / "policy.npy")
    # Each explicit clause is one operation. The five primitive classes use
    # the same IDs as the one-call prefix of the program table.
    singles = [(x, y) for x, y in zip(rows, targets) if y < 5]
    for i, phrases in enumerate(TAIL):
        singles.extend((embed(s), labels[i]) for s in phrases)
    if replay:
        for group in (FIRST, REST):
            singles.extend((embed(s), labels[i]) for i, s in enumerate(group))
    elif feedback:
        # Three failed phrases from the first transfer diagnostic become
        # training records. The second transfer panel stays evaluation-only.
        for phrase, task in ((FIRST[3], 3), (REST[0], 0), (REST[1], 1)):
            singles.append((embed(phrase), identify(net, task)))
    step = fit(np.stack([x for x, _ in singles]), np.array([y for _, y in singles])[:, None], 5)
    step.export(out / "step.npy")
    check = [s for i in range(8) for s in prompts(i)[24:]] + list(NEW+NEXT)
    if set(check).intersection(cache):
        raise ValueError("evaluation prompt duplicated")
    fresh = np.stack([embed(s) for s in NEW])
    first = np.stack([embed(s) for s in NEW[:5]])
    tail = np.stack([embed(s) for s in NEXT])
    np.savez(out / "queries.npz", panel=panel, fresh=fresh, first=first, tail=tail)
    print("selector", int((head.predict(np.stack(panel)).ravel() == np.repeat(labels,16)).sum()),
          head.predict(fresh).ravel(), step.predict(first).ravel(), step.predict(tail).ravel())
    (out / "training.json").write_text(json.dumps(dict(requests=len(rows), clauses=len(singles), labels=labels)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "data", "out"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true")
    mode.add_argument("--replay", action="store_true")
    train(**vars(p.parse_args()))
