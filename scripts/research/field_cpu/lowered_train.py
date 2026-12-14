"""Train the integer actor's protocol from private root/child conversations."""
import argparse
from pathlib import Path
import random
import subprocess

import numpy as np

from tfs import actor_mid_data as D
from tfs.actor_graph_curriculum import leaf
from .agent_trial import PROGRAMS, TEST, circuit, execute

T = 32
BATCH = 8


def prompt(a, b, program, width=2):
    if not 1 <= len(program) <= width:
        raise ValueError("invalid program length")
    return [D.BOS, D.CHAIN, D.NUM+a, program[0], D.NUM+b,
            *program[1:], *([D.UNKNOWN]*(width-len(program))), D.QEND]


def conversations(trace, width=2):
    """Only train on policy decisions. The compiled graph supplies results."""
    _, a, b, _ = trace[0]
    root = prompt(a, b, [op for op, *_ in trace], width)
    mask = [0]*len(root)
    for op, left, right, value in trace:
        question = leaf(left, op, right, 2)
        answer = D.NUM+value
        yield question+[answer, D.PUBLISH, answer, D.RET], [0]*7+[1]*3
        root.extend([D.ASK, *question, D.GO, D.RESULT, answer, D.DONE])
        mask.extend([1]*8+[0]*3)
    yield root+[D.PUBLISH, answer, D.RET], mask+[1]*3


def prepare(data, out):
    out.mkdir(exist_ok=False)
    net = circuit(data)
    groups = [[], [], []]
    for a in range(16):
        for b in range(10):
            if (a, b) in TEST:
                continue
            for program in PROGRAMS:
                trace = execute(net, program, a, b)
                if trace[-1][-1] is None:
                    continue
                *children, root = conversations(trace)
                groups[0].extend(children)
                groups[len(program)].append(root)
    rng = random.Random(341)
    for name in ("train", "valid"):
        tokens, masks = [], []
        for group in groups:
            if name == "train":
                records = group
            else:
                # Disjoint root operands for diagnostics, never used for updates.
                records = []
                for program in PROGRAMS:
                    trace = execute(net, program, 16, 1)
                    if trace[-1][-1] is not None:
                        records.extend(conversations(trace))
            rng.shuffle(records)
            for row, mask in records:
                tokens.extend(row+[D.PAD]*(T-len(row)))
                masks.extend(mask+[0]*(T-len(row)))
            if name == "valid":
                break
        np.array(tokens+[D.PAD], dtype="<u2").tofile(out / f"{name}.bin")
        np.array(masks+[0], dtype="u1").tofile(out / f"{name}.mask.bin")
    return list(map(len, groups))


def train(trainer, data, out, steps=2400):
    out.mkdir(exist_ok=False)
    corpus = out / "corpus"
    counts = prepare(data, corpus)
    rng = random.Random(843)
    starts = []
    for _ in range(steps):
        for k in (0, 0, 1, 1, 2, 2, 2, 2):
            starts.append(T*(sum(counts[:k])+rng.randrange(counts[k])))
    np.save(out / "starts.npy", np.array(starts, dtype="<i8"))
    subprocess.run([trainer.resolve(), "train", out / "run", "vocab=94", "dim=64", "layers=2",
                    "heads=4", "ffn_dk=8", f"batch={BATCH}", f"seq={T}", f"tokens={steps*BATCH*T}",
                    "eval_tokens=512", "ckpt_every=400", f"data={corpus}", f"starts={out}/starts.npy"],
                   check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=2400)
    train(**vars(p.parse_args()))
