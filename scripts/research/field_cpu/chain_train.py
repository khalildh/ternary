"""Four-step curriculum with program and root operand holdouts."""
import argparse
from itertools import product
from pathlib import Path
import random
import subprocess

import numpy as np

from .agent_trial import TOOLS, TEST, circuit, execute
from .lowered_train import conversations, D

WIDTH = 4
T = 56
MIX = (0, 1, 2, 3, 3, 4, 4, 4)


def programs(n, held=False):
    return [p for i, p in enumerate(product(TOOLS, repeat=n))
            if (n > 2 and i % 7 == 3) == held]


def prepare(data, out):
    out.mkdir(exist_ok=False)
    net = circuit(data)
    rng = random.Random(721)
    groups = [[] for _ in range(5)]
    validation = []
    for n in range(1, 5):
        choices = programs(n)
        for records, count in ((groups[n], 1600), (validation, 32)):
            end = len(records)+count
            while len(records) < end:
                a = rng.randrange(16) if records is groups[n] else 16
                b = rng.randrange(10)
                if (a, b) in TEST:
                    continue
                trace = execute(net, rng.choice(choices), a, b)
                if trace[-1][-1] is None:
                    continue
                *children, root = conversations(trace, WIDTH)
                records.append(root)
                if records is groups[n]:
                    groups[0].extend(children)
    rng.shuffle(validation)
    for name, rows in (("train", sum(groups, [])), ("valid", validation)):
        tokens, masks = [], []
        for row, mask in rows:
            assert len(row) == len(mask) <= T
            tokens.extend(row + [D.PAD]*(T-len(row)))
            masks.extend(mask + [0]*(T-len(row)))
        np.array(tokens+[D.PAD], dtype="<u2").tofile(out / f"{name}.bin")
        np.array(masks+[0], dtype="u1").tofile(out / f"{name}.mask.bin")
    return list(map(len, groups))


def train(trainer, source, data, out, steps=2000):
    out.mkdir(exist_ok=False)
    counts = prepare(data, out / "data")
    rng = random.Random(848)
    starts = [T*(sum(counts[:k])+rng.randrange(counts[k])) for _ in range(steps) for k in MIX]
    np.save(out / "starts.npy", np.array(starts, dtype="<i8"))
    subprocess.run([trainer.resolve(), "train", out / "run", f"from={source}", f"batch={len(MIX)}",
                    f"seq={T}", f"tokens={len(starts)*T}", "eval_tokens=1792", "ckpt_every=500",
                    f"data={out}/data", f"starts={out}/starts.npy"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "source", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=2000)
    train(**vars(p.parse_args()))
