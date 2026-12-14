"""Learn bounded deterministic scalar dynamics from partial outcome observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent_trial import TOOLS, circuit
from .goal_train import transitions

ACTIONS = tuple((op, rhs) for op in TOOLS for rhs in range(31))
STATES = 31


def predict(weights):
    slope, bias, low, high = weights.T
    y = np.clip(np.arange(STATES)[:, None]*slope+bias, low, high)
    return np.where((y >= 0) & (y < STATES), y, -1)


def fit(x, y):
    """Integer empirical risk minimization. Columns are anonymous action IDs.

    Infer bounds from the observed range, allowing invalid transitions
    outside either end. Prefer simpler slopes when observations tie.
    """
    if (x.ndim != 1 or y.ndim != 2 or len(x) != len(y) or not len(x)
            or not np.issubdtype(x.dtype, np.integer) or not np.issubdtype(y.dtype, np.integer)
            or len(np.unique(x)) != len(x) or x.min() < 0 or x.max() >= STATES
            or y.min() < -1 or y.max() >= STATES):
        raise ValueError("invalid transition samples")
    slopes = np.repeat(np.arange(31), 61)
    offsets = np.tile(np.arange(-30, 31), 31)
    raw = x[:, None]*slopes + offsets
    trained = []
    for values in y.T:
        valid = values[values >= 0]
        if not len(valid):
            trained.append((0, -1, -1, 31))
            continue
        best = None
        for low in (-1, int(valid.min())):
            for high in (31, int(valid.max())):
                yhat = np.clip(raw, low, high)
                error = (np.where(yhat == 31, -1, yhat) != values[:, None]).sum(axis=0)
                j = error.argmin()
                rank = (error[j], slopes[j], abs(offsets[j]), int(low >= 0)+int(high < 31))
                if best is None or rank < best[0]:
                    best = rank, (slopes[j], offsets[j], low, high)
        trained.append(best[1])
    return np.array(trained, dtype=np.int64)


def train(data, out):
    out.mkdir(exist_ok=False)
    net = circuit(data)
    observed = transitions(net, ACTIONS)
    report = {}
    for split, x in (("even", np.arange(0, 31, 2)),
                     ("random", np.sort(np.random.default_rng(413).choice(31, 16, replace=False)))):
        hidden = np.setdiff1d(np.arange(31), x)
        weights = fit(x, observed[x])
        gold = observed[hidden]
        estimated = predict(weights)[hidden]
        correct = estimated == gold
        nearest = observed[x[abs(hidden[:, None]-x).argmin(axis=1)]]
        report[split] = dict(inputs=x.tolist(), held_out=int(gold.size),
                             exact=int(correct.sum()), nearest=int((nearest == gold).sum()),
                             valid=int((gold >= 0).sum()), valid_exact=int(correct[gold >= 0].sum()),
                             false_valid=int(((gold == -1) & (estimated >= 0)).sum()),
                             false_invalid=int(((gold >= 0) & (estimated == -1)).sum()))
        np.save(out / f"{split}.npy", weights)
    print(report)
    (out / "scores.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    train(**vars(p.parse_args()))
