"""Check norm-only feedback on larger graphs and memory that changes during a walk."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from triadic.fern_probe import normalized
from triadic.query_loop import query_steps
from triadic.step_loops import GraphTrainer, integer_matmuls, structured_batch, state_hash
from triadic.step_loops_run import signature

NODES = 32
STEPS = 800
BATCH = 8


def train(seed, path):
    model = GraphTrainer(seed, names=NODES, batch=BATCH, steps=STEPS)
    rng = np.random.default_rng(10000 + seed)
    history = []
    with integer_matmuls():
        for step in range(1, STEPS+1):
            tok, targets, features, _, _ = structured_batch(rng, names=NODES, dim=2*NODES)
            info = model.train_trace(tok, targets, features)
            if step == 1 or step % 100 == 0:
                history.append([step, info["loss"]/info["targets"]/65536])
                print(seed, history[-1], flush=True)
    np.savez(path / f"model{seed}.npz", **model.params())
    (path / f"train{seed}.json").write_text(json.dumps(dict(
        seed=seed, history=history, state_sha256=state_hash(model)))+"\n")


def walks(nodes, count, depth, period, seed=417092):
    """Replacement tables are sampled independently of predictions and target nodes."""
    rng = np.random.default_rng(seed)
    tables = {}
    state = None
    expected = []
    identities = set()
    for i in range(depth):
        if i == 0 or (period and i % period == 0):
            x, _, z, graph, start = structured_batch(
                rng, names=nodes, dim=2*nodes, batch=count, iterations=1)
            if state is None:
                state = start
                features = z
            # The replacement's query slot is ignored by query_steps.
            tables[i] = x
            identities.update(signature(g, s) for g, s in zip(graph, state))
        state = graph[np.arange(count), state]
        expected.append(state)
    return tables.pop(0), features, tables, np.stack(expected), identities


def evaluate(seed, path, nodes=NODES, count=128, depth=256):
    file = path / f"model{seed}.npz"
    with np.load(file) as data:
        model = GraphTrainer(seed, names=nodes, batch=count, trace=False, params=dict(data))
    train_keys = set()
    rng = np.random.default_rng(10000 + seed)
    for _ in range(STEPS):
        _, _, _, graph, start = structured_batch(rng, names=nodes, dim=2*nodes, batch=BATCH)
        train_keys.update(signature(g, s) for g, s in zip(graph, start))
    result = dict(seed=seed, nodes=nodes, count=count, depth=depth, training_steps=STEPS,
                  evaluation_seed=417092, checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  training=json.loads((path / f"train{seed}.json").read_text()), tasks={})
    for period in [0, 13]:
        tok, z, updates, expected, identities = walks(nodes, count, depth, period)
        assert not (train_keys & identities)
        task = result["tasks"]["changing" if period else "static"] = {}
        for mode, interval in [("plain", 0), ("norm", 0), ("reset8", 8), ("reset2", 2), ("reset1", 1)]:
            transition = None
            if mode == "norm":
                transition = lambda h, x0: normalized(h)[0]
            stream = query_steps(model, tok, z, depth=depth, transition=transition,
                                 interval=interval, memory_updates=updates)
            with integer_matmuls():
                pred = np.stack([lg.argmax(-1) for lg, _ in stream])
            correct = pred == expected
            complete = np.logical_and.accumulate(correct, axis=0)
            task[mode] = dict(total_correct=int(correct.sum()), complete={
                str(d): int(complete[d-1].sum()) for d in [1, 4, 12, 14, 32, 64, 128, depth] if d <= depth})
            print(seed, period, mode, task[mode], flush=True)
    (path / f"result{seed}.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "evaluate"])
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    args.path.mkdir(parents=True, exist_ok=True)
    (train if args.action == "train" else evaluate)(args.seed, args.path)
