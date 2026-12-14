"""FERN query anchoring on the integer transition toy. See docs/fern_probe.md."""
import argparse
import math
import json
from pathlib import Path

import numpy as np

from triadic.step_loops import GraphTrainer, H, integer_matmuls, structured_batch
from triadic.step_loops_run import signature

UNIT = 65536
DEPTHS = (1, 2, 4, 8, 12, 16, 32, 50, 64, 128)


def normalized(h):
    """Q16 unit L2 direction. The fixed starting node has L2 norm one."""
    if np.max(np.abs(h)) > min(1 << 28, math.isqrt(((1 << 62) - 1) // h.shape[-1])):
        raise OverflowError("query outside integer norm bounds")
    norm = H.R.isqrt((h*h).sum(-1, keepdims=True))
    return H.B.rdivs(h*UNIT, np.maximum(norm, 1)), np.maximum(norm, 1)


def anchor(h, start, w):
    # rms(start) / rms(h) = 1 / ||h|| for the one-hot starting query.
    u, _ = normalized(h)
    return H.satc(start + H.rshr(u @ w.T, 16))


class Anchored(GraphTrainer):
    """The shared matrix is trained jointly; source and query embeddings are fixed."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.w = np.eye(self.cfg.D, dtype=np.int64) * 22938  # 0.35 I
        self.momentum = np.zeros_like(self.w)

    def _ffn_forward(self, L, l, xm):
        state = super()._ffn_forward(L, l, xm)
        # Score the unmodified output. Only the next iteration sees the anchor.
        if l + 1 < self.iterations:
            q = self.query_mask[:, 0]
            L["direction"], L["radius"] = normalized(state[q])
            state = state.copy()
            state[q] = anchor(state[q], self.memory[q], self.w)
        return state

    def _ffn_backward(self, G, L, l, dx, *args):
        # Differentiate the transition before StepTrainer adds this step's
        # own trace loss. Straight-through for integer rounding.
        if "direction" in L:
            q = self.query_mask[:, 0]
            u, norm = L["direction"], L["radius"]
            self.dw += H.rshr(dx[q].T @ u, 16)
            du = H.rshr(dx[q] @ self.w, 16)
            radial = H.rshr((du*u).sum(-1, keepdims=True), 16)
            dx = dx.copy()
            dx[q] = H.satc(H.B.rdivs((du - H.rshr(radial*u, 16))*UNIT, norm))
        return super()._ffn_backward(G, L, l, dx, *args)

    def backward(self, f, tok, t):
        self.dw = np.zeros_like(self.w)
        return super().backward(f, tok, t)

    def update(self, G, t, **kw):
        result = super().update(G, t, **kw)
        # Q24 mean gradient, 7/8 momentum, 1/32 learning rate, Q16 weights.
        self.momentum = H.B.rdivs(7*self.momentum + H.B.rdivs(self.dw, self.cfg.B), 8)
        self.w = np.clip(self.w - H.B.rdivs(self.momentum, 8192), -2*UNIT, 2*UNIT)
        return result


def train(seed, steps, path):
    rng = np.random.default_rng(10000 + seed)
    model = Anchored(seed, steps=steps)
    history = []
    with integer_matmuls():
        for step in range(1, steps+1):
            x, y, z, _, _ = structured_batch(rng, iterations=4)
            info = model.train_trace(x, y, z)
            if step == 1 or step % 100 == 0 or step == steps:
                history.append([step, info["loss"]/info["targets"]/UNIT])
                print(seed, history[-1], flush=True)
    np.savez(path / f"anchor{seed}.npz", w=model.w, **model.params())
    (path / f"anchor{seed}.json").write_text(json.dumps(history))


def evaluate(seed, path, count=512, steps=2000):
    from triadic.query_loop import query_steps

    x, y, z, graphs, starts = structured_batch(np.random.default_rng(913572),
                                               batch=count, iterations=max(DEPTHS))
    test_keys = {signature(g, s) for g, s in zip(graphs, starts)}
    assert len(test_keys) == count
    rng = np.random.default_rng(10000 + seed)
    for _ in range(steps):
        _, _, _, gs, ss = structured_batch(rng, iterations=4)
        assert all(signature(g, s) not in test_keys for g, s in zip(gs, ss))
    expected = y.reshape(len(y), count, 17)[:, :, -1]
    rows = {}
    identity = np.eye(32, dtype=np.int64) * 22938
    for key in ("base", "anchor"):
        with np.load(path / f"{key}{seed}.npz") as data:
            params = {n: data[n] for n in data.files}
        w = params.pop("w", identity)
        tr = GraphTrainer(seed, params=params, batch=count, trace=False)
        modes = ("plain", "reset8", "fixed", "norm_only") if key == "base" else ("learned", "removed")
        for mode in modes:
            transition = None
            if mode in ("learned", "fixed"):
                transition = lambda h, x0: anchor(h, x0, w)
            elif mode == "norm_only":
                transition = lambda h, x0: normalized(h)[0]
            all_right = np.ones(count, dtype=bool)
            metrics = {}
            with integer_matmuls():
                stream = query_steps(tr, x, z, depth=len(y), interval=8 if mode == "reset8" else 0,
                                     transition=transition)
                for i, (logits, state) in enumerate(stream):
                    right = logits.argmax(-1) == expected[i]
                    all_right &= right
                    if i+1 in DEPTHS:
                        loss = H.masked_loss(logits, expected[i])[0]
                        metrics[str(i+1)] = dict(correct=int(right.sum()), complete=int(all_right.sum()),
                                                 nats=float(loss.mean()/UNIT),
                                                 rms=float(np.sqrt(np.mean((state/UNIT)**2))))
            rows[mode] = metrics
            print(seed, mode, [r["complete"] for r in metrics.values()], flush=True)
    (path / f"score{seed}.json").write_text(json.dumps(
        dict(seed=seed, graphs=count, updates=steps, evaluation_seed=913572, results=rows), indent=2)+"\n")



def stress(path, count=128, depth=1000):
    """Follow-up on fresh cycles after screening normalization at 128 hops."""
    from triadic.query_loop import query_steps

    x, y, z, graphs, starts = structured_batch(np.random.default_rng(913573),
                                               batch=count, iterations=depth)
    keys = {signature(g, s) for g, s in zip(graphs, starts)}
    assert len(keys) == count
    expected = y.reshape(depth, count, 17)[:, :, -1]
    rows = []
    for seed in range(3):
        rng = np.random.default_rng(10000 + seed)
        for _ in range(2000):
            _, _, _, gs, ss = structured_batch(rng, iterations=4)
            assert all(signature(g, s) not in keys for g, s in zip(gs, ss))
        with np.load(path / f"base{seed}.npz") as data:
            tr = GraphTrainer(seed, batch=count, params=dict(data), trace=False)
        for mode in ("plain", "norm_only", "reset8"):
            transition = None
            if mode == "norm_only":
                transition = lambda h, x0: normalized(h)[0]
            all_right = np.ones(count, dtype=bool)
            with integer_matmuls():
                stream = query_steps(tr, x, z, depth=depth, transition=transition,
                                     interval=8 if mode == "reset8" else 0)
                for i, (lg, _) in enumerate(stream):
                    all_right &= lg.argmax(-1) == expected[i]
                    if not all_right.any():
                        break  # no complete trajectory is possible after an error
            rows.append(dict(seed=seed, mode=mode, complete=int(all_right.sum()), steps_run=i+1))
            print(rows[-1], flush=True)
    (path / "stress.json").write_text(json.dumps(dict(depth=depth, graphs=count,
        evaluation_seed=913573, results=rows), indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "evaluate", "stress"])
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    args = p.parse_args()
    args.path.mkdir(exist_ok=True, parents=True)
    if args.action == "stress":
        stress(args.path)
    elif args.action == "train":
        train(args.seed, args.steps, args.path)
    else:
        evaluate(args.seed, args.path, steps=args.steps)
