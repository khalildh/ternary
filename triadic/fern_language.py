"""Isolated Q16 feedback experiment on Tern's tied integer byte LM."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from triadic.fern_probe import UNIT, normalized
from triadic.looped_ffn import integer_init
from triadic.step_loops import H, StepTrainer, integer_matmuls

MODES = ("plain", "norm", "project", "anchor")
DEPTHS = (1, 4, 16, 32, 64, 128)


class ByteLoop(StepTrainer):
    """Train one shared block with feedback applied after each nonfinal readout."""

    def __init__(self, mode, seed, steps):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        cfg = H.Cfg(256, 32, 1, 2, 16, 4, 2, 24, CQ=45)
        super().__init__(cfg, integer_init(cfg, seed), seed=seed, steps=steps,
                         warmup=min(20, steps//10), iterations=4, trace=True)
        self.w = np.eye(cfg.D, dtype=np.int64)*22938
        self.momentum = np.zeros_like(self.w)

    def _ffn_forward(self, L, l, xm):
        state = super()._ffn_forward(L, l, xm)
        if l == 0:
            self.start = L["x"]
            _, self.scale = normalized(self.start)
        if l+1 == self.iterations or self.mode == "plain":
            return state
        u, radius = normalized(state)
        v = H.rshr(u*self.scale, 16)
        L.update(direction=u, radius=radius, scaled=v, initial_radius=self.scale)
        if self.mode == "norm":
            return v
        projected = H.rshr(v @ self.w.T, 16)
        return H.satc(projected + self.start if self.mode == "anchor" else projected)

    def _ffn_backward(self, G, L, l, dx, *args):
        # Differentiate only the feedback path before adding the local loss.
        if "direction" in L:
            u = L["direction"]
            if self.mode == "anchor":
                self.skip += dx
            if self.mode != "norm":
                self.dw += H.rshr(dx.T @ L["scaled"], 16)
                dx = H.rshr(dx @ self.w, 16)
            radial = H.rshr((dx*u).sum(-1, keepdims=True), 16)
            # Detach the initial radius, retaining the direct embedding path.
            dx = H.satc(H.B.rdivs((dx-H.rshr(radial*u, 16))*L["initial_radius"], L["radius"]))
        return super()._ffn_backward(G, L, l, dx, *args)

    def backward(self, f, tok, t):
        self.dw = np.zeros_like(self.w)
        self.skip = np.zeros_like(f["layers"][0]["x"])
        grads = super().backward(f, tok, t)
        if self.mode == "anchor":
            f["dx0"] = H.satc(f["dx0"] + self.skip)
            de = np.zeros_like(grads["E"])
            np.add.at(de, tok, self.skip)
            grads["E"] = H.satc(grads["E"] + H.rshr(de, 4))
        return grads

    def update(self, G, t, **kw):
        info = super().update(G, t, **kw)
        if self.mode in ("project", "anchor"):
            # Shared Q16 matrix, signed momentum step of 1/1024.
            mean = H.B.rdivs(self.dw, self.cfg.N)
            self.momentum = H.B.rdivs(7*self.momentum + mean, 8)
            self.w = np.clip(self.w - 64*np.sign(self.momentum), -2*UNIT, 2*UNIT)
        return info


def windows(data, count, seed):
    rng = np.random.default_rng(seed)
    buf = np.frombuffer(data, np.uint8)
    for offset in rng.integers(len(buf)-48, size=count):
        chunk = buf[offset:offset+49].astype(np.int64)
        yield chunk[:-1], chunk[1:]


def corpora():
    train = Path("docs/integer_hybrid.md").read_bytes()
    test = [Path("docs", name+".md").read_bytes()[8192:] for name in ("chat", "long_context")]
    hashes = [hashlib.sha256(b).hexdigest() for b in (train, *test)]
    return train, test, hashes


def run(mode, seed, steps):
    model = ByteLoop(mode, seed, steps)
    w0 = model.w.copy()
    train, test, hashes = corpora()
    totals = {d: np.zeros(3, np.int64) for d in DEPTHS}
    with integer_matmuls():
        for x, y in windows(train, steps, 4000+seed):
            model.train_trace(x, np.tile(y, (4, 1)))
        model.iterations = max(DEPTHS)
        model.trace = False
        for i, data in enumerate(test):
            for x, y in windows(data, 8, 9000+i):
                heads = model.forward_trace(x, np.tile(y, (model.iterations, 1)))["heads"]
                for d in DEPTHS:
                    h = heads[d-1]
                    totals[d] += [h["loss"].sum(), (h["logits"].argmax(-1)==y).sum(), len(y)]
    return dict(mode=mode, seed=seed, steps=steps,
                hashes=hashes,
                changed=int((model.w != w0).sum()),
                metrics={d: dict(nats=float(loss)/(UNIT*n), correct=int(ok), count=int(n))
                         for d, (loss, ok, n) in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    for mode in MODES:
        print(json.dumps(run(mode, args.seed, args.steps)), flush=True)
