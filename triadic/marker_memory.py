"""Tiny learned integer triadic recurrence with a hidden colored-marker cue.

Nodes 0..5 form a corridor; node 5 branches to terminal 6 (red/default)
or 7 (blue). The cue is supplied only in the initial embedding. There is
one token and no attention/history access. Readouts predict (node, cue).
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.step_loops import StepTrainer, H, integer_matmuls, state_hash
from triadic.looped_ffn import integer_init


def trajectory(tokens, depth=8):
    node, cue = np.asarray(tokens)//3, np.asarray(tokens)%3
    targets = []
    for _ in range(depth):
        node = np.where(node < 5, node+1, np.where(node == 5, np.where(cue == 2, 7, 6), node))
        targets.append(node*3+cue)
    return np.stack(targets)


class MarkerTrainer(StepTrainer):
    reset_interval = 0
    richer_reset = False

    def __init__(self, seed, *, steps=2000, batch=24):
        cfg = H.Cfg(24, 16, 1, 2, 8, 4, batch, 1, CQ=45)
        par = integer_init(cfg, seed)
        par['E'][:] = 0
        for token in range(24):
            node, cue = divmod(token, 3)
            par['E'][token, node] = 16384
            if cue:
                par['E'][token, 7+cue] = 16384
        par['E.e'][:] = 1 << 26
        par['0.qkv'][:] = 0
        par['0.o'][:] = 0
        super().__init__(cfg, par, iterations=8, attention=True, trace=True,
                         seed=seed, steps=steps, warmup=20)
        self.alpha = 65536
        self.shared = {'E', 'gf', '0.ga', '0.qkv', '0.o'}

    def _ffn_forward(self, L, l, x):
        state = super()._ffn_forward(L, l, x)
        if self.reset_interval and (l+1) % self.reset_interval == 0 and l+1 < self.iterations:
            chosen = self.heads[-1]['logits'].argmax(-1)
            if not self.richer_reset:
                chosen = (chosen//3)*3
            state = H.embed(self.W8('E'), self.e('E'), chosen)
        return state

    def train_trace(self, *args, **kwargs):
        if self.reset_interval:
            raise ValueError('resets are inference-only')
        return super().train_trace(*args, **kwargs)


MODES = {'internal': (0, False), 'hybrid4': (4, False),
         'node_discrete': (1, False), 'rich_discrete': (1, True),
         'hybrid2': (2, False), 'rich_hybrid4': (4, True)}


def predict(tr, tokens, mode, targets=None):
    old_trace, old_interval, old_richer = tr.trace, tr.reset_interval, tr.richer_reset
    try:
        tr.trace = False
        tr.reset_interval, tr.richer_reset = MODES[mode]
        # Labels are diagnostics only. A caller can replace every one of them.
        if targets is None:
            targets = np.zeros((8, len(tokens)), np.int64)
        f = tr.forward_trace(tokens, targets)
        logits = np.stack([h['logits'] for h in f['heads']])
        return logits.argmax(-1), logits
    finally:
        tr.trace, tr.reset_interval, tr.richer_reset = old_trace, old_interval, old_richer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    tr = MarkerTrainer(a.seed, steps=a.steps)
    rng = np.random.default_rng(12300+a.seed)
    history = []
    started = time.perf_counter()
    with integer_matmuls():
        for step in range(a.steps):
            tokens = rng.permutation(24)
            targets = trajectory(tokens)
            info = tr.train_trace(tokens, targets)
            if step == 0 or (step+1) % 100 == 0:
                row = dict(step=step+1, loss_nats=info['loss']/info['targets']/65536,
                           seconds=time.perf_counter()-started)
                history.append(row)
                print(json.dumps(row), flush=True)
        before = state_hash(tr)
        tokens = np.arange(24)
        expected = trajectory(tokens)//3
        results = {}
        for mode in MODES:
            predicted, logits = predict(tr, tokens, mode)
            nodes = predicted//3
            groups = {}
            for label, start in [('late_reset', 3), ('early_reset', 0)]:
                ids = [start*3+1, start*3+2]
                groups[label] = dict(start_node=start, cue_tokens=ids,
                                     expected_nodes=expected[:, ids].T.tolist(),
                                     predicted_nodes=nodes[:, ids].T.tolist(),
                                     predicted_cues=(predicted[:, ids]%3).T.tolist(),
                                     final_correct=int((nodes[-1, ids] == expected[-1, ids]).sum()),
                                     trajectory_correct=int((nodes[:, ids] == expected[:, ids]).all(axis=0).sum()))
            ids = np.array([n*3+c for n in range(6) for c in (1, 2)])
            results[mode] = dict(groups=groups, all_starts_examples=len(ids),
                                 all_starts_final_correct=int((nodes[-1, ids] == expected[-1, ids]).sum()),
                                 all_starts_trajectory_correct=int((nodes[:, ids] == expected[:, ids]).all(axis=0).sum()),
                                 predicted_tokens=predicted.T.tolist())
            _, changed = predict(tr, tokens, mode, np.full((8, 24), 17, np.int64))
            np.testing.assert_array_equal(logits, changed)
        assert state_hash(tr) == before
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out.with_suffix('.npz'), **tr.params())
    result = dict(seed=a.seed, steps=a.steps, arithmetic='integer CPU', history=history,
                  training='all 24 possible node/cue states; eight-step joint node/cue supervision',
                  evaluation='exhaustive finite task, not held-out generalization',
                  cue_access='initial embedding only; T=1; zero frozen attention; no history cache',
                  resets='own predicted node or own predicted node/cue; no target feedback',
                  parameters=sum(v.P.size for v in tr.st.values()),
                  state_sha256=before, results=results,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({m: {g: q['final_correct'] for g, q in r['groups'].items()}
                      for m, r in results.items()}), flush=True)


if __name__ == '__main__':
    main()
