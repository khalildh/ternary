"""Node-supervised integer recurrence with one learned reset bit.

The initial observation has relevant color and irrelevant shape. Neither has a
supervised readout. A reset retains the predicted node plus one learned bit.
Hard sign uses an identity straight-through gradient; node argmax stops gradient.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.step_loops import StepTrainer, H, integer_matmuls, state_hash
from triadic.looped_ffn import integer_init


def dataset(seed):
    node = np.repeat(np.arange(8), 4)
    color = np.tile(np.repeat([-1, 1], 2), 8)
    shape = np.tile([-1, 1], 16)
    rng = np.random.default_rng(7000+seed)
    a = rng.choice(np.array([-1, 1], np.int64), 8)
    b = a*rng.permutation(np.array([-1]*4+[1]*4, np.int64))
    observation = np.zeros((32, 16), np.int64)
    observation[:, 8:] = (color[:, None]*a + shape[:, None]*b)*8192
    targets = []
    n = node.copy()
    for _ in range(8):
        n = np.where(n < 5, n+1, np.where(n == 5, np.where(color > 0, 7, 6), n))
        targets.append(n.copy())
    return node, observation, np.stack(targets), color, shape


class LearnedResetTrainer(StepTrainer):
    def __init__(self, seed, *, steps=2000, mode='learned'):
        cfg = H.Cfg(8, 16, 1, 2, 8, 4, 32, 1, CQ=45)
        par = integer_init(cfg, seed)
        par['E'][:] = 0
        par['E'][np.arange(8), np.arange(8)] = 16384
        par['E.e'][:] = 1 << 26
        # Reuse dormant attention parameter storage for reset encoder/decoder.
        # W8 below returns zeros to the attention path, so it cannot bypass resets.
        rng = np.random.default_rng(8000+seed)
        par['0.qkv'][:] = 0
        par['0.qkv'][0] = rng.choice(np.array([-8192, 8192], np.int64), 16)
        par['0.qkv.e'][:] = 1 << 24
        par['0.o'][:] = 0
        par['0.o'][:, 0] = rng.choice(np.array([-8192, 8192], np.int64), 16)
        par['0.o.e'][:] = 1 << 24
        super().__init__(cfg, par, iterations=8, attention=True, trace=True,
                         seed=seed, steps=steps, warmup=20)
        self.alpha = 65536
        self.shared = {'E', 'gf', '0.ga'}
        self.mode, self.interval, self.intervention = mode, 2, None
        self.codes = []

    def W8(self, name):
        w = super().W8(name)
        if name.endswith('.qkv') or name.endswith('.o'):
            return np.zeros_like(w)
        return w

    def encoder(self):
        return H.Trainer.W8(self, '0.qkv')[:1], self.e('0.qkv')[:1]

    def decoder(self):
        return H.Trainer.W8(self, '0.o')[:, :1], self.e('0.o')

    def forward_trace(self, *args, **kwargs):
        self.codes = []
        return super().forward_trace(*args, **kwargs)

    def _ffn_forward(self, L, l, x):
        state = super()._ffn_forward(L, l, x)
        if self.mode == 'internal' or (l+1) % self.interval or l+1 == self.iterations:
            return state
        chosen = self.heads[-1]['logits'].argmax(-1)
        base = H.embed(self.W8('E'), self.e('E'), chosen)
        L['reset'] = dict(kind=self.mode)
        if self.mode == 'node':
            return base
        eq, ea, _ = H.RT.inorm(state, self.g('gf'), self.cfg.D0)
        ew, ee = self.encoder()
        z = H.lin(eq, ea, ew, ee, 16, H.I32MAX)
        bit = np.where(z >= 0, 1, -1).astype(np.int64)
        if self.intervention == 'zero':
            bit[:] = 0
        if self.intervention == 'swap_first' and l+1 == self.interval:
            # Evaluation is ordered node/color/shape; exchange colors at fixed shape.
            bit = bit[np.arange(32) ^ 2]
        self.codes.append(dict(step=l+1, values=bit[:, 0].copy()))
        bq, ba = H.quant(bit << 16)
        dw, de = self.decoder()
        delta = H.lin(bq, ba, dw, de, 16, H.I32MAX)
        L['reset'].update(state=state, eq=eq, ea=ea, bq=bq, ba=ba)
        return H.satc(base+delta)

    def _ffn_backward(self, G, L, l, dx, se, ctr, tr, sl, t, S):
        if 'reset' in L:
            r = L['reset']
            if r['kind'] == 'node':
                dx = np.zeros_like(dx)
            else:
                c = (1 << 28)+256*t+8*l
                dw, de = self.decoder()
                ew, ee = self.encoder()
                gd = H.lin_dw(dx, r['ba'], r['bq'], 24, se, c)
                dz = H.lin_dx(dx, de, dw, se, c+1)
                # Identity STE through sign(Q16): an explicit surrogate, not its derivative.
                ge = H.lin_dw(dz, r['ea'], r['eq'], 24, se, c+2)
                dh = H.lin_dx(dz, ee, ew, se, c+3)
                dx, _ = H.B.inorm_bwd(r['state'], self.g('gf'), dh, self.cfg.D0)
                self.reset_ge += ge
                self.reset_gd += gd
        return super()._ffn_backward(G, L, l, dx, se, ctr, tr, sl, t, S)

    def backward(self, f, tok, t):
        self.reset_ge = np.zeros((1, 16), np.int64)
        self.reset_gd = np.zeros((16, 1), np.int64)
        g = super().backward(f, tok, t)
        assert not g['0.qkv'].any() and not g['0.o'].any(), 'attention bypass gradient'
        g['0.qkv'][0] = H.satc(self.reset_ge)[0]
        g['0.o'][:, 0] = H.satc(self.reset_gd)[:, 0]
        return g

    def train_trace(self, *args, **kwargs):
        if self.intervention:
            raise ValueError('interventions are evaluation-only')
        return super().train_trace(*args, **kwargs)


def evaluate(tr, node, observation, targets):
    old = tr.mode, tr.intervention, tr.trace
    results = {}
    for label, mode, intervention in [('learned', 'learned', None), ('node_only', 'node', None),
                                      ('internal', 'internal', None), ('zero_bit', 'learned', 'zero'),
                                      ('swap_first', 'learned', 'swap_first')]:
        tr.mode, tr.intervention, tr.trace = mode, intervention, False
        f = tr.forward_trace(node, targets, observation)
        logits = np.stack([h['logits'] for h in f['heads']])
        pred = logits.argmax(-1)
        codes = [dict(step=c['step'], values=c['values'].tolist()) for c in tr.codes]
        active = node < 6
        delayed = node < 3
        results[label] = dict(predictions=pred.T.tolist(), codes=codes,
                             correct=int((pred[:, active] == targets[:, active]).all(axis=0).sum()),
                             examples=int(active.sum()),
                             delayed_correct=int((pred[:, delayed] == targets[:, delayed]).all(axis=0).sum()),
                             delayed_examples=int(delayed.sum()),
                             swapped_target_correct=int((pred[:, delayed] == targets[:, np.arange(32)^2][:, delayed]).all(axis=0).sum()))
        f2 = tr.forward_trace(node, np.zeros_like(targets), observation)
        np.testing.assert_array_equal(logits, np.stack([h['logits'] for h in f2['heads']]))
    tr.mode, tr.intervention, tr.trace = old
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--mode', choices=['learned', 'internal', 'node'], default='learned')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    tr = LearnedResetTrainer(a.seed, steps=a.steps, mode=a.mode)
    node, obs, targets, color, shape = dataset(a.seed)
    rng = np.random.default_rng(9000+a.seed)
    start = time.perf_counter()
    history = []
    with integer_matmuls():
        for step in range(a.steps):
            ix = rng.permutation(32)
            info = tr.train_trace(node[ix], targets[:, ix], obs[ix])
            if step == 0 or (step+1) % 100 == 0:
                row = dict(step=step+1, loss=info['loss']/info['targets']/65536,
                           seconds=time.perf_counter()-start)
                history.append(row)
                print(json.dumps(row), flush=True)
        before = state_hash(tr)
        results = evaluate(tr, node, obs, targets)
        assert state_hash(tr) == before
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out.with_suffix('.npz'), **tr.params())
    record = dict(seed=a.seed, training_mode=a.mode, steps=a.steps, history=history,
                  supervision='node decisions only; no cue/code/reconstruction labels',
                  reset='own predicted node plus one learned sign bit; identity STE; no gradient through node argmax',
                  arithmetic='integer CPU', node=node.tolist(), color=color.tolist(), shape=shape.tolist(),
                  targets=targets.T.tolist(), results=results, state_sha256=before,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({m: (r['correct'], r['delayed_correct'], r['swapped_target_correct'])
                      for m, r in results.items()}), flush=True)


if __name__ == '__main__':
    main()
