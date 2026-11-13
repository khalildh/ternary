"""A whole training step of a tiny integer transformer block as one recurrent ReGLU program (docs/reglu_learn.md,
"A whole training step"): the parts of tfs/reglu_block_parts.py composed as tern/intref_trainstep.py's Trainer.step
does, with every parameter and all optimizer state held as circuit state.

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py) and run by its C evaluator, and
the reference is the Python spec (tern/intref_trainstep.py); tern can load neither.
"""
import numpy as np

from .flat_reglu import Network
from .reglu_block_ops import Lo, IV


class Circuit:
    """A ReGLU program from a function of named, bounded inputs. ports: [(name, shape, lo, hi)]; fn(L, ins) returns
    a dict of output IVs. The domain counter (violated assumptions) is the output 'dom'."""

    def __init__(self, ports, fn):
        L = Lo()
        total = sum(int(np.prod(s)) for _, s, _, _ in ports)
        inp = L.inputs(total)
        ins, at = {}, 0
        self.in_layout = {}
        for name, shape, lo, hi in ports:
            k = int(np.prod(shape))
            ins[name] = IV(inp[at:at + k].reshape(shape), lo, hi)
            self.in_layout[name] = (at, at + k, tuple(shape), lo, hi)
            at += k
        outs = fn(L, ins)
        outs['dom'] = L.domain()
        self.out_layout, ws, at = {}, [], 0
        for name, v in outs.items():
            w = np.asarray(v.w, np.int64).reshape(-1)
            self.out_layout[name] = (at, at + len(w), tuple(np.shape(v.w)))
            ws.append(w)
            at += len(w)
        self.spans = L.spans
        prog = L.b.finish(inp, np.concatenate(ws))
        self.net = Network(prog, {'x': np.zeros(total, np.int64)}, {}, {}, dict(format='reglu-block-v1'))
        self.gates = len(prog['ow'])
        self.retained = L.b.retained
        self.size = L.b.size

    def flat(self, vals):
        x = np.zeros(len(self.net.program['fw']), np.int64)
        for name, (a, b, shape, lo, hi) in self.in_layout.items():
            v = np.asarray(vals[name], np.int64).reshape(-1)
            if v.size != b - a:
                raise ValueError(f'{name}: size {v.size}, port {b - a}')
            if v.size and (v.min() < lo or v.max() > hi):
                raise ValueError(f'{name} outside its port domain [{lo}, {hi}]')
            x[a:b] = v
        return x

    def run(self, vals):
        y = self.net.step(self.flat(vals))
        return {name: y[a:b].reshape(shape) for name, (a, b, shape) in self.out_layout.items()}

    def stage_counts(self):
        remap = np.full(self.size, -1, np.int64)
        remap[self.retained] = np.arange(len(self.retained))
        ow = self.net.program['ow']
        out = {}
        spans = self.spans + [('end', self.size)]
        for (name, lo), (_, hi) in zip(spans, spans[1:]):
            if name == 'end':
                continue
            w = remap[lo:hi]
            w = w[w >= 0]
            out[name] = out.get(name, 0) + int(np.isin(w, ow).sum())
        return out
