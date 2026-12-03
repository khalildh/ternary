"""Integer CPU graph transitions: shared attention/FFN loops and trace targets.

All changes are experimental subclasses; the production trainer is untouched.
"""
from contextlib import contextmanager
import copy
import hashlib
import math

import numpy as np
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init


@contextmanager
def integer_matmuls():
    """Disable both reference BLAS shortcuts, restore them on exit."""
    old_h, old_r, old_np = H.mm, H.R._mm, np.matmul
    calls = {'matmuls': 0}
    def mm(a, b, *args, **kwargs):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':
            raise TypeError('floating-point matrix operand in integer experiment')
        calls['matmuls'] += 1
        return old_np(a.astype(np.int64, copy=False), b.astype(np.int64, copy=False), *args, **kwargs)
    H.mm = mm
    H.R._mm = lambda a, b, exact=False: mm(a, b)
    np.matmul = mm
    try:
        yield calls
    finally:
        H.mm, H.R._mm, np.matmul = old_h, old_r, old_np


def canonical(name):
    return '0.' + name.split('.', 1)[1] if name.split('.')[0].isdigit() else name


def add_grad(dst, src):
    for name, value in src.items():
        dst[name] = dst.get(name, 0) + value


class StepTrainer(H.Trainer):
    """One shared block, repeated attention or FFN only, optional trace losses.

    Virtual layer indices expose the existing full-block backward, but parameter
    reads alias layer zero. Gradients are summed into one optimizer state. FFN
    deltas use the previous experiment's Q16 1/sqrt(K) scaling in both variants.
    No teacher states are supplied inside the recurrent forward.
    """
    def __init__(self, cfg, par, *, iterations=4, attention=True, trace=True, **kw):
        if cfg.NL != 1 or cfg.NE or cfg.FK or cfg.DI or cfg.NG or cfg.GATE:
            raise ValueError('plain one-layer triadic reference required')
        if iterations not in (1, 2, 4, 8, 12):
            raise ValueError('unsupported loop count')
        self.iterations, self.repeat_attention, self.trace = iterations, attention, trace
        self.alpha = math.isqrt((1 << 32)//iterations)
        super().__init__(cfg, par, **kw)

    def W8(self, n): return super().W8(canonical(n))
    def e(self, n): return super().e(canonical(n))
    def g(self, n): return super().g(canonical(n))

    @contextmanager
    def unrolled(self):
        old = self.cfg
        self.cfg = copy.copy(old)
        self.cfg.NL = self.iterations if self.repeat_attention else 1
        try: yield
        finally: self.cfg = old

    def readout(self, x, target):
        q, a, _ = H.RT.inorm(x, self.g('gf'), self.cfg.D0)
        logits = H.lin(q, a, self.W8('E'), self.e('E'), 16, H.I32MAX)
        loss, dl = H.masked_loss(logits, target)
        if self.trace:
            dl = H.B.rdivs(dl, self.iterations)
        return dict(x=x, q=q, a=a, logits=logits, loss=loss, dl=dl)

    def _save_head(self, state, r):
        head = self.readout(state, self.targets[r])
        self.heads.append(head)

    def keep_memory(self, state, L):
        if hasattr(self, 'memory'):
            state = np.where(self.query_mask, state, self.memory)
            L['latent_mask'] = self.query_mask
        return state

    def _ffn_forward(self, L, l, xm):
        if self.repeat_attention:
            full = super()._ffn_forward(L, l, xm)
            state = H.clampc(xm + H.rshr((full-xm)*self.alpha, 16), H.I32MAX)
            state = self.keep_memory(state, L)
            self._save_head(state, l)
            return state
        state, tape = xm, []
        for r in range(self.iterations):
            local = {}
            full = super()._ffn_forward(local, 0, state)
            state = H.clampc(state + H.rshr((full-state)*self.alpha, 16), H.I32MAX)
            state = self.keep_memory(state, local)
            local['loop_output'] = state
            tape.append(local)
            self._save_head(state, r)
        L['loop_tape'] = tape
        return state

    def forward_trace(self, tok, targets, x_in=None):
        self.targets = np.asarray(targets, dtype=np.int64)
        if self.targets.shape != (self.iterations, self.cfg.N):
            raise ValueError('one target vector per iteration required')
        self.heads = []
        with self.unrolled():
            f = super().forward(tok, self.targets[-1], x_in=x_in)
        f['heads'] = self.heads
        if self.trace:
            f['dlogits'] = H.B.rdivs(f['dlogits'], self.iterations)
        return f

    def _auxiliary(self, r, se, t):
        head = self.backward_heads[r]
        # Distinct counter domain for auxiliary readouts, including layer-zero K=1 parity.
        ctr = (1 << 24) + 256*t + 2*r
        dh = H.lin_dx(head['dl'], self.e('E'), self.W8('E'), se, ctr)
        dw = H.lin_dw(head['dl'], head['a'], head['q'], 24, se, ctr+1)
        dx, dg = H.B.inorm_bwd(head['x'], self.g('gf'), dh, self.cfg.D0)
        add_grad(self.aux, {'E': dw, 'gf': H.satc(dg)})
        return dx

    def _one_backward(self, G, L, l, r, dx, se, ctr, tr, sl, t, S):
        if self.trace and r < self.iterations-1:
            dx = H.satc(dx + self._auxiliary(r, se, t))
        scaled = H.rshr(dx*self.alpha, 16)
        propagated = super()._ffn_backward(G, L, l, scaled, se, ctr, tr, sl, t, S)
        return H.satc(dx + propagated-scaled)

    def _ffn_backward(self, G, L, l, dx, se, ctr, tr, sl, t, S):
        if self.repeat_attention:
            return self._one_backward(G, L, l, l, dx, se, ctr, tr, sl, t, S)
        total = {}
        for r in reversed(range(self.iterations)):
            local = {}
            if hasattr(self, 'query_mask'): dx = dx * self.query_mask
            dx = self._one_backward(local, L['loop_tape'][r], 0, r, dx,
                                    se+(r << 40), ctr, tr, sl, t, S)
            add_grad(total, local)
        G.update({n:H.satc(g) for n,g in total.items()})
        return dx

    def backward(self, f, tok, t):
        self.aux = {}
        self.backward_heads = f['heads']
        with self.unrolled():
            grads = super().backward(f, tok, t)
        merged = {}
        for name, value in grads.items():
            key = canonical(name)
            merged[key] = merged.get(key, 0) + value
        add_grad(merged, self.aux)
        return {n:H.satc(g) for n,g in merged.items()}

    def train_trace(self, tok, targets, x_in=None):
        self.t += 1
        f = self.forward_trace(tok, targets, x_in)
        g = self.backward(f, tok, self.t)
        info = self.update(g, self.t)
        self.last = dict(f=f, G=g)
        selected = f['heads'] if self.trace else f['heads'][-1:]
        info['loss'] = sum(int(h['loss'].sum()) for h in selected)
        info['targets'] = sum(int((targets[r]>=0).sum()) for r in
                              (range(self.iterations) if self.trace else [self.iterations-1]))
        return info


def make_trainer(seed, *, iterations=4, attention=True, trace=True, steps=1500,
                 names=16, batch=8, dim=32, width=16, params=None):
    cfg = H.Cfg(names, dim, 1, 2, width, 4, batch, names+1, CQ=45)
    return StepTrainer(cfg, integer_init(cfg, seed) if params is None else params,
                       iterations=iterations, attention=attention, trace=trace,
                       seed=seed, steps=steps, warmup=min(20, steps//10))


def graph_batch(rng, *, names=16, batch=8, dim=32, iterations=4):
    """Fresh shuffled directed cycles, one memory cell per node, one query.

    The graph is supplied, not stored in parameters. Fixed source-ID coordinates
    expose a structured table (not a learned parser). Targets are never inputs.
    """
    tok = np.empty((batch, names+1), np.int64)
    targets = np.full((iterations, batch, names+1), -1, np.int64)
    anchor = np.zeros((batch, names+1, dim), np.int64)
    graphs, starts = [], []
    for b in range(batch):
        order = rng.permutation(names)
        graph = np.empty(names, np.int64)
        graph[order] = np.roll(order, -1)
        start = int(rng.integers(names))
        tok[b, :names], tok[b, names] = graph, start
        anchor[b, np.arange(names), np.arange(names)] = 4096
        state = start
        for r in range(iterations):
            state = int(graph[state])
            targets[r, b, names] = state
        graphs.append(graph); starts.append(start)
    return tok.ravel(), targets.reshape(iterations, -1), anchor.reshape(-1, dim), np.array(graphs), np.array(starts)


def state_hash(tr):
    h = hashlib.sha256()
    for name, value in sorted(tr.state().items()):
        h.update(name.encode()); h.update(np.asarray(value, dtype='<i8').tobytes())
    return h.hexdigest()


class GraphTrainer(StepTrainer):
    """Fixed table encoding/query/value routes; learn key matching and triadic FFN.

    This isolates reusable transition learning from parsing, as in looped-hops.
    The graph and current query are inputs, never target answers. Memory is fixed
    between passes. No positional rotation: source identity is supplied explicitly.
    """
    def __init__(self, seed, *, iterations=4, attention=True, trace=True, steps=1500,
                 names=16, batch=8, width=16, params=None):
        dim = 2*names
        cfg = H.Cfg(names, dim, 1, 2, width, 4, batch, names+1, CQ=45)
        par = integer_init(cfg, seed)
        par['E'][:] = 0
        par['E'][np.arange(names), names+np.arange(names)] = 16384
        par['E.e'][:] = 1 << 26
        mask = np.zeros_like(par['0.qkv'], dtype=bool)
        mask[dim:dim+names, :names] = True
        par['0.qkv'][~mask] = 0
        for i in range(names):
            par['0.qkv'][i, names+i] = 16384
            par['0.qkv'][2*dim+i, names+i] = 16384
        par['0.qkv.e'][:dim] = 1 << 26
        par['0.qkv.e'][2*dim:] = 1 << 26
        par['0.o'][:] = 0
        par['0.o'][names+np.arange(names), np.arange(names)] = 16384
        par['0.o.e'][:] = 1 << 26
        super().__init__(cfg, par if params is None else params, iterations=iterations,
                         attention=attention, trace=trace, seed=seed, steps=steps,
                         warmup=min(20, max(1, steps//10)))
        self.shared = {'E', 'gf', '0.ga', '0.o'}
        self.key_mask = mask
        self.table[:] = 0; self.table[..., 0] = 1 << 14
        self.query_mask = (np.arange(cfg.N) % cfg.T == names)[:, None]
        self.disable_later_attention = False

    def W8(self, n):
        w = super().W8(n)
        if getattr(self, 'disable_later_attention', False) and n.endswith('.o') and int(n.split('.')[0]) > 0:
            return np.zeros_like(w)
        return w

    def forward_trace(self, tok, targets, x_in=None):
        if x_in is None: raise ValueError('explicit source-ID table required')
        self.memory = H.embed(self.W8('E'), self.e('E'), tok) + x_in
        return super().forward_trace(tok, targets, x_in)

    def update(self, G, t, **kwargs):
        G = dict(G)
        G['0.qkv'] = np.where(self.key_mask, G['0.qkv'], 0)
        st = self.st['0.qkv']
        p, e = st.P.copy(), st.e.copy()
        result = super().update(G, t, **kwargs)
        st.P[~self.key_mask] = p[~self.key_mask]
        fixed_rows = ~self.key_mask.any(axis=1)
        st.e[fixed_rows] = e[fixed_rows]
        return result


def structured_batch(rng, **kwargs):
    x,y,z,g,s = graph_batch(rng, **kwargs)
    return x,y,z*16,g,s
