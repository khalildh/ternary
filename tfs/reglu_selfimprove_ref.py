"""The reference trainer of the out-of-range repair (docs/reglu_selfimprove.md): tern/intref_hybrid.py's Trainer
loaded from a native checkpoint of examples/hybrid_int_train.tern with its whole optimizer state (int16 masters, row
scales, momenta, the rule's normalizers and step counters), and one step of it as the native driver
examples/reglu_selfimprove_train.tern takes it: the skill shifts injected after block 2 (the latent hook), IGNORE
targets, an explicit learning rate (the driver's fresh cosine), the step counter continuing the checkpoint's.

Python, not tern: it is the spec the native trainer and the circuit are checked against.
"""
from pathlib import Path

import numpy as np

from tern import intref_hybrid as H
from tern import intref_params as PR

I64 = np.int64
CFG = (85, 128, 4, 4, 8, 4, 16, 40)     # the agent: V, D, NL, H, F, KVQ, B, T
LATENT_LAYER = 1                        # set_latent(X, 1, ...): after block 2 (index 1)


def load_trainer(step, seed=0, cfg=None):
    """the Trainer at checkpoint `step` (a save_state directory), every rule state loaded."""
    step = Path(step)
    cfg = cfg or H.Cfg(*CFG)
    par = {}
    for n, _, _ in H.mat_names(cfg):
        par[n] = np.load(step / f'{n}.npy').astype(I64)
        par[n + '.e'] = np.load(step / f'{n}.e.npy').astype(I64)
    for n in H.gain_names(cfg):
        par[n] = np.load(step / f'{n}.npy').astype(I64).reshape(-1)
    tr = H.Trainer(cfg, par, seed=seed)
    for n, st in tr.st.items():
        st.m = np.load(step / f'{n}.m.npy').astype(np.int16).reshape(st.P.shape)
        hi = np.load(step / f'{n}.r2hi.npy').astype(object).reshape(-1)
        lo = np.load(step / f'{n}.r2lo.npy').astype(object).reshape(-1)
        st.norm.r2 = [(int(h) << 62) + int(l) for h, l in zip(hi, lo)]
        c, t = (int(v) for v in np.load(step / f'{n}.ct.npy').reshape(-1))
        st.norm.c, st.t = c, t
    ts = {st.t for st in tr.st.values()}
    assert len(ts) == 1, ts
    tr.t = ts.pop()
    return tr


def lr_at(step, steps, lr):
    """the driver's rate: floor(lr sched(step, steps, max(1, steps // 10)) / 2^16)."""
    return (lr * H.sched(step, steps, max(1, steps // 10))) >> 16


def step(tr, tok, tgt, shifts, lr):
    """one Trainer step at the explicit rate lr (Q32) with the latent shifts (N, D) after block 2; mutates tr."""
    tr.t += 1
    t = tr.t
    f = tr.forward(np.asarray(tok, I64), np.asarray(tgt, I64), latent={LATENT_LAYER: np.asarray(shifts, I64)})
    G = tr.backward(f, np.asarray(tok, I64), t)
    saved = tr.lr, tr.steps, tr.warmup
    # Trainer.update's lr is (self.lr sched(t - 1, steps, warmup)) >> 16: steps = warmup = t puts t - 1 at the end
    # of the warmup ramp, sched = t 2^16 / t = 2^16, so the rate is self.lr exactly
    tr.lr, tr.steps, tr.warmup = lr, t, t
    try:
        assert H.sched(t - 1, t, t) == 1 << 16
        info = tr.update(G, t)
    finally:
        tr.lr, tr.steps, tr.warmup = saved
    info.update(loss=int(f['loss'].sum()), n=int((np.asarray(tgt) >= 0).sum()))
    return info


def state(tr):
    """the trainer's state as the native checkpoint's files name it: {file stem: int64 array}."""
    out = {}
    for n, st in tr.st.items():
        out[n] = st.P.reshape(-1).astype(I64)
        if st.kind == 'embed':
            out[n + '.e'] = st.e.astype(I64)
        out[n + '.m'] = st.m.reshape(-1).astype(I64)
        out[n + '.r2hi'] = np.array([r >> 62 for r in st.norm.r2], I64)
        out[n + '.r2lo'] = np.array([r - ((r >> 62) << 62) for r in st.norm.r2], I64)
        out[n + '.ct'] = np.array([st.norm.c, st.t], I64)
    return out


def checkpoint_state(step, cfg=None):
    """a native checkpoint's files in state()'s form."""
    step = Path(step)
    cfg = cfg or H.Cfg(*CFG)
    names = [n for n, _, _ in H.mat_names(cfg)] + list(H.gain_names(cfg))
    out = {}
    for n in names:
        for suf in ('', '.e', '.m', '.r2hi', '.r2lo', '.ct'):
            f = step / f'{n}{suf}.npy'
            if f.exists():
                out[n + suf] = np.load(f).astype(I64).reshape(-1)
    return out


def differ(a, b):
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or not np.array_equal(a[k], b[k]))
