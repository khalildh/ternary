"""The integer hybrid's whole training step as one recurrent ReGLU program (docs/reglu_learn.md, "The integer hybrid's
training step"): tfs/reglu_hybrid_parts.py (and the parts of tfs/reglu_block_parts.py it shares with #411's block)
composed as tern/intref_hybrid.py's Trainer.step does, at a tiny shape, with every parameter and all of the rule's
state held as circuit state.

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py) and run by its C evaluator, and the
reference is the Python spec (tern/intref_hybrid.py); tern can load neither.
"""
import math
from dataclasses import dataclass

import numpy as np

from tern import intref_hybrid as HY
from . import reglu_block_parts as P
from . import reglu_hybrid_parts as HP
from .reglu_block import Circuit
from .reglu_block_ops import cat

I32M = (1 << 31) - 1
M36 = (1 << P.LIMB) - 1
G_MAX = 1 << 20          # state domain: |gain| <= 16 real (intref_hybrid.Cfg's proofs assume |g| < 2^4)
E_MAX = HY.E_MAX - 1     # row scales (the Trainer raises at 2^29)


@dataclass
class HybridConfig:
    V: int = 5            # vocabulary
    D: int = 4            # model width (D0 = D)
    H: int = 2            # heads (head dim D / H, even for RoPE)
    F: int = 2            # code width per half (the cube has F^2 pairs)
    T: int = 3            # tokens per window (B = 1 window per step, one layer)
    steps: int = 20       # the schedule's length (Trainer steps)
    warmup: int = 3       # Trainer warmup
    seed: int = 1         # the run seed: every PRNG stream
    steps_max: int = 1 << 20
    lr: int = HY.LR       # the rule's peak lr (Q32): the Trainer's lr=
    loss_pos: tuple = None  # the target positions with a loss (the others IGNORE: SFT masking); None: all
    g_max: int = G_MAX    # the gains' state domain |g| <= g_max (Q16); a wider one is exact as far as the lowering's
                          # intervals hold (they are checked at build; intref_hybrid's own int64 proofs state |g| < 2^4
                          # for any D <= 1024, which at a small D leaves wide slack)

    def hcfg(self):
        return HY.Cfg(self.V, self.D, 1, self.H, self.F, 1, 1, self.T)

    def mats(self):
        return [(n, r, c) for n, r, c in HY.mat_names(self.hcfg())]

    def gains(self):
        return HY.gain_names(self.hcfg())


def amax(cfg):
    return ((math.isqrt(cfg.D) + 1) * cfg.g_max << 9) // 127


def ports(cfg):
    """the state: (name, shape, lo, hi)."""
    out = [('t', (), 0, cfg.steps_max), ('dom', (), 0, 1 << 40)]
    for n, r, c in cfg.mats():
        out += [(f'{n}.P', (r, c), -HY.QMAX16, HY.QMAX16), (f'{n}.e', (r,), 1, E_MAX), (f'{n}.m', (r, c), -32767, 32767),
                (f'{n}.r2lo', (r,), 0, M36), (f'{n}.r2hi', (r,), 0, M36), (f'{n}.c', (), 0, 1 << 32)]
    for n in cfg.gains():
        out += [(f'{n}.P', (cfg.D,), -cfg.g_max, cfg.g_max), (f'{n}.m', (cfg.D,), -32767, 32767),
                (f'{n}.r2lo', (1,), 0, M36), (f'{n}.r2hi', (1,), 0, M36), (f'{n}.c', (), 0, 1 << 32)]
    out += [('tok', (cfg.T,), 0, cfg.V - 1), ('tgt', (cfg.T,), 0, cfg.V - 1)]
    return out


BATCH = ('tok', 'tgt')


def step_fn(cfg):
    """The circuit's function: intref_hybrid.Trainer.step for one layer, B = 1 window, the trainer's defaults."""
    hc = cfg.hcfg()
    V, D, H, F, T = cfg.V, cfg.D, cfg.H, cfg.F, cfg.T
    D0, N = hc.D0, hc.N
    table = HY.rope_table(T, hc.DH)
    pos = np.arange(T)
    SQ = HY.sqd(D0)
    AM = amax(cfg)
    rseed = lambda n: cfg.seed + ((1000 + HY.rule_index(hc, n)) << 32)  # noqa: E731

    def fn(L, S):
        new, obs = {}, {}
        L.stage('schedule')
        t0 = S['t']
        t1 = L.addk(t0, 1)
        sc = P.sched(L, t0, cfg.steps, cfg.warmup)
        lr = P.scaled(L, cfg.lr, sc)
        lrwd = L.udiv_c(lr, HY.WD_DIV)[0]
        L.stage('forward')
        W8 = {n: HP.w8(L, S[f'{n}.P']) for n, _, _ in cfg.mats()}
        e = {n: S[f'{n}.e'] for n, _, _ in cfg.mats()}
        g = {n: S[f'{n}.P'] for n in cfg.gains()}
        oh = P.onehot_tokens(L, S['tok'], V)
        x, _ = P.iembed(L, W8['E'], e['E'], oh)
        h1 = P.inorm(L, x, g['0.ga'], D0, amax=AM)
        qkv = HP.lin(L, h1['q'], h1['a'], W8['0.qkv'], e['0.qkv'], 20, HY.QKV_MAX)
        q = P.irope(L, qkv[:, :D], pos, H, table, lim=HY.QKV_MAX)
        k = HP.ternary(L, P.irope(L, qkv[:, D:2 * D], pos, H, table, lim=HY.QKV_MAX), H)
        v = HP.ternary(L, qkv[:, 2 * D:], H)
        O, Pm = P.attend(L, q, k, v, H, fh=12)
        o8, ao = HP.quant(L, O)
        xm = HP.lin(L, o8, ao, W8['0.o'], e['0.o'], 16, I32M, res=x)
        h2 = P.inorm(L, xm, g['0.gm'], D0, amax=AM)
        p = HP.lin(L, h2['q'], h2['a'], W8['0.xy'], e['0.xy'], 16, HY.P_MAX)
        c8, ac, nn = HP.codes(L, p, F)
        xy, axy = HP.pair(L, c8, ac, F)
        x2 = HP.cube(L, xy, axy, W8['0.C'], e['0.C'], xm, D0)
        hf = P.inorm(L, x2, g['gf'], D0, amax=AM)
        logits = HP.lin(L, hf['q'], hf['a'], W8['E'], e['E'], 16, I32M)
        L.stage('loss')
        if cfg.loss_pos is None:
            dl = P.softmax_grad(L, logits, S['tgt'])
        else:                                   # intref_hybrid.masked_loss: an IGNORE target's dlogits row is 0
            kp = list(cfg.loss_pos)
            dk = P.softmax_grad(L, logits[kp], S['tgt'][kp])
            z = L.zeros((1, V))
            dl = cat([dk[kp.index(i):kp.index(i) + 1] if i in kp else z for i in range(T)], 0)
        obs.update(logits=logits, dlogits=dl)

        L.stage('backward')
        se = cfg.seed + (1 << 32)
        c0 = L.mulc(t1, HY.CTR_STRIDE)
        ctr = lambda j, w: L.addk(c0, 2 * j + w)  # noqa: E731
        G = {}
        dh = HP.lin_dx(L, dl, e['E'], W8['E'], se, ctr(4, 0))
        GE = HP.lin_dw(L, dl, hf['a'], hf['q'], 24, se, ctr(4, 1))
        dx, dg = P.inorm_bwd(L, x2, g['gf'], dh, hf, D0)
        G['gf'] = L.satc(dg)
        dxy = HP.lin_dx(L, dx, e['0.C'], W8['0.C'], se, ctr(3, 0), cube_sqd=SQ)
        G['0.C'] = HP.lin_dw(L, dx, axy, xy, 40, se, ctr(3, 1), cube_sqd=SQ)
        dp = HP.codes_bwd(L, dxy, c8, ac, p, nn, F)
        dhm = HP.lin_dx(L, dp, e['0.xy'], W8['0.xy'], se, ctr(2, 0))
        G['0.xy'] = HP.lin_dw(L, dp, h2['a'], h2['q'], 24, se, ctr(2, 1))
        dxb, dg = P.inorm_bwd(L, xm, g['0.gm'], dhm, h2, D0)
        G['0.gm'] = L.satc(dg)
        dx = L.satc(L.add(dx, dxb))
        dO = HP.lin_dx(L, dx, e['0.o'], W8['0.o'], se, ctr(1, 0))
        G['0.o'] = HP.lin_dw(L, dx, ao, o8, 24, se, ctr(1, 1))
        dq, dk, dv = P.iattn_bwd(L, q, k, v, dO, Pm, H, fh=12)
        dq, dk = P.irope(L, dq, pos, H, table, sign=-1), P.irope(L, dk, pos, H, table, sign=-1)
        dqkv = cat([dq, dk, dv], 1)
        dha = HP.lin_dx(L, dqkv, e['0.qkv'], W8['0.qkv'], se, ctr(0, 0))
        G['0.qkv'] = HP.lin_dw(L, dqkv, h1['a'], h1['q'], 24, se, ctr(0, 1))
        dxb, dg = P.inorm_bwd(L, x, g['0.ga'], dha, h1, D0)
        G['0.ga'] = L.satc(dg)
        dx = L.satc(L.add(dx, dxb))
        G['E'] = HP.embed_grad(L, GE, oh, dx)

        L.stage('clip')
        gmul, S2 = HP.clip_gmul(L, N, [G[n] for n, _, _ in cfg.mats()], [G[n] for n in cfg.gains()])
        obs.update(gmul=gmul, S2=S2, lr=lr)

        L.stage('srm_rule')

        def nst(n):
            return dict(r2lo=S[f'{n}.r2lo'], r2hi=S[f'{n}.r2hi'], c=S[f'{n}.c'])

        def put(n, o):
            for kk in ('r2lo', 'r2hi', 'c'):
                new[f'{n}.{kk}'] = o[kk]
        for n, r, c in cfg.mats():
            Pn, mn, en, o, _ = HP.srm_update(L, S[f'{n}.P'], G[n], nst(n), S[f'{n}.m'], lr, lrwd, gmul, rseed(n), t1,
                                             e=e[n])
            new[f'{n}.P'], new[f'{n}.m'], new[f'{n}.e'] = Pn, mn, en
            put(n, o)
        for n in cfg.gains():
            Pn, mn, _, o, _ = HP.srm_update(L, g[n].reshape(1, D), G[n].reshape(1, D), nst(n),
                                            S[f'{n}.m'].reshape(1, D), lr, L.zeros(()), gmul, rseed(n), t1, f=16)
            new[f'{n}.P'], new[f'{n}.m'] = Pn.reshape(D), mn.reshape(D)
            put(n, o)

        L.stage('state')
        new['t'] = t1
        new['tok'], new['tgt'] = S['tok'], S['tgt']
        nxt = {}
        for name, shape, lo, hi in ports(cfg):
            if name != 'dom':
                nxt[name] = L.assume(new[name], lo, hi)          # the next step's domain
        nxt['dom'] = L.add(S['dom'], L.domain())
        out = {name: nxt[name] for name, _, _, _ in ports(cfg)}  # the input's order: the recurrent state
        for kk, vv in obs.items():
            out['obs.' + kk] = vv
        return out
    return fn


class Hybrid(Circuit):
    """The composed step: the state in (ports(cfg)), the next state out under the same names, observers 'obs.*'."""

    def __init__(self, cfg):
        self.cfg = cfg
        super().__init__(ports(cfg), step_fn(cfg))
        self.state_names = [n for n, _, _, _ in ports(cfg)]

    def tick(self, state):
        out = self.run(state)
        nxt = {n: out[n] for n in self.state_names}
        return nxt, {k[4:]: v for k, v in out.items() if k.startswith('obs.')}


# ---------------------------------------------------------------- the reference: intref_hybrid.Trainer


def init_par(cfg, seed):
    """A random tiny integer hybrid: matrices from normal floats (quantize_rows), gains near 1.0."""
    rng = np.random.default_rng(seed)
    par = {}
    for n, r, c in cfg.mats():
        par[n], par[n + '.e'] = HY.quantize_rows(rng.normal(0, 0.5, (r, c)))
    for n in cfg.gains():
        par[n] = (1 << 16) + rng.integers(-4096, 4097, cfg.D)
    return par


def make_trainer(cfg, model_seed):
    return HY.Trainer(cfg.hcfg(), init_par(cfg, model_seed), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup)


def batches(cfg, data_seed, k):
    """k windows (tok, tgt) of a simple repeating language with 10% noise."""
    rng = np.random.default_rng(1000 + data_seed)
    n = 64 * cfg.V
    toks = np.tile(rng.permutation(cfg.V), n // cfg.V + 1)[:n]
    toks = np.where(rng.random(n) < 0.1, rng.integers(0, cfg.V, n), toks)
    out = []
    for _ in range(k):
        s = int(rng.integers(0, n - cfg.T - 1))
        out.append((toks[s:s + cfg.T].astype(np.int64), toks[s + 1:s + cfg.T + 1].astype(np.int64)))
    return out


def trainer_state(cfg, tr):
    """The circuit state of a Trainer (after tr.t steps)."""
    s = dict(t=tr.t, dom=0)
    for n, _, _ in cfg.mats():
        st = tr.st[n]
        s.update({f'{n}.P': st.P, f'{n}.e': st.e, f'{n}.m': st.m.astype(np.int64)})
        s[f'{n}.r2lo'] = [r & M36 for r in st.norm.r2]
        s[f'{n}.r2hi'] = [r >> P.LIMB for r in st.norm.r2]
        s[f'{n}.c'] = st.norm.c
        assert st.t == tr.t
    for n in cfg.gains():
        st = tr.st[n]
        s.update({f'{n}.P': st.P.reshape(-1), f'{n}.m': st.m.reshape(-1).astype(np.int64)})
        s[f'{n}.r2lo'] = [r & M36 for r in st.norm.r2]
        s[f'{n}.r2hi'] = [r >> P.LIMB for r in st.norm.r2]
        s[f'{n}.c'] = st.norm.c
    return {k: np.array(v, np.int64) for k, v in s.items()}       # copies: the trainer updates in place


def run_both(cfg, circ, model_seed, data_seed, k):
    """k steps of the Trainer and of the circuit from the same start; per step (trainer state, circuit state,
    observers, the Trainer's info)."""
    tr = make_trainer(cfg, model_seed)
    cs = trainer_state(cfg, tr)
    out = []
    for tok, tgt in batches(cfg, data_seed, k):
        info = tr.step(tok, tgt)
        cs, obs = circ.tick(dict(cs, tok=tok, tgt=tgt))
        out.append((trainer_state(cfg, tr), cs, obs, info))
    return out


def compare(cfg, ts, cs):
    """the names whose values differ between a trainer state and a circuit state."""
    return [n for n, v in ts.items() if n not in BATCH and
            not np.array_equal(np.asarray(v, np.int64).reshape(-1), np.asarray(cs[n], np.int64).reshape(-1))]
