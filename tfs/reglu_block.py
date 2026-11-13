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
        if 'dom' not in outs:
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


# ---------------------------------------------------------------- the composed step

from dataclasses import dataclass  # noqa: E402

from tern import intref as R  # noqa: E402
from tern import intref_trainstep as TS  # noqa: E402
from tern import intref_update as IU  # noqa: E402
from tern import intref_bwd as B  # noqa: E402
from . import reglu_block_parts as P  # noqa: E402
from .reglu_block_ops import stack  # noqa: E402

LINEARS = TS.LINEARS
GAINS = TS.GAINS
M36 = (1 << P.LIMB) - 1
G_MAX = 1 << 24          # state domain: |gain| <= 256 real (int32 in the spec)
ES_MAX = (1 << 38) - 1   # state domain: embedding row scale < 2^38 (the spec raises at 2^40)


@dataclass
class BlockConfig:
    V: int = 5            # vocabulary
    D: int = 4            # model width
    H: int = 2            # heads (head dim D / H, even for RoPE)
    F: int = 4            # SwiGLU hidden width
    T: int = 3            # tokens per window (B = 1 window per step)
    steps: int = 1000     # the schedule's length (hp.steps)
    warmup: int = 100     # hp.warmup
    seed: int = 1         # hp.seed
    steps_max: int = 1 << 20
    debug: bool = False    # intermediates as observers

    def hp(self):
        return TS.HP(B=1, T=self.T, steps=self.steps, warmup=self.warmup, seed=self.seed, eval_every=0)

    def shapes(self):
        D, F = self.D, self.F
        return dict(q=(D, D), k=(D, D), v=(D, D), o=(D, D), gate=(F, D), up=(F, D), down=(D, F))

    def gain_dims(self):
        return dict(attn_norm=self.D, attn_subln=self.D, mlp_norm=self.D, mlp_subln=self.F, norm=self.D)


def trit_r2_bound(cfg):
    gb = 127 * 127 * cfg.T
    return gb * gb * 256 + 256


def ports(cfg):
    """the state: (name, shape, lo, hi)."""
    V, D, T = cfg.V, cfg.D, cfg.T
    out = [('t', (), 0, cfg.steps_max), ('dom', (), 0, 1 << 40),
           ('E8', (V, D), -127, 127), ('Es', (V,), 1, ES_MAX)]
    for g, n in cfg.gain_dims().items():
        out.append((f'g.{g}', (n,), -G_MAX, G_MAX))
    for k, shp in cfg.shapes().items():
        out.append((f'W.{k}', shp, -1, 1))
    out.append(('scales', (7,), 1, (1 << 24) - 1))
    for k, shp in cfg.shapes().items():
        out += [(f'acc.{k}', shp, -IU.LMAX, IU.LMAX), (f'r2.{k}', (), 0, trit_r2_bound(cfg)), (f'c.{k}', (), 0, 1 << 32),
                (f'flips.{k}', (), 0, 1 << 40)]
    for name, groups in [('embed', V)] + [(g, 1) for g in cfg.gain_dims()] + [('scales', 1)]:
        out += [(f'sr.{name}.r2lo', (groups,), 0, M36), (f'sr.{name}.r2hi', (groups,), 0, M36),
                (f'sr.{name}.c', (), 0, 1 << 32)]
    out += [('tok', (T,), 0, V - 1), ('tgt', (T,), 0, V - 1)]
    return out


BATCH = ('tok', 'tgt')


def step_fn(cfg):
    """The circuit's function: Trainer.step for one block (B = 1 window), as tern/intref_trainstep.py writes it."""
    hp = cfg.hp()
    V, D, H, T = cfg.V, cfg.D, cfg.H, cfg.T
    rope, silu = R.tables(D // H)
    pos = np.arange(T)
    SH = {k: R.F_W + R.F_A - R.OUT_FORMAT[k][0] for k in LINEARS}
    BITS = {k: R.OUT_FORMAT[k][1] for k in LINEARS}

    def fn(L, S):
        new, obs = {}, {}
        L.stage('schedule')
        t0 = S['t']
        t1 = L.addk(t0, 1)
        sc = P.sched(L, t0, hp.steps, hp.warmup)
        gamma, eta, lr = P.scaled(L, hp.gamma, sc), P.scaled(L, hp.eta, sc), P.scaled(L, hp.lr, sc)
        lrwd = L.udiv_c(lr, hp.wd_div)[0]
        g = {k: S[f'g.{k}'] for k in cfg.gain_dims()}
        W = {k: S[f'W.{k}'] for k in LINEARS}
        scale = {k: S['scales'][j] for j, k in enumerate(LINEARS)}
        E8, Es = S['E8'], S['Es']

        def lin(k, h):
            return P.bitlinear(L, W[k], scale[k], SH[k], BITS[k], h)

        L.stage('forward')
        oh = P.onehot_tokens(L, S['tok'], V)
        x0, _ = P.iembed(L, E8, Es, oh)
        h1 = P.inorm(L, x0, g['attn_norm'])
        Q = P.irope(L, lin('q', h1), pos, H, rope)
        K = P.irope(L, lin('k', h1), pos, H, rope)
        Vv = lin('v', h1)
        att, Pm = P.attend(L, Q, K, Vv, H)
        h2 = P.inorm(L, att, g['attn_subln'])
        x1 = L.sat(L.add(x0, lin('o', h2)), 32)
        h3 = P.inorm(L, x1, g['mlp_norm'])
        gate, up = lin('gate', h3), lin('up', h3)
        sg = P.isilu(L, gate, silu)
        gg = P.imul(L, sg, up, R.MUL_SHIFT)
        h4 = P.inorm(L, gg, g['mlp_subln'])
        x2 = L.sat(L.add(x1, lin('down', h4)), 32)
        hf = P.inorm(L, x2, g['norm'])
        logits, a_head = P.ihead(L, E8, Es, hf)
        L.stage('loss')
        dl = P.softmax_grad(L, logits, S['tgt'])
        obs.update(logits=logits, dlogits=dl)

        L.stage('backward')
        se = TS.seed_err(hp)
        ctr0 = L.mulc(t1, TS.CTR_STRIDE)
        Gs = {}

        def blin(k, dy, h):
            j = LINEARS.index(k)
            dx_, G_ = P.lin_bwd(L, W[k], scale[k], dy, h, se, L.addk(ctr0, 2 * j))
            Gs[k] = G_
            return dx_

        dh, dE = P.ihead_bwd(L, E8, Es, hf['q'], a_head, dl)
        dx, dg_final = P.inorm_bwd(L, x2, g['norm'], dh, hf)
        dots, dgain = {}, {}
        dots['down'] = L.sub(P.idot(L, dx, x2, 24), P.idot(L, dx, x1, 24))
        dgg = blin('down', dx, h4)
        dgg, dgain['mlp_subln'] = P.inorm_bwd(L, gg, g['mlp_subln'], dgg, h4)
        dsg, dup = P.imul_bwd(L, sg, up, dgg, R.F_H, R.F_H)
        dgate = P.isilu_bwd(L, gate, dsg, B.DSILU)
        dots['gate'] = P.idot(L, dgate, gate, 16)
        dots['up'] = P.idot(L, dup, up, 16)
        dh3 = P.iaddc(L, blin('gate', dgate, h3), blin('up', dup, h3))
        dxb, dgain['mlp_norm'] = P.inorm_bwd(L, x1, g['mlp_norm'], dh3, h3)
        dx = P.iaddc(L, dx, dxb)
        dots['o'] = L.sub(P.idot(L, dx, x1, 24), P.idot(L, dx, x0, 24))
        datt = blin('o', dx, h2)
        datt, dgain['attn_subln'] = P.inorm_bwd(L, att, g['attn_subln'], datt, h2)
        dQ, dK, dV = P.iattn_bwd(L, Q, K, Vv, datt, Pm, H)
        dots['q'] = P.idot(L, dQ, Q, 16)
        dots['k'] = P.idot(L, dK, K, 16)
        dots['v'] = P.idot(L, dV, Vv, 16)
        dQ = P.irope(L, dQ, pos, H, rope, sign=-1)
        dK = P.irope(L, dK, pos, H, rope, sign=-1)
        dh1 = P.iaddc(L, P.iaddc(L, blin('q', dQ, h1), blin('k', dK, h1)), blin('v', dV, h1))
        dxb, dgain['attn_norm'] = P.inorm_bwd(L, x0, g['attn_norm'], dh1, h1)
        dx = P.iaddc(L, dx, dxb)
        dEmb = P.iembed_bwd(L, dE, oh, dx)
        if cfg.debug:
            obs.update({f'G.{k}': v for k, v in Gs.items()}, dEmb=dEmb, dg_final=dg_final,
                       **{f'dgain.{k}': v for k, v in dgain.items()}, **{f'dot.{k}': v for k, v in dots.items()},
                       x0=x0, x1=x1, x2=x2, att=att, Q=Q, gg=gg, h1q=h1['q'], h1a=h1['a'], h1r=h1['r'], h1s=h1['s'], h1v=h1['v'], gA=g['attn_norm'], qraw=lin('q', h1))

        L.stage('trit_update')
        for j, k in enumerate(LINEARS):
            nt, acc, ts = P.trit_update(L, W[k], S[f'acc.{k}'], Gs[k], dict(r2=S[f'r2.{k}'], c=S[f'c.{k}']), eta, gamma,
                                        TS.seed_tensor(hp, j), t0, t1)
            new[f'W.{k}'], new[f'acc.{k}'] = nt, acc
            new[f'r2.{k}'], new[f'c.{k}'] = ts['r2'], ts['c']
            new[f'flips.{k}'] = L.add(S[f'flips.{k}'], ts['flips'])
            obs[f'K.{k}'], obs[f'S.{k}'] = ts['K'], ts['S']

        L.stage('sr_rule')
        ge = P.isat_shr(L, dEmb, TS.G_SHIFT_EMBED)
        ggr = {k: P.isat_shr(L, dgain[k], TS.G_SHIFT_GAIN) for k in GAINS}
        ggr['norm'] = P.isat_shr(L, dg_final, TS.G_SHIFT_GAIN)
        gs = stack([P.scale_grad(L, dots[k], scale[k], k) for k in LINEARS])
        gmul = P.clip_gmul(L, T, ge, [ggr[k] for k in GAINS] + [ggr['norm']], gs)
        obs.update(gmul=gmul, eta=eta, gamma=gamma, lr=lr)
        sd = lambda k: hp.seed + ((1000 + k) << 32)  # noqa: E731

        def nst(name):
            return dict(r2lo=S[f'sr.{name}.r2lo'], r2hi=S[f'sr.{name}.r2hi'], c=S[f'sr.{name}.c'])

        def put(name, o):
            for kk in ('r2lo', 'r2hi', 'c'):
                new[f'sr.{name}.{kk}'] = o[kk]
        Pn, en, o = P.sr_update(L, E8, ge, nst('embed'), lr, lrwd, gmul, sd(0), t1, e=Es)
        new['E8'], new['Es'] = Pn, en
        put('embed', o)
        for gi, k in enumerate(GAINS):
            n = cfg.gain_dims()[k]
            Pn, _, o = P.sr_update(L, g[k].reshape(1, n), ggr[k].reshape(1, n), nst(k), lr, L.zeros(()), gmul,
                                   sd(1 + gi), t1, f=16)
            new[f'g.{k}'] = Pn.reshape(n)
            put(k, o)
        Pn, _, o = P.sr_update(L, S['scales'].reshape(1, 7), gs.reshape(1, 7), nst('scales'), lr, L.zeros(()), gmul,
                               sd(6), t1, f=24)
        new['scales'] = L.clip(Pn.reshape(7), hp.scale_min, (1 << 24) - 1)
        put('scales', o)
        Pn, _, o = P.sr_update(L, g['norm'].reshape(1, D), ggr['norm'].reshape(1, D), nst('norm'), lr, L.zeros(()),
                               gmul, sd(5), t1, f=16)
        new['g.norm'] = Pn.reshape(D)
        put('norm', o)

        L.stage('state')
        new['t'] = t1
        new['tok'], new['tgt'] = S['tok'], S['tgt']
        nxt = {}
        for name, shape, lo, hi in ports(cfg):
            if name != 'dom':
                nxt[name] = L.assume(new[name], lo, hi)          # the next step's domain
        nxt['dom'] = L.add(S['dom'], L.domain())
        out = {name: nxt[name] for name, _, _, _ in ports(cfg)}  # the input's order: the recurrent state
        for k, v in obs.items():
            out['obs.' + k] = v
        return out
    return fn


class Block(Circuit):
    """The composed step: the state in (ports(cfg)), the next state out under the same names, observers 'obs.*'."""

    def __init__(self, cfg):
        self.cfg = cfg
        super().__init__(ports(cfg), step_fn(cfg))
        self.state_names = [n for n, _, _, _ in ports(cfg)]

    def tick(self, state):
        out = self.run(state)
        nxt = {n: out[n] for n in self.state_names}
        return nxt, {k[4:]: v for k, v in out.items() if k.startswith('obs.')}


# ---------------------------------------------------------------- the reference: intref_trainstep.Trainer


def init_model(cfg, seed):
    """A random tiny integer model in the load_imodel format."""
    rng = np.random.default_rng(seed)
    V, D, H = cfg.V, cfg.D, cfg.H
    rope, silu = R.tables(D // H)
    m = {'n_layers': np.array(1), 'n_heads': np.array(H), 'embed.q': rng.integers(-127, 128, (V, D)).astype(np.int8),
         'embed.scale': rng.integers(1 << 25, 1 << 27, V).astype(np.int64),
         'norm': np.full(D, 1 << 16, np.int32), 'rope': rope.reshape(-1), 'silu': silu}
    for k, n in cfg.gain_dims().items():
        if k != 'norm':
            m[f'layers.0.{k}'] = np.full(n, 1 << 16, np.int32)
    for k, shp in cfg.shapes().items():
        frac, bits = R.OUT_FORMAT[k]
        m[f'layers.0.{k}.codes'] = rng.integers(-1, 2, shp).astype(np.int8)
        m[f'layers.0.{k}.scale'] = np.array(int(rng.integers(1 << 21, 1 << 23)), np.int64)
        m[f'layers.0.{k}.shift'] = np.array(R.F_W + R.F_A - frac, np.int64)
        m[f'layers.0.{k}.bits'] = np.array(bits, np.int64)
    return m


def trainer_state(cfg, tr):
    """The circuit state of a Trainer (after tr.t steps)."""
    M = tr.M
    s = dict(t=tr.t, dom=0, E8=M.E8, Es=M.Escale)
    for k in cfg.gain_dims():
        s[f'g.{k}'] = M['norm'] if k == 'norm' else M[f'layers.0.{k}']
    for k in LINEARS:
        s[f'W.{k}'] = M[f'layers.0.{k}.codes']
        st = tr.states[0, k]
        s[f'acc.{k}'], s[f'r2.{k}'], s[f'c.{k}'], s[f'flips.{k}'] = st.acc, st.r2, st.c, st.flips
    s['scales'] = [int(M[f'layers.0.{k}.scale']) for k in LINEARS]
    for name, key in [('embed', 'embed')] + [(g, (0, g)) for g in GAINS] + [('norm', 'norm'), ('scales', 'scales')]:
        st = tr.pst[key]
        s[f'sr.{name}.r2lo'] = [r & M36 for r in st.norm.r2]
        s[f'sr.{name}.r2hi'] = [r >> P.LIMB for r in st.norm.r2]
        s[f'sr.{name}.c'] = st.norm.c
    return {k: np.array(v, np.int64) for k, v in s.items()}       # copies: the trainer updates in place


def make_trainer(cfg, model_seed, data_seed, workdir, n_tokens=4096):
    """A Trainer on a random tiny model and a token file of a simple repeating language (data_seed)."""
    from pathlib import Path
    rng = np.random.default_rng(data_seed)
    period = rng.permutation(cfg.V)
    toks = np.tile(period, n_tokens // cfg.V + 1)[:n_tokens]
    noise = rng.random(n_tokens) < 0.1
    toks = np.where(noise, rng.integers(0, cfg.V, n_tokens), toks).astype(np.uint16)
    p = Path(workdir) / f'tok_{data_seed}.u16'
    toks.tofile(p)
    hp = cfg.hp()
    hp.data_seed = 12345 + data_seed
    return TS.Trainer(init_model(cfg, model_seed), hp, str(p))


def run_both(cfg, blk, model_seed, data_seed, k, workdir):
    """k steps of the Trainer and of the circuit from the same start; returns per step (trainer state, circuit state,
    observers, the step's tokens)."""
    tr = make_trainer(cfg, model_seed, data_seed, workdir)
    batches = []
    orig = tr.batch

    def batch():
        x, y = orig()
        batches.append((x, y))
        return x, y
    tr.batch = batch
    cs = trainer_state(cfg, tr)
    out = []
    for _ in range(k):
        info = tr.step()
        x, y = batches[-1]
        cs = dict(cs, tok=x.reshape(-1), tgt=y.reshape(-1))
        cs, obs = blk.tick(cs)
        out.append((trainer_state(cfg, tr), cs, obs, info))
    return out


def compare(cfg, ts, cs):
    """the names whose values differ between a trainer state and a circuit state."""
    bad = []
    for name, v in ts.items():
        if name in BATCH:
            continue
        if not np.array_equal(np.asarray(v, np.int64).reshape(-1), np.asarray(cs[name], np.int64).reshape(-1)):
            bad.append(name)
    return bad
