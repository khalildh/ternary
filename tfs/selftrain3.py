"""Verified self-training, step 2c (docs/verified_selftrain.md, "Step 2c: a loop that learns"): step 2b's loop with a
**persistent candidate** (no round reset), digit tokens (tfs/selftrain3_spec.py formats), fuzzer v3 on the TRAIN split
of 0..N-1, and the hybrid's step with the loss on the answer positions only. One clocked ReGLU program; every tick,
with no host write:

    fuzz     u = lowbias32(prng_key(FUZZ_SEED, n + inst 2^20)) (32 bits); j = u mod |TRAIN|; (a, op, b) = TRAIN[j] by
             three constant tables (the split's TRAIN list is in the program, so in its hash).
    tool     r = op ? a - b : a + b (calc's semantics, tfs/calc.py `respond`, for operands 0..N-1; a minimal
             circuit, not a lowering of examples/wire/calc_net.tern); assume(r, 0, 2N-2).
    serialize  the decimal digits of a, b, r (constant divisions by 10) into the format's sequence; for colc / colx /
             colr the carries c_i = [a_i +- b_i +- c_{i-1} - r_i = +-10] from the operands' and the tool's digits.
    buffer   tok, tgt (the window of the format) into the state; n + 1.
    train    tfs/reglu_hybrid.step_fn (loss_pos: the answer positions) on cand and the buffer the PREVIOUS tick wrote.
    commit   cand' = full ? trained : cand; cur' = cur (the current weights pass through).

The candidate is never reset: it trains continuously, and the host reads states at checkpoints (every R ticks). The
frozen judge (tfs/selftrain3_judge.py) may write cur.* := cand.* (the only host write to the instance).

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py, tfs/reglu_hybrid*.py) and run by its
C evaluator, and the reference composes the Python spec (tern/intref_hybrid.py's Trainer); tern can load neither. The
split, fuzzer, tool and serializer also exist in tern (examples/selftrain3_fuzz.tern), checked against
tfs/selftrain3_spec.py.
"""
import copy
from dataclasses import dataclass, field

import numpy as np

from tern import intref_hybrid as HY
from . import reglu_hybrid as RH
from . import selftrain3_spec as S3
from .reglu_block import Circuit
from .reglu_block_ops import cat, stack


@dataclass
class LoopConfig:
    N: int = 100               # operands 0..N-1
    kind: str = 'colc'         # the sequence format (selftrain3_spec.Fmt)
    mask: int = 1
    R: int = 2000              # ticks per checkpoint
    D: int = 8
    F: int = 4
    H: int = 2
    steps: int = 40000         # the candidate's schedule (Trainer steps, warmup)
    warmup: int = 2000
    lr_mult: float = 1.0
    run_seed: int = 1          # the Trainer's seed (every PRNG stream of the step)
    g_max: int = 1 << 24       # the gains' exact domain (Q16: 256 real; reglu_hybrid's default 2^20 = 16 real is left
                               # by the final norm's gain near step 51k-63k of an 80k run: step 2c run 1)
    fmt: S3.Fmt = field(init=False)
    hybrid: RH.HybridConfig = field(init=False)

    def __post_init__(self):
        self.fmt = S3.Fmt(N=self.N, kind=self.kind, mask=self.mask)
        assert self.kind in ('col', 'colc', 'colx', 'colr'), 'the circuit serializes the column formats'
        self.hybrid = RH.HybridConfig(V=self.fmt.V, D=self.D, H=self.H, F=self.F, T=self.fmt.T, steps=self.steps,
                                      warmup=self.warmup, seed=self.run_seed, lr=int(HY.LR * self.lr_mult),
                                      loss_pos=tuple(self.fmt.answer_pos()) if self.mask else None,
                                      g_max=self.g_max)

    def as_dict(self):
        h = dict(self.hybrid.__dict__)
        h['loss_pos'] = list(h['loss_pos']) if h['loss_pos'] is not None else None
        return dict(N=self.N, kind=self.kind, mask=self.mask, R=self.R, D=self.D, F=self.F, H=self.H,
                    steps=self.steps, warmup=self.warmup, lr_mult=self.lr_mult, run_seed=self.run_seed, g_max=self.g_max,
                    fuzz_version=S3.FUZZ_VERSION, fuzz_seed=S3.FUZZ_SEED, split_salt=S3.SPLIT_SALT,
                    split_sha256=S3.split_hash(self.N), T=self.fmt.T, V=self.fmt.V, hybrid=h)


def train_names(cfg):
    return [n for n, _, _, _ in RH.ports(cfg) if n not in ('dom',) + RH.BATCH]


def ports(lc):
    cfg = lc.hybrid
    bp = {n: (s, lo, hi) for n, s, lo, hi in RH.ports(cfg)}
    out = [('n', (), 0, S3.N_MAX), ('full', (), 0, 1), ('inst', (), 0, S3.INST_MAX), ('dom', (), 0, 1 << 40),
           ('tok', (cfg.T,), 0, cfg.V - 1), ('tgt', (cfg.T,), 0, cfg.V - 1)]
    for pre in ('cand', 'cur'):
        for n in train_names(cfg):
            s, lo, hi = bp[n]
            out.append((f'{pre}.{n}', s, lo, hi))
    return out


def digits(L, x, n):
    """the n decimal digits of x >= 0, least significant first (the top one: the rest, bounded by x)."""
    out = []
    for i in range(n - 1):
        x, r = L.udiv_c(x, 10)
        out.append(r)
    out.append(L.fact(x, 0, 9))
    return out


def serialize(L, fmt, a, op, b, r):
    """the format's sequence (a list of scalar wires) of the task and the tool's answer r."""
    d = fmt.d
    o = L.addk(op, fmt.ADD)                       # ADD or SUB (SUB = ADD + 1)
    A, Bd, Rd = digits(L, a, d), digits(L, b, d), digits(L, r, d + 1)
    s = [o]
    if fmt.kind == 'col':
        for i in range(d):
            s += [A[i], Bd[i], Rd[i]]
        return s + [Rd[d]]
    c = L.zeros(())
    ro = 14 if fmt.kind == 'colr' else 0
    for i in range(d):                            # colc / colx / colr: the carry (borrow) of each column
        xa = L.lin((A[i], 1), (Bd[i], 1), (c, 1), (Rd[i], -1))           # add: 10 c_i
        xs = L.lin((Rd[i], 1), (A[i], -1), (Bd[i], 1), (c, 1))           # sub: 10 c_i
        c = L.eq(L.select(op, xs, xa), 10)
        if fmt.kind == 'colc':
            s += [A[i], Bd[i], Rd[i], c]
        else:                                     # X(op, c) = ADD + op + 2 c; result digits ro + r_i
            s += [A[i], Bd[i], L.addk(Rd[i], ro) if ro else Rd[i], L.lin((o, 1), (c, 2))]
    return s


def loop_fn(lc):
    cfg, fmt = lc.hybrid, lc.fmt
    N = lc.N
    train = S3.split(N)['train']
    NT = len(train)
    names = train_names(cfg)
    step = RH.step_fn(cfg)
    assert fmt.SUB == fmt.ADD + 1

    def fn(L, S):
        L.stage('fuzz')
        n, inst = S['n'], S['inst']
        ctr = L.lin((n, 1), (inst, 1 << 20))
        h = L.hash(L.key(S3.FUZZ_SEED, ctr), np.array([0]))
        u = L.hval(h).reshape(())
        j = L.fact(L.udiv_c(u, NT)[1], 0, NT - 1)
        a = L.table(j, [t[0] for t in train], 0)
        op = L.table(j, [t[1] for t in train], 0)
        b = L.table(j, [t[2] for t in train], 0)

        L.stage('tool')
        r = L.select(op, L.sub(a, b), L.add(a, b))
        r = L.assume(r, 0, 2 * N - 2)                    # (dom counts if not)

        L.stage('serialize')
        sq = [x.reshape(1) for x in serialize(L, fmt, a, op, b, r)]
        tok_n, tgt_n = cat(sq[:-1]), cat(sq[1:])
        n1 = L.assume(L.addk(n, 1), 0, S3.N_MAX)

        base = {k: S['cand.' + k] for k in names}
        out = step(L, dict(base, dom=S['dom'], tok=S['tok'], tgt=S['tgt']))
        L.stage('commit')
        full = S['full']
        new = {'n': n1, 'full': L.const(1).reshape(()), 'inst': inst, 'dom': out['dom'], 'tok': tok_n, 'tgt': tgt_n}
        for k in names:
            new['cand.' + k] = L.select(full, out[k], base[k])
            new['cur.' + k] = S['cur.' + k]
        res = {name: new[name] for name, _, _, _ in ports(lc)}
        res['obs.task'] = stack([a, op, b, r])
        return res
    return fn


class Loop(Circuit):
    def __init__(self, lc=None):
        self.lc = lc or LoopConfig()
        super().__init__(ports(self.lc), loop_fn(self.lc))
        self.state_names = [n for n, _, _, _ in ports(self.lc)]

    def tick(self, state):
        out = self.run(state)
        return {n: out[n] for n in self.state_names}, {k[4:]: v for k, v in out.items() if k.startswith('obs.')}

    def tick_flat(self, x):
        """one tick on a flat state vector: the next flat state and the task observed."""
        y = self.net.step(x)
        ns = len(x)
        a, b, _ = self.out_layout['obs.task']
        return np.asarray(y[:ns]), np.asarray(y[a:b])

    def unflat(self, x):
        return {n: np.asarray(x[a:b]).reshape(shape) for n, (a, b, shape, _, _) in self.in_layout.items()}


# ---------------------------------------------------------------- the reference loop


def init_par(lc, model_seed):
    return RH.init_par(lc.hybrid, model_seed)


def new_trainer(lc, model_seed):
    cfg = lc.hybrid
    return HY.Trainer(cfg.hcfg(), init_par(lc, model_seed), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup,
                      lr=cfg.lr)


class RefInstance:
    """One instance as the spec composes it: fuzz v3 -> calc.respond -> the format's window,
    intref_hybrid.Trainer.step on the masked targets."""

    def __init__(self, lc, cur, inst, cand=None):
        self.lc, self.inst = lc, inst
        self.train = S3.split(lc.N)['train']
        self.cur = copy.deepcopy(cur)
        self.cand = copy.deepcopy(cur if cand is None else cand)
        self.n, self.full = 0, 0
        self.tok = np.zeros(lc.fmt.T, np.int64)
        self.tgt = np.zeros(lc.fmt.T, np.int64)

    def tick(self):
        fmt = self.lc.fmt
        if self.full:
            keep = np.zeros(fmt.T, bool)
            keep[fmt.answer_pos()] = True
            tgt = np.where(keep, self.tgt, HY.IGNORE) if fmt.mask else self.tgt.copy()
            self.cand.step(self.tok.copy(), tgt)
        a, op, b = S3.fuzz(fmt.N, self.n, self.inst, self.train)
        r = S3.tool(a, op, b)
        s = np.array(fmt.seq(a, op, b, r), np.int64)
        self.tok, self.tgt = s[:-1].copy(), s[1:].copy()
        self.n += 1
        self.full = 1
        return (a, op, b, r)

    def state(self):
        cfg = self.lc.hybrid
        s = dict(n=self.n, full=self.full, inst=self.inst, dom=0, tok=self.tok, tgt=self.tgt)
        for pre, tr in (('cand', self.cand), ('cur', self.cur)):
            ts = RH.trainer_state(cfg, tr)
            for k in train_names(cfg):
                s[f'{pre}.{k}'] = ts[k]
        return {k: np.array(v, np.int64) for k, v in s.items()}


def initial_state(lc, cur_trainer, inst):
    return RefInstance(lc, cur_trainer, inst).state()


def compare(a, b, skip=()):
    return [k for k in a if k not in skip and not np.array_equal(np.asarray(a[k]).reshape(-1),
                                                                 np.asarray(b[k]).reshape(-1))]


def trainer_part(state, pre):
    return {k[len(pre) + 1:]: v for k, v in state.items() if k.startswith(pre + '.')}


def domain_exits(lc, state):
    """the state's names outside the circuit's declared domain (ports' bounds): what the circuit would clamp and
    count in dom. The reference backend computes no dom, so its runs check this instead."""
    return [n for n, _, lo, hi in ports(lc) if n != 'dom' and
            ((np.asarray(state[n]) < lo).any() or (np.asarray(state[n]) > hi).any())]


def adopt(state, src=None):
    """The host's one write: cur.* := cand.* of src (default: state itself). Returns a new state."""
    src = state if src is None else src
    s = dict(state)
    for k in src:
        if k.startswith('cand.'):
            s['cur.' + k[5:]] = np.array(src[k], np.int64)
    return s
