"""Verified self-training, step 2b (docs/verified_selftrain.md, "Step 2b: the hybrid in the loop"): step 1's loop with
the integer hybrid's training step (PR #413, tfs/reglu_hybrid.py: intref_hybrid.Trainer.step) in place of #411's
block, fuzzer v2 drawing only from the TRAIN split of a wider calc task set (tfs/selftrain2_spec.py). One clocked
ReGLU program; every tick, with no host write:

    fuzz     u = lowbias32(prng_key(FUZZ_SEED, n + inst 2^20)) mod 2^16; j = u mod |TRAIN|; (a, op, b) = TRAIN[j] by
             three constant tables (the split's TRAIN list is in the program, so in its hash).
    tool     r = op ? a - b : a + b on the task's tokens (calc's semantics, tfs/calc.py `respond`, for operands
             0..K-1; a minimal circuit, not a lowering of examples/wire/calc_net.tern); assume(r, 0, 2K-2).
    buffer   tok = [a, OP, b], tgt = [OP, b, r] into the batch slot; n + 1; phase + 1 mod R.
    select   base = (phase = 0) ? cur : cand (the round's reset of the candidate).
    train    tfs/reglu_hybrid.step_fn unchanged on base and the buffer the PREVIOUS tick wrote.
    commit   cand' = full ? trained : base; cur' = cur (the current weights pass through).

The host reads states between rounds; the frozen judge (tfs/selftrain2_judge.py) may write cur.* := cand.* (the only
host write). The candidate's step counter t, its schedule position, travels with it.

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py, tfs/reglu_hybrid*.py) and run by
its C evaluator, and the reference composes the Python spec (tern/intref_hybrid.py's Trainer); tern can load
neither. The fuzzer, tool and serializer also exist in tern (examples/selftrain2_fuzz.tern), checked against
tfs/selftrain2_spec.py.
"""
import copy
from dataclasses import dataclass, field

import numpy as np

from tern import intref_hybrid as HY
from . import reglu_hybrid as RH
from . import selftrain2_spec as S2
from .reglu_block import Circuit
from .reglu_block_ops import cat, stack


@dataclass
class LoopConfig:
    K: int = 5                 # operands 0..K-1
    R: int = 16                # ticks per round
    D: int = 8
    F: int = 4
    H: int = 2
    steps: int = 4000          # the candidate's schedule (Trainer steps, warmup)
    warmup: int = 200
    run_seed: int = 1          # the Trainer's seed (every PRNG stream of the step)
    hybrid: RH.HybridConfig = field(init=False)

    def __post_init__(self):
        self.hybrid = RH.HybridConfig(V=S2.vocab(self.K), D=self.D, H=self.H, F=self.F, T=3, steps=self.steps,
                                      warmup=self.warmup, seed=self.run_seed)

    def as_dict(self):
        return dict(K=self.K, R=self.R, D=self.D, F=self.F, H=self.H, steps=self.steps, warmup=self.warmup,
                    run_seed=self.run_seed, fuzz_version=S2.FUZZ_VERSION, fuzz_seed=S2.FUZZ_SEED,
                    split_salt=S2.SPLIT_SALT, hybrid=self.hybrid.__dict__)


def train_names(cfg):
    return [n for n, _, _, _ in RH.ports(cfg) if n not in ('dom',) + RH.BATCH]


def ports(lc):
    cfg = lc.hybrid
    bp = {n: (s, lo, hi) for n, s, lo, hi in RH.ports(cfg)}
    out = [('n', (), 0, S2.N_MAX), ('phase', (), 0, lc.R - 1), ('full', (), 0, 1), ('inst', (), 0, S2.INST_MAX),
           ('dom', (), 0, 1 << 40), ('tok', (cfg.T,), 0, cfg.V - 1), ('tgt', (cfg.T,), 0, cfg.V - 1)]
    for pre in ('cand', 'cur'):
        for n in train_names(cfg):
            s, lo, hi = bp[n]
            out.append((f'{pre}.{n}', s, lo, hi))
    return out


def loop_fn(lc):
    cfg = lc.hybrid
    K, R_ = lc.K, lc.R
    train = S2.split(K)['train']
    NT = len(train)
    names = train_names(cfg)
    step = RH.step_fn(cfg)
    ADD, SUB = S2.add_tok(K), S2.sub_tok(K)

    def fn(L, S):
        L.stage('fuzz')
        n, inst = S['n'], S['inst']
        ctr = L.lin((n, 1), (inst, 1 << 20))
        h = L.hash(L.key(S2.FUZZ_SEED, ctr), np.array([0]))
        u = L.hlow(h, 16).reshape(())
        j = L.udiv_c(u, NT)[1]
        j = L.fact(j, 0, NT - 1)
        a = L.table(j, [t[0] for t in train], 0)
        op = L.table(j, [t[1] for t in train], 0)
        b = L.table(j, [t[2] for t in train], 0)
        ta, to, tb = a, L.addk(op, ADD), b              # tokens: value v is token v

        L.stage('tool')
        sub = L.eq(to, SUB)                              # the tool reads the tokens only
        r = L.select(sub, L.sub(ta, tb), L.add(ta, tb))
        r = L.assume(r, 0, 2 * K - 2)                    # one value token (dom counts if not)

        L.stage('buffer')
        tok_n = cat([x.reshape(1) for x in (ta, to, tb)])
        tgt_n = cat([x.reshape(1) for x in (to, tb, r)])
        n1 = L.assume(L.addk(n, 1), 0, S2.N_MAX)
        last = L.eq(S['phase'], R_ - 1)
        ph1 = L.fact(L.sub(L.addk(S['phase'], 1), L.mulc(last, R_)), 0, R_ - 1)

        L.stage('select')
        p0 = L.eq(S['phase'], 0)
        base = {k: L.select(p0, S['cur.' + k], S['cand.' + k]) for k in names}

        out = step(L, dict(base, dom=S['dom'], tok=S['tok'], tgt=S['tgt']))
        L.stage('commit')
        full = S['full']
        new = {'n': n1, 'phase': ph1, 'full': L.const(1).reshape(()), 'inst': inst, 'dom': out['dom'],
               'tok': tok_n, 'tgt': tgt_n}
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
        """one tick on a flat state vector (no dict round trip): the next flat state and the task observed."""
        y = self.net.step(x)
        ns = len(x)
        a, b, _ = self.out_layout['obs.task']
        return np.asarray(y[:ns]), np.asarray(y[a:b])

    def unflat(self, x):
        return {n: np.asarray(x[a:b]).reshape(shape) for n, (a, b, shape, _, _) in self.in_layout.items()}


# ---------------------------------------------------------------- the reference loop


def new_trainer(lc, model_seed):
    cfg = lc.hybrid
    return HY.Trainer(cfg.hcfg(), RH.init_par(cfg, model_seed), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup)


class RefInstance:
    """One instance as the spec composes it: fuzz v2 -> calc.respond -> serialize, intref_hybrid.Trainer.step."""

    def __init__(self, lc, cur, inst):
        self.lc, self.inst = lc, inst
        self.train = S2.split(lc.K)['train']
        self.cur = copy.deepcopy(cur)
        self.cand = copy.deepcopy(cur)
        self.n, self.phase, self.full = 0, 0, 0
        self.tok = np.zeros(3, np.int64)
        self.tgt = np.zeros(3, np.int64)

    def tick(self):
        if self.phase == 0:
            self.cand = copy.deepcopy(self.cur)
        if self.full:
            self.cand.step(self.tok.copy(), self.tgt.copy())
        a, op, b = S2.fuzz(self.lc.K, self.n, self.inst, self.train)
        r = S2.tool(a, op, b)
        self.tok, self.tgt = S2.serialize(self.lc.K, a, op, b, r)
        self.n += 1
        self.phase = (self.phase + 1) % self.lc.R
        self.full = 1
        return (a, op, b, r)

    def state(self):
        cfg = self.lc.hybrid
        s = dict(n=self.n, phase=self.phase, full=self.full, inst=self.inst, dom=0, tok=self.tok, tgt=self.tgt)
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


def adopt(state, src=None):
    """The host's one write: cur.* := cand.* of src (default: state itself). Returns a new state."""
    src = state if src is None else src
    s = dict(state)
    for k in src:
        if k.startswith('cand.'):
            s['cur.' + k[5:]] = np.array(src[k], np.int64)
    return s
