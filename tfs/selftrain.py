"""Verified self-training, step 1 (docs/verified_selftrain.md): a tiny loop with no filesystem in ONE clocked ReGLU
program. Every tick, with no host write:

    fuzz     a counter-driven PRNG in gates draws a calc task (a OP b, a, b in 0..2, OP in {add, sub}; for sub the
             operands are ordered so the answer is >= 0). Fixed and versioned (FUZZ_VERSION): part of the program.
    tool     an exact add / sub circuit on the task's tokens: calc's semantics (tfs/calc.py `respond`) restricted to
             single-digit operands whose answer is one digit. It is a minimal circuit of the same semantics, not a
             lowering of examples/wire/calc_net.tern.
    buffer   the task and answer serialized as tokens of the tiny model's vocabulary, into the batch slot of the state:
             tok = [a, OP, b], tgt = [OP, b, r] (one window of T = 3 next-token targets; the answer is tgt[2]).
    train    the PR #411 training step (tfs/reglu_block.py, intref_trainstep.Trainer.step) on the buffer the PREVIOUS
             tick wrote, applied to a CANDIDATE copy of the whole trainer state; the current copy passes through.

The phase counter (phase = n mod R) resets the candidate to the current copy at the start of every round (phase 0,
before training), so a round is R training steps from the current weights. The host only reads the state; between
rounds a frozen judge outside the circuit (tfs/selftrain_judge.py) may write `cur.*` := `cand.*` (adoption), the only
host write. `full` is 0 only in S_0, whose buffer is empty: tick 0 fuzzes but does not train.

Vocabulary (V = 7): 0..4 the digits, 5 ADD, 6 SUB. Model: tfs/reglu_block.BlockConfig with V = 7, D = 4, H = 2,
F = 4, T = 3.

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py, tfs/reglu_block*.py) and run by
its C evaluator, and the reference composes the Python spec (tern/intref_trainstep.py's Trainer); tern can load
neither. The fuzzer and tool reference also exists in tern (examples/selftrain_fuzz.tern), checked against this.
"""
import copy
from dataclasses import dataclass, field

import numpy as np

from tern import intref_bwd as B
from tern import intref_trainstep as TS
from . import calc as C
from . import reglu_block as RB
from .reglu_block import Circuit
from .reglu_block_ops import cat, stack

FUZZ_VERSION = 1
FUZZ_SEED = 0x5E1F7A11 + (FUZZ_VERSION << 32)    # the fuzzer's PRNG domain (high word: version)
ND = 3            # operand digits 0..ND-1
ADD, SUB = 5, 6
VOCAB = 7
N_MAX = (1 << 20) - 1      # loop tick counter domain
INST_MAX = (1 << 11) - 1   # instance (fuzz stream) id


@dataclass
class LoopConfig:
    R: int = 8                 # ticks per round
    block: RB.BlockConfig = field(default_factory=lambda: RB.BlockConfig(V=VOCAB, D=4, H=2, F=4, T=3, steps=200,
                                                                          warmup=8))

    def as_dict(self):
        return dict(R=self.R, fuzz_version=FUZZ_VERSION, fuzz_seed=FUZZ_SEED, block=self.block.__dict__)


def train_names(cfg):
    return [n for n, _, _, _ in RB.ports(cfg) if n not in ('dom',) + RB.BATCH]


def ports(lc):
    cfg = lc.block
    bp = {n: (s, lo, hi) for n, s, lo, hi in RB.ports(cfg)}
    out = [('n', (), 0, N_MAX), ('phase', (), 0, lc.R - 1), ('full', (), 0, 1), ('inst', (), 0, INST_MAX),
           ('dom', (), 0, 1 << 40), ('tok', (cfg.T,), 0, cfg.V - 1), ('tgt', (cfg.T,), 0, cfg.V - 1)]
    for pre in ('cand', 'cur'):
        for n in train_names(cfg):
            s, lo, hi = bp[n]
            out.append((f'{pre}.{n}', s, lo, hi))
    return out


# ---------------------------------------------------------------- the reference: fuzzer, tool, serializer


def fuzz(n, inst):
    """The task of tick n of instance inst: (a, op, b), op 0 add / 1 sub. lowbias32 of key(FUZZ_SEED, n + inst 2^20)
    at index 0; its low 16 bits u give a = u mod 3, b = (u // 3) mod 3, op = (u // 9) mod 2; sub orders a >= b."""
    key = B.prng_key(FUZZ_SEED, n + (inst << 20))
    u = int(B.rnd32(np.array([0]), key)[0]) & 0xFFFF
    a, q = u % ND, u // ND
    b, q = q % ND, q // ND
    op = q % 2
    if op == 1 and a < b:
        a, b = b, a
    return a, op, b


_LAY = C.Layout(100)


def tool(a, op, b):
    """calc's response to <|calc|> a OP b <|calc_eq|> (tfs/calc.py `respond`, the spec), as the answer's value; it
    must be one digit (the serializer's domain)."""
    call = _LAY.call(a, 'sub' if op else 'add', b)
    resp = C.respond(_LAY, [0] + call, len(call))
    assert len(resp) == 2 and resp[-1] == _LAY.DONE and resp[0] in _LAY.dval, resp
    return _LAY.dval[resp[0]]


def serialize(a, op, b, r):
    o = SUB if op else ADD
    return np.array([a, o, b], np.int64), np.array([o, b, r], np.int64)


def tasks():
    """The fuzzer's support: every (a, op, b) it can draw (15 tasks), with the tool's answer."""
    out = []
    for op in (0, 1):
        for a in range(ND):
            for b in range(ND):
                if op == 0 or a >= b:
                    out.append((a, op, b, tool(a, op, b)))
    return out


# ---------------------------------------------------------------- the circuit


def loop_fn(lc):
    cfg = lc.block
    R_ = lc.R
    names = train_names(cfg)
    step = RB.step_fn(cfg)

    def fn(L, S):
        L.stage('fuzz')
        n, inst = S['n'], S['inst']
        ctr = L.lin((n, 1), (inst, 1 << 20))
        key = L.key(FUZZ_SEED, ctr)
        h = L.hash(key, np.array([0]))
        u = L.hlow(h, 16).reshape(())
        q, a = L.udiv_c(u, ND)
        q, b = L.udiv_c(q, ND)
        op = L.udiv_c(q, 2)[1]
        sw = L.band(op, L.gt2(b, a))
        a, b = L.select(sw, b, a), L.select(sw, a, b)
        ta, to, tb = a, L.addk(op, ADD), b          # tokens: digit d is token d

        L.stage('tool')
        sub = L.eq(to, SUB)                          # the tool reads tokens only
        r = L.select(sub, L.sub(ta, tb), L.add(ta, tb))
        r = L.assume(r, 0, 4)                        # calc's response is one digit token (dom counts if not)

        L.stage('buffer')
        tok_n = cat([x.reshape(1) for x in (ta, to, tb)])
        tgt_n = cat([x.reshape(1) for x in (to, tb, r)])
        n1 = L.assume(L.addk(n, 1), 0, N_MAX)
        last = L.eq(S['phase'], R_ - 1)
        ph1 = L.sub(L.addk(S['phase'], 1), L.mulc(last, R_))
        ph1 = L.fact(ph1, 0, R_ - 1)

        L.stage('select')
        p0 = L.eq(S['phase'], 0)
        base = {k: L.select(p0, S['cur.' + k], S['cand.' + k]) for k in names}

        bs = dict(base, dom=S['dom'], tok=S['tok'], tgt=S['tgt'])
        out = step(L, bs)                            # stages: schedule .. state (the block's)
        L.stage('commit')
        full = S['full']
        new = {'n': n1, 'phase': ph1, 'full': L.const(1).reshape(()), 'inst': inst, 'dom': out['dom'],
               'tok': tok_n, 'tgt': tgt_n}
        for k in names:
            new['cand.' + k] = L.select(full, out[k], base[k])
        for k in names:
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

    def unflat(self, x):
        return {n: np.asarray(x[a:b]).reshape(shape) for n, (a, b, shape, _, _) in self.in_layout.items()}


# ---------------------------------------------------------------- the reference loop


def new_trainer(cfg, model_seed, workdir):
    """A Trainer on the random tiny model of tfs/reglu_block.init_model; its data file is a placeholder (the loop
    feeds every batch)."""
    from pathlib import Path
    p = Path(workdir) / 'empty.u16'
    np.zeros(64, np.uint16).tofile(p)
    tr = TS.Trainer(RB.init_model(cfg, model_seed), cfg.hp(), str(p))
    tr.train = None
    return tr


class RefInstance:
    """One instance of the loop as the spec composes it: fuzz -> tool -> serialize, Trainer.step on the buffer."""

    def __init__(self, lc, cur, inst):
        self.lc, self.inst = lc, inst
        self.cur = copy.deepcopy(cur)
        self.cand = copy.deepcopy(cur)
        self.n, self.phase, self.full = 0, 0, 0
        self.tok = np.zeros(lc.block.T, np.int64)
        self.tgt = np.zeros(lc.block.T, np.int64)

    def tick(self):
        if self.phase == 0:
            self.cand = copy.deepcopy(self.cur)
        if self.full:
            x, y = self.tok[None].copy(), self.tgt[None].copy()
            self.cand.batch = lambda: (x, y)
            self.cand.step()
            del self.cand.batch
        a, op, b = fuzz(self.n, self.inst)
        r = tool(a, op, b)
        self.tok, self.tgt = serialize(a, op, b, r)
        self.n += 1
        self.phase = (self.phase + 1) % self.lc.R
        self.full = 1
        return (a, op, b, r)

    def adopt(self):
        self.cur = copy.deepcopy(self.cand)

    def state(self):
        cfg = self.lc.block
        s = dict(n=self.n, phase=self.phase, full=self.full, inst=self.inst, dom=0, tok=self.tok, tgt=self.tgt)
        for pre, tr in (('cand', self.cand), ('cur', self.cur)):
            ts = RB.trainer_state(cfg, tr)
            for k in train_names(cfg):
                s[f'{pre}.{k}'] = ts[k]
        return {k: np.array(v, np.int64) for k, v in s.items()}


def initial_state(lc, cur_trainer, inst):
    """S_0 of an instance: the current weights (and their copy as the candidate), an empty buffer."""
    return RefInstance(lc, cur_trainer, inst).state()


def compare(a, b, skip=()):
    return [k for k in a if k not in skip and not np.array_equal(np.asarray(a[k]).reshape(-1),
                                                                 np.asarray(b[k]).reshape(-1))]


def adopt(state):
    """The host's one write: cur.* := cand.* (returns a new state)."""
    s = dict(state)
    for k in list(s):
        if k.startswith('cand.'):
            s['cur.' + k[5:]] = np.array(s[k], np.int64)
    return s


def trainer_part(state, pre):
    """The block trainer state under prefix pre ('cand' / 'cur')."""
    return {k[len(pre) + 1:]: v for k, v in state.items() if k.startswith(pre + '.')}
