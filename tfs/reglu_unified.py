"""The unified program (docs/reglu_incircuit_learn.md, "The unified program"): the agent and its trainer as one tick
(tfs/reglu_tick.py with answer mode, tfs/reglu_agent.py) run by the executor with addressed memory (tfs/reglu_mem.py),
and the replay of a conversation in lockstep with the shipped agent's program.

    U = Unified()                              # builds the d128 tick, loads step_06000 into every version
    U.lockstep(case, 'inline', shipped)        # one conversation against the shipped PackedNetwork, every microtick

Under the layout map (the shipped flat cache slot s holds token t[s] of owner o[s] at local position j[s]; the unified
cache keeps that row at N + o[s] T + j[s]) a conversation is the same if, at every microtick: every agent state value
both programs have is equal (the token / owner / position / copy / prompt memories, the 14 actor registers, the
latches, the phase, at, fault, pending, budget, tlast); the logits equal; and on a block microtick the block's residual,
the K/V row it writes (levels times the unit) and the attention probabilities over the actor's own keys are equal (the
shipped program's on every other key are 0), and the forward's key block is the actor's own (its address register).
Then the tokens, owners, positions, the registers at each commit, the skill events, the public answer, halt, fault and
the microticks to halt are equal too.

Python: it drives the Python lowering, the ctypes executor and the shipped executor.
"""
import json
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid as HY
from . import actor_mid_data as D
from . import reglu_mem as RM
from . import reglu_mem_layout as ML
from . import reglu_tick_ref as TR
from .reglu_agent import state_spec

DMODE = {'inline': 0, 'token': 1, 'zero': 2}
CFG = (85, 128, 4, 4, 8, 4, 16, 40)
SELFIMPROVE = Path(__file__).resolve().parents[1].parent / 'reglu-selfimprove'


def load_trainer(step, sh):
    """intref_hybrid.Trainer at a native checkpoint with its whole rule state (as tfs/reglu_selfimprove_ref.py)."""
    step = Path(step)
    cfg = sh.cfg
    par = {}
    for n, _, _ in HY.mat_names(cfg):
        par[n], par[n + '.e'] = np.load(step / f'{n}.npy').astype(np.int64), np.load(step / f'{n}.e.npy').astype(np.int64)
    for n in HY.gain_names(cfg):
        par[n] = np.load(step / f'{n}.npy').astype(np.int64).reshape(-1)
    tr = HY.Trainer(cfg, par, seed=sh.seed, steps=sh.steps, warmup=sh.warmup, lr=sh.lr)
    for n, st in tr.st.items():
        st.m = np.load(step / f'{n}.m.npy').astype(np.int16).reshape(st.P.shape)
        hi = np.load(step / f'{n}.r2hi.npy').astype(object).reshape(-1)
        lo = np.load(step / f'{n}.r2lo.npy').astype(object).reshape(-1)
        st.norm.r2 = [(int(h) << 62) + int(l_) for h, l_ in zip(hi, lo)]
        c, t = (int(v) for v in np.load(step / f'{n}.ct.npy').reshape(-1))
        st.norm.c, st.t = c, t
    tr.t = tr.st['E'].t
    return tr


def shape(seed=10, steps=6200, warmup=20, lr=4294967, z=False):
    """the unified program's shape; z: with the Z units, the self-improve run's schedule (200 steps from step 6000,
    warmup 20) and its tables' sizes."""
    if z:
        steps, warmup = 200, 20
    sh = TR.Shape(HY.Cfg(*CFG), latent=1, kw=4, steps=steps, warmup=warmup, lr=lr, seed=seed, t0=6000 if z else 0)
    sh.answer = True
    if z:
        from . import reglu_zunit as ZS
        sh.zunit = True
        sh.zdims = (len(ZS.repair_table()[1]), len(np.load(ZS.AGENT_DATA / 'train.tokens.npy')))
    return sh


class Unified:
    def __init__(self, ckpt, sh=None, circ=None, threads=1):
        self.sh = sh or shape()
        self.ex = RM.MemExec(self.sh, circ=circ, threads=threads)
        self.circ, self.lay = self.ex.circ, self.ex.lay
        self.tr = load_trainer(ckpt, self.sh)
        self.M = TR.init_memory(self.sh, self.tr)
        self.ex.load_ref(self.M, ML.CAND)
        for v in ML.LIVE:
            self.copy_version(ML.CAND, v)
        self.ex.region('judge')[1] = 0
        if getattr(self.sh, 'zunit', False):       # the Z units' ROMs and the fuzz stream (host writes, protected)
            from . import reglu_zunit as ZS
            self.ex.region('zentry')[...] = ZS.repair_table()[1]
            for r, v in zip(('zctok', 'zctgt', 'zcsi'), ZS.corpus_roms()):
                self.ex.region(r)[...] = v
            self.ex.region('judge')[2] = self.sh.seed + 131
        self.spec = {n: (shp, lo, hi) for n, shp, lo, hi in state_spec(160, D.V, self.sh.NL)}

    # ------------------------------------------------------------ the judge's (the host's) writes
    def copy_version(self, src, dst):
        """the host's copy of one weight version into another (the judge's path: no program port can do this)."""
        for r in self.lay.versioned:
            reg = self.ex.region(r)
            reg[dst] = reg[src]

    def set_mode(self, mode):
        self.ex.region('judge')[0] = {'idle': 0, 'train': 1, 'answer': 2}[mode]

    def flip(self):
        """adopt: the pointer to the other live slot."""
        self.ex.region('judge')[1] ^= 1

    def new_conversation(self, case, dmode, limit=80):
        """the host's writes before a conversation: the agent's state as compile_graph's initial state with the prompt,
        the logits cleared, the delivery mode."""
        ex = self.ex
        prompt = np.asarray(D.prompt(case), np.int64)
        for n, (shp, lo, hi) in self.spec.items():
            ex.set_regs(**{'a.' + n: 0})
        p = np.zeros(160, np.int64)
        p[:len(prompt)] = prompt
        ex.set_regs(**{'a.p': p, 'a.prompt_length': len(prompt), 'a.budget': limit, 'a.intervention_target': 1},
                    dmode=DMODE[dmode])
        ex.region('alog')[...] = 0
        return prompt

    # ------------------------------------------------------------ running
    def answer_row(self):
        ex = self.ex
        return self.sh.N + ex.reg('a.ctx_owner') * self.sh.T + ex.reg('a.ctx_local')

    def lockstep(self, case, dmode, shipped=None, limit=80, skip=True):
        """one conversation: the unified program from idle, against the shipped program (a PackedNetwork of the same
        delivery mode) at every microtick when given. Returns the conversation's record."""
        from .recurrent_actor import Run
        ex, sh = self.ex, self.sh
        prompt = self.new_conversation(case, dmode, limit)
        self.set_mode('answer')
        assert ex.reg('mode') == 0
        f = ex.tick(skip)                                       # (the idle tick that starts answering)
        assert not any(f.values()), f
        ref = None
        if shipped is not None:
            ref = Run(shipped)
            ref.state['p'][:len(prompt)] = prompt
            ref.state['prompt_length'][:] = len(prompt)
            ref.state['budget'][:] = limit
        NL, T, N = sh.NL, sh.T, sh.N
        Nt = N + self.lay.NA
        ticks, blocks, stopped, secs = 0, 0, False, 0.0
        import hashlib
        lh = hashlib.sha256()
        for _ in range(limit * (NL + 2) + 1):
            pre_owner, pre_local = ex.reg('a.ctx_owner'), ex.reg('a.ctx_local')
            fb = (ex.reg('en.F'), ex.reg('F.l'), ex.reg('F.i'), ex.reg('F.pos'), ex.reg('addr.F.K'), pre_owner,
                  pre_local)
            t0 = time.perf_counter()
            f = ex.tick(skip)
            secs += time.perf_counter() - t0
            ticks += 1
            if any(f.values()) or ex.reg('dom'):
                raise AssertionError(f'{case} {dmode} microtick {ticks}: faults {f} dom {ex.reg("dom")}')
            lh.update(ex.region('alog').tobytes())
            if fb[0]:                                           # a block microtick: the actor's own key block
                blocks += 1
                own_block = (fb[1] * Nt + N + pre_owner * T) * sh.D
                if fb[2] != N + pre_owner * T + pre_local or fb[3] != pre_local or fb[4] != own_block:
                    raise AssertionError(f'{case}: microtick {ticks}: the forward is not on its actor\'s block')
            if ref is not None:
                obs = ref.tick()
                self.compare(ref, obs, case, dmode, ticks, fb)
                stopped = bool(obs['stopped'][0])
            else:
                stopped = bool(ex.reg('a_stopped'))
            if stopped:
                break
        a = {n: ex.reg('a.' + n) for n in ('t', 'o', 'j', 'at', 'regs', 'fault')}
        at = int(a['at'])
        tokens, owners = a['t'][:at].tolist(), a['o'][:at].tolist()
        rec = dict(case=list(case), mode=dmode, microticks=ticks, block_ticks=blocks, tokens=len(tokens),
                   unified_s=round(secs, 3), skip=skip, logits_sha256=lh.hexdigest()[:16],
                   answer=public_answer(tokens, owners), halt=int(a['regs'][list(state_names()).index('halt')]),
                   fault=int(a['fault']), dom=ex.reg('dom'))
        rec['ok'] = (rec['answer'] == D.teacher(tuple(case), dmode)[3] and bool(rec['halt']) and rec['fault'] == 0)
        if ref is not None:
            rec['forbidden_shipped'] = int(ref.forbidden_nonzero)
            assert ref.tokens == tokens and ref.ticks == ticks
        self.set_mode('idle')
        ex.tick(skip)                                           # (back to idle at the token boundary)
        return rec

    def compare(self, ref, obs, case, dmode, tick, fb):
        ex, sh = self.ex, self.sh
        s = ref.state
        bad = []
        for n in self.spec:
            if n in s and not np.array_equal(np.asarray(s[n]).reshape(-1), np.asarray(ex.reg('a.' + n)).reshape(-1)):
                bad.append(n)
        if not np.array_equal(s['logits'].reshape(-1), ex.region('alog')):
            bad.append('logits')
        if obs['block'].sum():
            l = int(np.flatnonzero(obs['block'])[0])
            i = fb[2]
            if not np.array_equal(obs['block_residual'].reshape(-1), ex.region('x')[i, l + 1]):
                bad.append('block_residual')
            addr = int(s['ctx_address'][0])
            for kt, ks, rg in (('KT', 'KS', 'K'), ('VT', 'VS', 'Vv')):
                row = (s[kt][l, addr].astype(np.int64) * s[ks][l, addr].astype(np.int64)[:, None]).reshape(-1)
                if not np.array_equal(row, ex.region(rg)[l, i]):
                    bad.append(rg)
            own = np.flatnonzero((s['o'] == s['ctx_owner'][0]) & (np.arange(len(s['o'])) <= addr))
            P = obs['probabilities'].reshape(sh.H, -1)
            up = ex.region('p')[i, l].reshape(sh.H, sh.T)
            loc = s['j'][own]
            if not (np.array_equal(P[:, own], up[:, loc]) and not np.delete(P, own, axis=1).any()
                    and not np.delete(up, loc, axis=1).any()):
                bad.append('probabilities')
        if obs['finish'][0]:
            i = sh.N + fb[5] * sh.T + fb[6]
            if not np.array_equal(s['xlast'].reshape(-1), ex.region('x')[i, sh.NL]):
                bad.append('xlast')
        if bad:
            raise AssertionError(f'{case} {dmode}: microtick {tick}: {bad}')


def state_names():
    from .region import REGS
    return REGS


def public_answer(tokens, owners, owner=0):
    ids = [t for t, r in zip(tokens, owners) if r == owner]
    try:
        begin = len(ids) - 1 - ids[::-1].index(D.PUBLISH)
        end = ids.index(D.RET, begin)
    except ValueError:
        return []
    return ids[begin + 1:end]


def shipped(mode):
    """the shipped program of a delivery mode (examples/weights/recurrent_reglu, fetched and checked)."""
    from .packed_reglu import PackedNetwork
    from .reglu_weights import ensure
    for d in (Path(__file__).resolve().parents[1] / 'examples/weights/recurrent_reglu',
              SELFIMPROVE / 'examples/weights/recurrent_reglu'):
        try:
            return PackedNetwork.load(ensure(d, modes=[mode]) / f'{mode}.npz')
        except Exception:
            continue
    raise FileNotFoundError(f'the shipped {mode} program')


def recorded():
    """the paper's 13 recorded conversations (tfs/reglu_selfimprove_infer.py's gate list)."""
    from ternary.paths import ROOT
    res = ROOT / 'docs/results/actor_mid_cpu'
    cases = [tuple(v['case']) for v in json.loads((res / 'traces.json').read_text()).values()]
    ood = json.loads((res / 'ood_counterexample.json').read_text())
    cases.append(tuple(ood['case']) if 'case' in ood else ('nested', 0, 16, 0))
    _, tests = D.cases()
    for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings'):
        cases += [tuple(c) for c in tests[fam][:2]]
    out = []
    for c in cases:
        if c not in out:
            out.append(c)
    return out


def inrange():
    _, tests = D.cases()
    return [tuple(c) for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings') for c in tests[fam]]


def sealed():
    """the paper's 60 failing nested tasks (actor_mid_data.cases()'s ood_nested)."""
    return [tuple(c) for c in D.cases()[1]['ood_nested']]
