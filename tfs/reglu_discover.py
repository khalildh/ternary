"""Hypothesis-free mechanism discovery on the recurrent ReGLU toy circuit (docs/reglu_discover.md).

Python, not tern: it drives the lens's ctypes wire-bank executor (tfs/reglu_lens.c), the packed .npz archive and the
provenance sidecar with NumPy, none of which tern can load or call.

Every unit of the screen is defined by rule, not chosen by hand:

  gate units   (component, kind) of the provenance (77 groups, all 5.9M gates) x the phase of the microtick (begin,
               block 1-4, finish): the group's wires take the donor run's values at every tick of that phase.
  state units  every state port (42): the port's entries in the input state take the donor run's values at every
               tick (the carrier's whole trajectory is resampled).

The donor is another held-out task of the same family with a different answer and the same length, so the two runs
have the same microtick schedule. A unit whose wires (or entries) equal the donor's at every patched tick is an exact
no-op and is recorded as effect 0 without a run. Replays are exact; a replay whose state returns to the clean run's
state with no patch left that differs stops there (its outcome is then the clean outcome, exactly).

Effect: the root's answer tokens (kept / the donor's / other / fault) and the logit margin of each answer token at
its deciding forward (the logits register in the input state of the answer's begin tick):
m = L[clean token] - max_{v != clean} L[v];  e = (m_clean - m) / m_clean (min margin over answer tokens).

    python -m tfs.reglu_discover screen     # docs/results/reglu_discover/screen.json
    python -m tfs.reglu_discover confirm    # docs/results/reglu_discover/confirm.json
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import actor_mid_data as D
from . import reglu_lens as RL

RESULTS = RL.ROOT / 'docs' / 'results' / 'reglu_discover'
FAMILIES = ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings')
PHASES = ('begin', 'b1', 'b2', 'b3', 'b4', 'finish')
TPT = 6
E_HIGH = 0.5          # pre-registered: a unit is high-effect if it changes the answer or e >= E_HIGH (aligned)


def name(t):
    from .reglu_lens2 import name as n
    return n(t)


def position_of(tick):
    """The position whose forward microtick `tick` belongs to (begin tick 6p+1 ... finish 6p+6)."""
    return (tick - 1) // TPT


# --------------------------------------------------------------------------------------------- the executor
class Engine:
    """The lens network with array patches (no Python dicts of wires) and the provenance's gate groups."""

    def __init__(self, net=None, prov=None):
        self.net = net or RL.LensNetwork.load()
        self.prov = prov or RL.Provenance()
        net = self.net
        q = net.packed
        self.nf = net.nf
        self.yw = net._yw
        self.lib = RL._library()
        ow = q['ow'].astype(np.int64)
        node = self.prov.wire_node[ow]
        comp = self.prov.node_component[node]
        kind = self.prov.node_kind[node]
        keys = sorted({(self.prov.components[c], str(k)) for c, k in set(zip(comp.tolist(), kind.tolist()))})
        self.groups = keys
        gid = {k: i for i, k in enumerate(keys)}
        code = np.array([gid[(self.prov.components[c], str(k))] for c, k in zip(comp.tolist(), kind.tolist())], np.int32)
        self.gate_wires = ow
        self.gate_group = code
        self.group_wires = [ow[code == i] for i in range(len(keys))]     # sorted (ow is ascending)
        self.ports = list(net.layout)
        self.port_slice = {k: slice(v['start'], v['stop']) for k, v in net.layout.items()}
        self.narrow = [(self.port_slice[k], np.dtype(v['dtype'])) for k, v in net.layout.items()
                       if np.dtype(v['dtype']) != np.int64]
        self._out = None

    def evaluate(self, flat, pw=None, pv=None):
        """One microtick with patches given as a sorted uint32 wire array and int64 values. Returns net.bank."""
        from .packed_reglu import U32, I64
        net, q = self.net, self.net.packed
        flat = np.ascontiguousarray(flat, dtype=np.int64)
        if pw is None:
            pw = np.zeros(0, np.uint32)
            pv = np.zeros(0, np.int64)
        pw = np.ascontiguousarray(pw, np.uint32)
        pv = np.ascontiguousarray(pv, np.int64)
        failed = np.zeros(1, np.int64)
        status = self.lib(net.nw, net.nf, len(q['ow']), len(q['constant_index']), *net.ptrs[:10],
                          flat.ctypes.data_as(I64), len(pw), pw.ctypes.data_as(U32), pv.ctypes.data_as(I64),
                          net.bank.ctypes.data_as(I64), failed.ctypes.data_as(I64))
        if status:
            raise ArithmeticError(f'ReGLU overflow {status} at gate {int(failed[0])}')
        return net.bank

    def next_state(self, bank):
        """The next input state: the state outputs narrowed to their port dtypes (as the packed Run does)."""
        out = bank[self.yw[:self.nf]].copy()
        for sl, dt in self.narrow:
            out[sl] = out[sl].astype(dt).astype(np.int64)
        return out

    def observer(self, bank, name_):
        v = self.net.observer_layout[name_]
        return bank[self.yw[v['start']:v['stop']]]


# ------------------------------------------------------------------------------------------------- clean runs
class Trace:
    """A clean run of one task on the circuit: the input state of every microtick, its phase label, the tokens and
    owners, the root's answer positions and their margins."""

    def __init__(self, eng, case):
        self.case = tuple(case)
        net = eng.net
        run = RL.LensRun(net, trace=True)
        run.run(np.asarray(D.prompt(case), np.int64), net.meta['capacity'])
        self.T = run.ticks
        flats = np.zeros((self.T + 2, eng.nf), np.int64)       # flats[t]: input state of tick t (1-based)
        for t in range(1, self.T + 1):
            flats[t] = run.flat_at(t)
        flats[self.T + 1] = net.flat(run.state)
        if np.abs(flats).max() >= 2 ** 31:
            raise ValueError('state outside int32')
        self.flats = flats.astype(np.int32)
        self.labels = [''] * (self.T + 2)
        for ph in run.phases:
            t = ph['tick']
            self.labels[t] = ('begin' if ph['begin'] else 'finish' if ph['finish'] else
                              f"b{ph['block'].index(1) + 1}" if 1 in ph['block'] else 'idle')
        self.tokens = list(run.tokens)
        self.owners = list(run.owners)
        self.answer = answer_positions(self.tokens, self.owners)
        self.answer_tokens = [self.tokens[a] for a in self.answer]
        self.ti = eng.port_slice['t'].start
        self.li = eng.port_slice['logits']
        self.margins = [margin(self.flat(begin_tick(a))[self.li], self.tokens[a]) for a in self.answer]

    def flat(self, t):
        return self.flats[t].astype(np.int64)


def begin_tick(p):
    return TPT * p + 1


def answer_positions(tokens, owners):
    """The root's answer: its tokens after its last PUBLISH and before the final RET."""
    root = [p for p in range(len(tokens)) if owners[p] == 0]
    pub = max(p for p in root if tokens[p] == D.PUBLISH)
    return [p for p in root if p > pub and tokens[p] != D.RET]


def margin(logits, tok):
    lg = np.asarray(logits, np.int64)
    other = np.delete(lg, tok)
    return int(lg[tok] - other.max())


# ------------------------------------------------------------------------------------------------ interventions
class Pair:
    """A task and its donor (same family, same schedule, different answer), with per-tick, per-gate-group counts of
    the wires whose values differ between the two clean runs, and per-tick differing state entries per port."""

    def __init__(self, eng, own, donor):
        if own.T != donor.T or own.labels != donor.labels:
            raise ValueError('donor schedule differs')
        self.eng, self.own, self.donor = eng, own, donor
        G = len(eng.groups)
        self.gdiff = np.zeros((own.T + 1, G), np.int64)
        for t in range(1, own.T + 1):
            a = eng.evaluate(donor.flat(t))[eng.gate_wires].copy()
            b = eng.evaluate(own.flat(t))[eng.gate_wires]
            d = a != b
            self.gdiff[t] = np.bincount(eng.gate_group[d], minlength=G)
        self.sdiff = {}
        dif = own.flats[1:own.T + 1] != donor.flats[1:own.T + 1]
        for k in eng.ports:
            self.sdiff[k] = np.concatenate([[0], dif[:, eng.port_slice[k]].sum(1)])

    # An intervention is a list of items ('gate', group, ticks), ('state', flat indices, ticks) or ('zero-state',
    # flat indices, ticks): at each of its ticks the item's wires (or input-state entries) are forced to the donor
    # run's values (or 0), whether or not the replay has diverged from the clean run by then.
    def differs_at(self, item, t):
        """Does forcing the item at tick t change anything when the replay is on the clean trajectory?"""
        kind, what, _ = item
        if kind == 'gate':
            return self.gdiff[t, what] > 0
        if kind == 'state':
            return bool(np.any(self.own.flats[t, what] != self.donor.flats[t, what]))
        return bool(np.any(self.own.flats[t, what] != 0))

    def run(self, iv):
        """Exact replay of the clean run with the intervention forced; returns the outcome dict. While the replay's
        state equals the clean run's, ticks whose forcing is a no-op are skipped (exactly: the replay stays clean)."""
        eng, own, donor = self.eng, self.own, self.donor
        at = {}
        for item in iv:
            for t in item[2]:
                at.setdefault(t, []).append(item)
        live = sorted(t for t, items in at.items() if any(self.differs_at(i, t) for i in items))
        if not live:
            return self.outcome(None, ran=0)
        answer_ticks = {begin_tick(a) for a in own.answer}
        logits_at = {}
        ran, t, k = 0, live[0], 0
        flat = own.flat(t)
        on_clean = True
        while t <= own.T:
            while k < len(live) and live[k] < t:
                k += 1
            if on_clean and (k == len(live)):
                flat = None                                              # back on the clean trajectory for good
                break
            if on_clean and live[k] > t:
                t = live[k]                                              # clean until the next live tick
                flat = own.flat(t)
            items = at.get(t, ())
            for kind, what, _ in items:
                if kind == 'state':
                    flat[what] = donor.flats[t, what]
                elif kind == 'zero-state':
                    flat[what] = 0
            gates = [what for kind, what, _ in items if kind == 'gate']
            if gates:
                dbank = eng.evaluate(donor.flat(t))
                pw = np.sort(np.concatenate([eng.group_wires[g] for g in gates]))
                pv = dbank[pw].copy()
                bank = eng.evaluate(flat, pw, pv)
            else:
                bank = eng.evaluate(flat)
            ran += 1
            flat = eng.next_state(bank)
            t += 1
            if t in answer_ticks:
                logits_at[t] = flat[own.li].copy()
            on_clean = bool(np.array_equal(flat, own.flats[t]))
        for tt in answer_ticks:                                          # answer ticks the replay did not change
            logits_at.setdefault(tt, own.flats[tt, own.li].astype(np.int64))
        if flat is None or on_clean:
            flat = own.flat(own.T + 1)
        return self.outcome((flat, logits_at), ran=ran)

    def outcome(self, res, ran=0, converged=None):
        own, donor = self.own, self.donor
        if res is None:
            return dict(category='kept', answer=[name(x) for x in own.answer_tokens], e=0.0, aligned=True,
                        margins=own.margins, ran=ran, exact_noop=True, converged=converged)
        flat, logits_at = res
        eng = self.eng
        t = flat[eng.port_slice['t']]
        at = int(flat[eng.port_slice['at']][0])
        fault = int(flat[eng.port_slice['fault']][0])
        o = flat[eng.port_slice['o']]
        got = [int(t[a]) for a in own.answer]
        prefix_ok = (at > max(own.answer) and all(int(t[p]) == own.tokens[p] for p in range(min(own.answer)))
                     and all(int(o[p]) == own.owners[p] for p in range(max(own.answer) + 1)))
        if fault:
            cat = 'fault'
        elif at <= max(own.answer):
            cat = 'truncated'
        elif got == own.answer_tokens:
            cat = 'kept'
        elif got == donor.answer_tokens:
            cat = 'donor'
        else:
            cat = 'other'
        ms = [margin(logits_at[begin_tick(a)], own.tokens[a]) if logits_at[begin_tick(a)] is not None else None
              for a in own.answer]
        m0 = min(own.margins)
        e = None if any(m is None for m in ms) or not prefix_ok else (m0 - min(ms)) / m0
        return dict(category=cat, answer=[name(x) for x in got], e=e, aligned=bool(prefix_ok), margins=ms, ran=ran,
                    exact_noop=False, converged=converged)


def high(out):
    """The pre-registered high-effect criterion."""
    return out['category'] != 'kept' or (out['e'] is not None and out['e'] >= E_HIGH)


def score(out):
    """Ranking key: a changed answer first, then the margin effect."""
    changed = out['category'] != 'kept'
    return (1 if changed else 0, out['e'] if out['e'] is not None else (9.0 if changed else 0.0))


# ---------------------------------------------------------------------------------------------------- task sets
def held_out():
    return D.cases()[1]


def task_split(seed=20261112):
    """Pre-registered: per family, the held-out tasks are split by their operands (every field but the book): the
    distinct operand tuples in order of first appearance, even rank SCREEN, odd rank CONFIRM (so no operand tuple is
    in both halves). From each half one task and its donor are drawn with a fixed seed; the donor is the next task of
    the same half (cyclically) that passes `differs` (other book and other sums)."""
    tests = held_out()
    rng = np.random.default_rng(seed)
    out = {'screen': {}, 'confirm': {}}
    for fam in FAMILIES:
        cs = [tuple(c) for c in tests[fam]]
        keys = list(dict.fromkeys(operands(c) for c in cs))
        for half, par in (('screen', 0), ('confirm', 1)):
            pool = [c for c in cs if keys.index(operands(c)) % 2 == par]
            i = int(rng.integers(len(pool)))
            own = pool[i]
            donor = None
            for j in range(1, len(pool)):
                d = pool[(i + j) % len(pool)]
                if differs(own, d):
                    donor = d
                    break
            out[half][fam] = dict(own=list(own), donor=list(donor), pool=[list(c) for c in pool])
    return out


def operands(c):
    """The split key: the first operand pair (a, b); for a chain also its third operand."""
    return tuple(c[1:3]) + (tuple(c[4:]) if c[0] == 'chain' else ())


def differs(a, b):
    """Donor rule: different operands and different book (chain: book and every operand)."""
    if a[3] == b[3]:
        return False
    if a[0] == 'chain':
        return a[1] != b[1] and a[2] != b[2] and a[4] != b[4] and a[1] + a[2] != b[1] + b[2]
    if a[0] == 'siblings':
        return a[1] + a[2] != b[1] + b[2] and a[4] + a[5] != b[4] + b[5]
    return a[1] + a[2] != b[1] + b[2]


# ------------------------------------------------------------------------------------------------- unit sets
def gate_units(eng, trace):
    """(name, intervention) for every gate group x phase."""
    out = []
    for g, (comp, kind) in enumerate(eng.groups):
        for ph in PHASES:
            ticks = [t for t in range(1, trace.T + 1) if trace.labels[t] == ph]
            out.append((f'gate:{comp}:{kind}@{ph}', [('gate', g, ticks)]))
    return out


def state_units(eng, trace):
    out = []
    ticks = list(range(1, trace.T + 1))
    for k in eng.ports:
        sl = eng.port_slice[k]
        out.append((f'state:{k}', [('state', np.arange(sl.start, sl.stop), ticks)]))
    return out


def restrict(iv, positions):
    """The intervention restricted to the ticks of the given positions' forwards."""
    ps = set(positions)
    out = []
    for kind, what, ticks in iv:
        tt = [t for t in ticks if position_of(t) in ps]
        if tt:
            out.append((kind, what, tt))
    return out


def live(pair, iv):
    return any(pair.differs_at(i, t) for i in iv for t in i[2])


POSITION_PORTS = ('p', 't', 'o', 'j', 'c', 'ctx_k')       # state ports indexed by position
CACHE_PORTS = ('KT', 'KS', 'VT', 'VS')                     # indexed by (layer, position, ...)


def atoms(pair, unit_name, iv):
    """The pre-registered refinement of a unit into atoms [(label, intervention)], live ones only:
    a gate unit by position (the ticks of one position's forward); a position-indexed state port by entry position;
    a cache port by (block, position); any other state port by position window (its ticks at one position)."""
    eng = pair.eng
    out = []
    if unit_name.startswith('state:') and unit_name[6:] in POSITION_PORTS + CACHE_PORTS:
        port = unit_name[6:]
        _, _, ticks = iv[0]
        idx = eng.net.port_index(port)
        if port in POSITION_PORTS:
            for p in range(idx.shape[0]):
                out.append((f'{unit_name}[{p}]', [('state', idx[p].ravel(), ticks)]))
        else:
            for l in range(idx.shape[0]):
                for p in range(idx.shape[1]):
                    out.append((f'{unit_name}[block{l + 1},{p}]', [('state', idx[l, p].ravel(), ticks)]))
    else:
        ps = sorted({position_of(t) for item in iv for t in item[2]})
        for p in ps:
            out.append((f'{unit_name}@pos{p}', restrict(iv, [p])))
    return [(n, a) for n, a in out if live(pair, a)]


def union(ivs):
    return [item for iv in ivs for item in iv]


def localize(pair, ats, budget=64, log=None):
    """Adaptive bisection over atoms. Returns minimal atom sets whose joint intervention is high-effect: single atoms,
    or a set that is high-effect while neither half is (a joint dependency). Stops after `budget` runs (reported)."""
    runs = [0]

    def go(group):
        if runs[0] >= budget:
            return [dict(atoms=[n for n, _ in group], outcome=None, joint=None, truncated=True)]
        out = pair.run(union(a for _, a in group))
        runs[0] += 1
        if log is not None:
            log.append(dict(atoms=[n for n, _ in group], category=out['category'], e=out['e']))
        if not high(out):
            return []
        if len(group) == 1:
            return [dict(atoms=[group[0][0]], outcome=out, joint=False)]
        h = len(group) // 2
        a, b = go(group[:h]), go(group[h:])
        if not a and not b:
            return [dict(atoms=[n for n, _ in group], outcome=out, joint=True)]
        return a + b
    found = go(list(ats)) if ats else []
    return found, runs[0]


def ddmin(pair, ats, budget=150):
    """Delta debugging (Zeller) over atoms whose union is high-effect: a 1-minimal subset (removing any one atom makes
    it not high-effect), within `budget` runs. Returns (subset labels, runs, complete)."""
    runs = [0]

    def test(group):
        runs[0] += 1
        return high(pair.run(union(a for _, a in group)))
    cur, n = list(ats), 2
    while len(cur) >= 2 and runs[0] < budget:
        size = max(1, len(cur) // n)
        chunks = [cur[i:i + size] for i in range(0, len(cur), size)]
        done = False
        for c in chunks:
            if runs[0] >= budget:
                break
            if test(c):
                cur, n, done = c, 2, True
                break
        if not done:
            for c in chunks:
                if runs[0] >= budget:
                    break
                rest = [a for a in cur if a not in c]
                if rest and test(rest):
                    cur, n, done = rest, max(n - 1, 2), True
                    break
        if not done:
            if n >= len(cur):
                break
            n = min(len(cur), 2 * n)
    complete = runs[0] < budget
    return [a for a, _ in cur], runs[0], complete


# ------------------------------------------------------------------------------------------- roles and the story
def position_kinds(eng, case):
    """prompt / copy / learned per position (as tfs/reglu_lens2.Conversation: a forced or skill-forced token is a
    compiled copy)."""
    run = RL.fresh(eng.net, D.prompt(case))
    plen = int(run.state['prompt_length'][0])
    forced = {r['at']: r['forced'] or r['skill_forced'] for r in run.records}
    return ['prompt' if p < plen else 'copy' if forced.get(p) else 'learned' for p in range(len(run.tokens))]


def is_num(t):
    return D.NUM <= t < D.LABEL


def is_answer(t):
    return t >= D.LABEL or t == D.UNKNOWN


def roles(trace, kinds):
    """Per position: its source roles (what its own token is) and its writer role (what its forward chooses)."""
    toks, out = trace.tokens, []
    for p, t in enumerate(toks):
        src = ('number' if is_num(t) else 'answer' if is_answer(t) else 'book' if t in (D.BOOK_A, D.BOOK_B, D.BOOK_RAW)
               else 'plus' if t == D.PLUS else 'struct')
        w = None
        if p + 1 < len(toks) and kinds[p + 1] == 'learned':
            n = toks[p + 1]
            w = ('number' if is_num(n) else 'answer' if is_answer(n) else 'book' if n in (D.BOOK_A, D.BOOK_B, D.BOOK_RAW)
                 else 'struct')
        out.append(dict(pos=p, token=name(t), owner=int(trace.owners[p]), kind=kinds[p], source=src, writes=w,
                        leaf_actor=_leaf_actor(trace, p), answer=p in trace.answer))
    return out


def _leaf_actor(trace, p):
    """Is position p in an actor whose prompt is a direct leaf (BOS BOOK a + b =), where the skill runs?"""
    o = trace.owners[p]
    first = next(i for i, x in enumerate(trace.owners) if x == o)
    toks = trace.tokens
    return toks[first] == D.BOS and first + 5 < len(toks) and toks[first + 5] == D.EQ


SKILL = ('skill.', 'state.ctx_skill', 'state.ctx_tail', 'state.pending', 'state.intervention')
COMPILED_COPY = ('clock.', 'actor.', 'state.t', 'state.o', 'state.j', 'state.c', 'state.ctx_', 'state.at',
                 'state.regs', 'state.p', 'phase')
READOUT = ('final.norm', 'unembed', 'state.logits', 'clock.decision', 'state.ctx_argmax')


def known(component, phase, r):
    """The known story (docs/reglu_lens.md sections 4, 6-8; the paper's 'Looking inside ticks'), as a rule table over
    (component, phase, the role of the position). Returns the mechanism's name or None (unexplained)."""
    src, w, kind = r['source'], r['writes'], r['kind']
    b = {'begin': 0, 'b1': 1, 'b2': 2, 'b3': 3, 'b4': 4, 'finish': 5}.get(phase, -1)
    if component.startswith(SKILL) or component == 'skill.inject':
        if r['leaf_actor']:
            return 'sum path (the skill)'
    if kind == 'copy' and (component.startswith(COMPILED_COPY) or phase == 'begin'):
        return 'compiled copy'
    if phase == 'begin' and (component.startswith(READOUT) or component.startswith(('embed', 'state.ctx_token',
                                                                                     'state.x', 'state.tlast'))):
        return 'decoding (argmax, embedding)'
    if w is not None and phase == 'finish' and component.startswith(READOUT + ('state.x', 'state.xlast')):
        return 'decoding (readout)'
    if src == 'number' and r['leaf_actor'] and kind != 'learned':
        # a leaf's operands reach the label through token memory and the skill; their cache rows are not needed
        # (reglu_lens.md sections 6-7)
        if phase == 'begin' and not component.startswith(('embed', 'attn.', 'ffn.', 'kv.', 'weights.')):
            return 'sum path (operand token -> skill)'
        return None
    if src == 'number' and 0 <= b <= 2:
        return 'number code (blocks 1-2 at the operand)'
    if w == 'number' and b >= 2:
        return 'operand read (block 2 at the writer, readout)'
    if src in ('book', 'plus') and 0 <= b <= 4:
        return 'book path (BOOK / + rows)'
    if w == 'answer' and r['leaf_actor'] and b >= 3:
        return 'book x sum (blocks 3-4 at PUBLISH)'
    if w == 'answer' and not r['leaf_actor'] and b >= 1:
        return 'answer up-path (block 1 reads the result row)'
    if src == 'answer' and kind == 'copy' and b <= 1:
        return 'answer up-path (the copied result row)'
    if w == 'book' and b >= 1:
        return 'book written into a question (behaviour known, mechanism not traced)'
    if component.startswith(('state.t', 'state.p')) and kind == 'prompt':
        return 'prompt input'
    return None


def known_state(port, index, r):
    """The known story for a state carrier entry (index: position, or (block, position) for a cache)."""
    if port in ('p',) and r['kind'] == 'prompt':
        return 'prompt input'
    if port == 't':
        if r.get('answer'):
            return 'the measured answer slot itself'
        if r['kind'] == 'prompt':
            return 'prompt input (token memory read by compiled copies / the skill)'
        if r['leaf_actor'] and r['source'] in ('number', 'book', 'plus', 'struct'):
            return 'sum path (the skill reads token memory)'
        return 'compiled copy (token memory)'
    if port in CACHE_PORTS:
        blk = index[0] + 1
        if r['source'] == 'number' and blk == 2:
            return 'number code (block-2 row of an operand)'
        if r['source'] in ('book', 'plus') and blk == 4:
            return 'book path (block-4 row of BOOK / +)'
        if r['source'] == 'answer' and r['kind'] == 'copy' and blk == 1:
            return 'answer up-path (block-1 row of the copied result)'
        return None
    return None



def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def write(name_, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name_
    p.write_text(json.dumps(_jsonable(obj), indent=1) + '\n')
    return p


# --------------------------------------------------------------------------------------------- classification
def classify_atom(label, rs):
    """(mechanism or None, detail) for an atom label of `atoms`."""
    if label.startswith('gate:'):
        unit, pos = label.rsplit('@pos', 1)
        comp, _, ph = unit[5:].rpartition('@')
        comp = comp.rsplit(':', 1)[0]
        return known(comp, ph, rs[int(pos)]), dict(component=comp, phase=ph, role=rs[int(pos)])
    port = label[6:].split('[')[0].split('@')[0]
    if '[' in label and port in CACHE_PORTS:
        blk, p = label.split('[')[1].rstrip(']').split(',')
        l, p = int(blk[5:]) - 1, int(p)
        return known_state(port, (l, p), rs[p]), dict(port=port, block=l + 1, role=rs[p])
    if '[' in label:
        p = int(label.split('[')[1].rstrip(']'))
        r = rs[p] if p < len(rs) else None
        return (known_state(port, p, r) if r else None), dict(port=port, role=r)
    p = int(label.rsplit('@pos', 1)[1])
    hits = [known('state.' + port, ph, rs[p]) for ph in ('b1', 'b2', 'b3', 'b4', 'finish', 'begin')]
    return next((h for h in hits if h), None), dict(port=port, role=rs[p])


def classify_site(site, rs):
    parts = [classify_atom(a, rs) for a in site['atoms']]
    mech = [m for m, _ in parts]
    return dict(explained=all(m is not None for m in mech), mechanisms=mech, details=[d for _, d in parts])


# ---------------------------------------------------------------------------------------------- static boundary
def runtime_inputs(eng):
    """Static, exhaustive: every edge into a learned or model gate from a compiled gate (by component) or from a
    state input (by port). These are all the channels through which the runtime can influence learned computation
    within a microtick."""
    net, prov = eng.net, eng.prov
    q = net.packed
    ow = q['ow'].astype(np.int64)
    kind = prov.node_kind
    comp = prov.node_component.astype(np.int64)
    fw = q['fw'].astype(np.int64)
    port_of = np.full(net.nw, -1, np.int64)
    port_names = list(net.layout)
    for i, k in enumerate(port_names):
        port_of[fw[eng.port_slice[k]]] = i
    K = len(prov.components)
    P = len(port_names)
    kcode = {'learned': 0, 'model': 1, 'compiled': 2}
    nkind = np.array([kcode[str(k)] for k in kind], np.int64)
    out = {}
    for side in ('l', 'g'):
        ptr = q[side + 'p'].astype(np.int64)
        idx = q[side + 'i'].astype(np.int64)
        rnode = np.repeat(prov.wire_node[ow], np.diff(ptr))
        reader = comp[rnode] * 3 + nkind[rnode]
        reader_ok = nkind[rnode] < 2
        snode = prov.wire_node[idx]
        comp_src = (snode >= 0) & (nkind[np.maximum(snode, 0)] == 2) & reader_ok
        state_src = (snode == -1) & (port_of[idx] >= 0) & reader_ok
        for mask, src, label in ((comp_src, comp[np.maximum(snode, 0)], lambda s: prov.components[s]),
                                 (state_src, port_of[idx], lambda s: 'state.' + port_names[s])):
            if not mask.any():
                continue
            keys, n = np.unique(src[mask] * (3 * K) + reader[mask], return_counts=True)
            for k_, n_ in zip(keys.tolist(), n.tolist()):
                s, r = divmod(k_, 3 * K)
                key = f"{label(s)} -> {prov.components[r // 3]}:{('learned', 'model')[r % 3]}"
                out[key] = out.get(key, 0) + n_
    del P
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------------------- the screen
LOCALIZE_UNITS = 40       # pre-registered caps (docs/reglu_discover.md section 1)
LOCALIZE_RUNS = 64
PAIR_K = 8
DDMIN_RUNS = 150


def unit_list(eng, trace):
    return gate_units(eng, trace) + state_units(eng, trace)


def screen_pair(fam, own_case, donor_case, log=print, eng=None, cap_units=None, checkpoint=None):
    """The full screen of one (task, donor) pair: every unit; the ranking; localization of the high-effect units;
    pairs among the strongest sub-threshold units; the joint complement of all sub-threshold units (and ddmin if it
    is high-effect); classification of every localized site against the known story."""
    eng = eng or Engine()
    t0 = time.time()
    own, donor = Trace(eng, own_case), Trace(eng, donor_case)
    pair = Pair(eng, own, donor)
    kinds = position_kinds(eng, own_case)
    rs = roles(own, kinds)
    units = unit_list(eng, own)
    if cap_units:
        units = units[:cap_units]
    res = {}
    for i, (n, iv) in enumerate(units):
        res[n] = pair.run(iv)
        if i % 50 == 0:
            log(f'{fam}: unit {i}/{len(units)} {time.time() - t0:.0f}s')
    ivs = dict(units)
    ranked = sorted(res, key=lambda n: score(res[n]), reverse=True)
    hi = [n for n in ranked if high(res[n])]
    sub = [n for n in ranked if not high(res[n]) and not res[n]['exact_noop']]
    if checkpoint:
        write(checkpoint, dict(family=fam, own=list(own_case), donor=list(donor_case), results=res, ranking=ranked,
                               high=hi, partial=True))
    sites = {}
    # Deviation from the protocol (docs/reglu_discover.md section 2): gate groups that carry a whole state port
    # from tick to tick (the cache-write and cache-read muxes, the state.* muxes) are not localized by position: forcing
    # them at one tick replaces every row of the port, so a position atom is not a site. Their content is localized
    # by the state units' (block, position) and entry atoms instead.
    carriers = [n for n in hi if is_carrier(n)]
    for n in [n for n in hi if not is_carrier(n)][:LOCALIZE_UNITS]:
        ats = atoms(pair, n, ivs[n])
        found, runs = localize(pair, ats, budget=LOCALIZE_RUNS)
        for s in found:
            if s.get('outcome') is not None:
                s.update(classify_site(s, rs))
        sites[n] = dict(atoms=len(ats), runs=runs, sites=found)
        log(f'{fam}: localized {n}: {len(found)} sites, {runs} runs, {time.time() - t0:.0f}s')
    top = sub[:PAIR_K]
    pairs = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            o = pair.run(ivs[top[i]] + ivs[top[j]])
            pairs.append(dict(units=[top[i], top[j]], outcome=o, high=high(o)))
    log(f'{fam}: pairs done {time.time() - t0:.0f}s')
    comp = pair.run(union(ivs[n] for n in sub))
    joint = dict(units=len(sub), outcome=comp, high=high(comp))
    if high(comp):
        mins, runs, complete = ddmin(pair, [(n, ivs[n]) for n in sub], budget=DDMIN_RUNS)
        joint.update(minimal=mins, ddmin_runs=runs, ddmin_complete=complete,
                     minimal_outcome=pair.run(union(ivs[n] for n in mins)),
                     minimal_singles={n: res[n] for n in mins})
    log(f'{fam}: joint done {time.time() - t0:.0f}s')
    return dict(family=fam, own=list(own_case), donor=list(donor_case), ticks=own.T, tokens=[name(t) for t in own.tokens],
                owners=own.owners, kinds=kinds, roles=rs, answer=[name(t) for t in own.answer_tokens],
                donor_answer=[name(t) for t in donor.answer_tokens], margin=own.margins, donor_margin=donor.margins,
                units=len(units), live_units=sum(not r['exact_noop'] for r in res.values()), results=res,
                ranking=ranked, high=hi, carriers_not_localized=carriers, localized=sites, pairs=pairs, joint=joint,
                seconds=time.time() - t0)


def is_carrier(unit):
    """A gate unit whose group is a whole-port state mux (see screen_pair)."""
    return unit.startswith(('gate:cache.write.', 'gate:cache.read.', 'gate:state.'))


def _worker(args):
    fam, own, donor, half, logpath = args
    import os
    os.nice(10)

    def log(msg):
        with open(logpath, 'a') as f:
            f.write(msg + '\n')
    out = screen_pair(fam, own, donor, log=log, checkpoint=f'{half}_{fam}.partial.json')
    write(f'{half}_{fam}.json', out)
    return fam


def run_half(half, families=FAMILIES, workers=2):
    import multiprocessing as mp
    split = task_split()
    logdir = RL.ROOT / 'build' / 'reglu_discover'
    logdir.mkdir(parents=True, exist_ok=True)
    order = {'deep': 0, 'siblings': 1, 'nested': 2, 'chain': 3, 'delegate': 4, 'leaf': 5}
    jobs = sorted([(f, split[half][f]['own'], split[half][f]['donor'], half, str(logdir / f'{half}.log'))
                   for f in families], key=lambda j: order[j[0]])
    with mp.get_context('spawn').Pool(workers) as pool:
        for fam in pool.imap_unordered(_worker, jobs):
            print('done', fam, flush=True)


def sums(case):
    """The sums behind each answer token of a task (deep: none, its answer is UNKNOWN)."""
    k, a, b, book, *rest = case
    if k == 'deep':
        return []
    if k == 'chain':
        return [a + b + rest[0]]
    if k == 'siblings':
        return [a + b, rest[0] + rest[1]]
    return [a + b]


def reading(answer, own, donor):
    """What a changed answer took from the donor: per answer token, 'sum' and / or 'book' (or 'neither' / '?')."""
    out = []
    so, sd = sums(own), sums(donor)
    for i, tok in enumerate(answer):
        if not tok.startswith('label') or i >= len(so):
            out.append('?')
            continue
        lab = int(tok[5:])
        cand = [(s, b) for b in (0, 1) for s in range(31) if int(D.BOOKS[b, s]) == lab]
        tags = []
        for s, b in cand:
            ss = 'own' if s == so[i] else 'donor' if s == sd[i] else 'new'
            bb = 'own' if b == own[3] else 'donor'
            tags.append(f'sum:{ss},book:{bb}')
        out.append('|'.join(tags))
    return out


def summarize(half='screen', families=FAMILIES):
    """The pre-registered checks (a)-(e) over the per-family JSONs of one half."""
    data = {}
    for f in families:
        p = RESULTS / f'{half}_{f}.json'
        if p.exists():
            data[f] = json.loads(p.read_text())
    fam_rows, unexplained, joints, flips = {}, [], [], []
    unit_high = {}
    for f, d in data.items():
        res = d['results']
        cats = {}
        for n in d['high']:
            cats[res[n]['category']] = cats.get(res[n]['category'], 0) + 1
            unit_high.setdefault(n, []).append(f)
        n_sites = n_expl = 0
        mech = {}
        for n, loc in d['localized'].items():
            for s in loc['sites']:
                if s.get('truncated'):
                    unexplained.append(dict(family=f, unit=n, atoms=s['atoms'], reason='bisection truncated'))
                    continue
                n_sites += 1
                if s['joint']:
                    joints.append(dict(family=f, unit=n, atoms=s['atoms'], explained=s['explained'],
                                       outcome=s['outcome']))
                if s['explained']:
                    n_expl += 1
                    for m in s['mechanisms']:
                        mech[m] = mech.get(m, 0) + 1
                else:
                    unexplained.append(dict(family=f, unit=n, atoms=s['atoms'], mechanisms=s['mechanisms'],
                                            roles=[x.get('role') for x in s['details']], outcome=s['outcome']))
        for n, r in res.items():
            if r['e'] is not None and r['e'] <= -0.25:
                flips.append(dict(family=f, unit=n, e=r['e']))
        fam_rows[f] = dict(task=d['own'], donor=d['donor'], answer=d['answer'], donor_answer=d['donor_answer'],
                           margin=d['margin'], units=d['units'], live=d['live_units'], high=len(d['high']),
                           high_categories=cats, localized_units=len(d['localized']),
                           not_localized=max(0, len(d['high']) - len(d['localized'])), sites=n_sites,
                           explained_sites=n_expl, mechanisms=mech,
                           high_pairs=[p['units'] for p in d['pairs'] if p['high']],
                           joint_complement=dict(units=d['joint']['units'], category=d['joint']['outcome']['category'],
                                                 e=d['joint']['outcome']['e'], high=d['joint']['high'],
                                                 minimal=d['joint'].get('minimal')),
                           top=[dict(unit=n, category=res[n]['category'], e=res[n]['e']) for n in d['ranking'][:15]],
                           high_units=[dict(unit=n, category=res[n]['category'], answer=res[n]['answer'],
                                            reading=reading(res[n]['answer'], d['own'], d['donor']))
                                       for n in d['high']],
                           seconds=round(d['seconds']))
    flip_units = [x for x in flips if any(f != x['family'] for f in unit_high.get(x['unit'], []))]
    cross = {n: fs for n, fs in unit_high.items() if len(fs) >= 4}
    return dict(half=half, families=fam_rows, unexplained=unexplained, joint_sets=joints,
                negative_effects=flips, sign_flips=flip_units, cross_family=cross)


# ----------------------------------------------------------------------------------------------- CONFIRM tests
def cache_rows(eng, positions, blocks, parts=('K', 'V'), ticks=None):
    """A state intervention: the K and / or V cache rows (levels and scales) of `blocks` at `positions`."""
    idx = eng.net.port_index
    ii = [idx(k + s)[l, p].ravel() for p in positions for l in blocks for k in parts for s in ('T', 'S')]
    return [('state', np.concatenate(ii), ticks)]


def test_h1(pair, case_own, case_donor):
    """H1 (docs/reglu_discover.md section 4): the root's last DONE before its final PUBLISH, block-2 row."""
    own, eng = pair.own, pair.eng
    T = list(range(1, own.T + 1))
    root = [p for p in range(len(own.tokens)) if own.owners[p] == 0]
    pub = max(p for p in root if own.tokens[p] == D.PUBLISH)
    done = max(p for p in root if own.tokens[p] == D.DONE and p < pub)
    label = done - 1
    out = dict(done=done, label=label, label_token=name(own.tokens[label]), rows={})
    for l in range(4):
        out['rows'][f'DONE block{l + 1}'] = pair.run(cache_rows(eng, [done], [l], ticks=T))
    out['rows']['label block1'] = pair.run(cache_rows(eng, [label], [0], ticks=T))
    for parts in (('K',), ('V',)):
        out['rows'][f'DONE block2 {parts[0]} only'] = pair.run(cache_rows(eng, [done], [1], parts, ticks=T))
    r = out['rows']
    e2 = r['DONE block2']['e']
    out['prediction'] = dict(
        i=r['DONE block2']['category'] == 'kept' and e2 is not None and e2 >= 0.25,
        ii=all(r[f'DONE block{l}']['e'] is not None and abs(r[f'DONE block{l}']['e']) < 0.05 for l in (1, 3, 4)),
        iii=(r['label block1']['category'] != 'kept') if case_own[0] != 'deep' else None)
    return out


def test_h3(pair, case_own, case_donor):
    """H3: block-4 rows of every BOOK / + position: K alone, V alone, K + V."""
    own, eng = pair.own, pair.eng
    T = list(range(1, own.T + 1))
    ps = [p for p, t in enumerate(own.tokens) if t in (D.BOOK_A, D.BOOK_B, D.BOOK_RAW, D.PLUS)]
    out = dict(positions=ps, rows={})
    for parts in (('K',), ('V',), ('K', 'V')):
        o = pair.run(cache_rows(eng, ps, [3], parts, ticks=T))
        o['reading'] = reading(o['answer'], case_own, case_donor)
        out['rows']['+'.join(parts)] = o
    r = out['rows']
    kv = r['K+V']['reading']
    out['prediction'] = dict(
        k_kept=r['K']['category'] == 'kept', v_kept=r['V']['category'] == 'kept',
        kv_book=r['K+V']['category'] != 'kept' and all('sum:own,book:donor' in x for x in kv))
    return out


def test_h4(pair, case_own, case_donor):
    """H4: in a siblings root, the block-1 and block-2 rows of each copied result label (the second one is predicted
    to decide the second answer token at block 2)."""
    own, eng = pair.own, pair.eng
    T = list(range(1, own.T + 1))
    root = [p for p in range(len(own.tokens)) if own.owners[p] == 0]
    labels = [p for p in root if own.tokens[p] >= D.LABEL and p - 1 >= 0 and own.tokens[p - 1] == D.RESULT]
    out = dict(labels=labels, rows={})
    for i, p in enumerate(labels):
        for l in (0, 1):
            o = pair.run(cache_rows(eng, [p], [l], ticks=T))
            o['reading'] = reading(o['answer'], case_own, case_donor)
            out['rows'][f'result{i + 1} C[{p}] block{l + 1}'] = o
    r = out['rows'][f'result2 C[{labels[1]}] block2']
    out['prediction'] = dict(second_changed=r['answer'][1] != name(own.answer_tokens[1]),
                             first_kept=r['answer'][0] == name(own.answer_tokens[0]))
    return out


def test_h5(pair, case_own, case_donor):
    """H5: inside the last leaf actor, ddmin over its positions for three gate groups at one phase each."""
    own, eng = pair.own, pair.eng
    g = {k: i for i, k in enumerate(eng.groups)}
    leaf = [p for p in range(len(own.tokens)) if own.owners[p] == max(own.owners)]
    out = dict(leaf_positions=leaf, units={})
    for comp, kind, blk in (('attn.softmax', 'model', 'b1'), ('attn.qkv', 'learned', 'b4'), ('kv.quant.K', 'model', 'b4')):
        gi = g[(comp, kind)]
        ticks = [t for t in range(1, own.T + 1) if own.labels[t] == blk]
        ats = [(f'{comp}@{blk}@pos{p}', restrict([('gate', gi, ticks)], [p])) for p in leaf]
        ats = [a for a in ats if live(pair, a[1])]
        full = pair.run(union(a for _, a in ats))
        row = dict(full=full)
        if high(full):
            mins, runs, ok = ddmin(pair, ats)
            o = pair.run(union(a for n, a in ats if n in mins))
            o['reading'] = reading(o['answer'], case_own, case_donor)
            singles = {n: pair.run(a) for n, a in ats if n in mins}
            row.update(minimal=mins, outcome=o, singles=singles, runs=runs, complete=ok,
                       prediction=len(mins) >= 2 and all(not high(v) for v in singles.values())
                       and o['category'] != 'kept' and all('sum:own,book:donor' in x for x in o['reading']))
        out['units'][f'{comp}@{blk}'] = row
    return out


def same_answer_control(families=('delegate', 'nested', 'chain', 'siblings'), log=print):
    """Exploratory control for H1: the CONFIRM task against held-out donors with the same answer (same sums and book,
    other operands). If DONE's block-2 row carries the result, forcing it from such a donor should do nothing."""
    eng = Engine()
    split = task_split()
    out = {}
    for fam in families:
        oc = tuple(split['confirm'][fam]['own'])
        own = Trace(eng, oc)
        cands = [tuple(c) for c in held_out()[fam] if tuple(c) != oc and c[3] == oc[3] and sums(tuple(c)) == sums(oc)]
        row = dict(own=oc, same_answer_donors=cands, runs={})
        for dc in cands[:2]:
            donor = Trace(eng, dc)
            if donor.answer_tokens != own.answer_tokens or donor.T != own.T:
                continue
            rh = test_h1(Pair(eng, own, donor), oc, dc)
            row['runs'][str(dc)] = {k: dict(category=v['category'], e=v['e']) for k, v in rh['rows'].items()}
            log(f'{fam} {dc} ' + str({k: v['e'] for k, v in row['runs'][str(dc)].items()}))
        out[fam] = row
    write('confirm_h1_same_answer.json', out)
    return out


def confirm(families=FAMILIES, half='confirm', log=print, tests=('H1', 'H3')):
    eng = Engine()
    split = task_split()
    out = {}
    for fam in families:
        s = split[half][fam]
        own, donor = Trace(eng, s['own']), Trace(eng, s['donor'])
        pair = Pair(eng, own, donor)
        row = dict(own=s['own'], donor=s['donor'], answer=[name(t) for t in own.answer_tokens],
                   donor_answer=[name(t) for t in donor.answer_tokens], margin=own.margins)
        if 'H1' in tests and fam != 'leaf':
            row['H1'] = test_h1(pair, s['own'], s['donor'])
            log(f"{fam} H1 {row['H1']['prediction']}")
        if 'H3' in tests and fam != 'deep':
            row['H3'] = test_h3(pair, s['own'], s['donor'])
            log(f"{fam} H3 {row['H3']['prediction']}")
        if 'H4' in tests and fam == 'siblings':
            row['H4'] = test_h4(pair, s['own'], s['donor'])
            log(f"{fam} H4 {row['H4']['prediction']}")
        if 'H5' in tests and fam == 'chain':
            row['H5'] = test_h5(pair, s['own'], s['donor'])
            log(f"{fam} H5 " + str({k: v.get('prediction') for k, v in row['H5']['units'].items()}))
        out[fam] = row
        tag ='' if tuple(tests) == ('H1', 'H3') else '_' + '_'.join(tests)
        write(f'{half}_hypotheses{tag}.json', out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['split', 'boundary', 'screen', 'confirm-screen', 'summary', 'confirm',
                                     'same-answer'])
    ap.add_argument('--half', default='screen')
    ap.add_argument('--families', default=','.join(FAMILIES))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--tests', default='H1,H3')
    a = ap.parse_args(argv)
    fams = a.families.split(',')
    if a.what == 'split':
        s = task_split()
        print(json.dumps({h: {f: dict(own=v['own'], donor=v['donor']) for f, v in s[h].items()} for h in s}, indent=1))
    elif a.what == 'boundary':
        print(write('runtime_inputs.json', runtime_inputs(Engine())))
    elif a.what == 'screen':
        run_half('screen', fams, a.workers)
    elif a.what == 'confirm-screen':
        run_half('confirm', fams, a.workers)
    elif a.what == 'confirm':
        confirm(fams, a.half if a.half != 'screen' else 'confirm', tests=tuple(a.tests.split(',')))
    elif a.what == 'same-answer':
        same_answer_control()
    elif a.what == 'summary':
        print(write(f'summary_{a.half}.json', summarize(a.half, fams)))


if __name__ == '__main__':
    main()
