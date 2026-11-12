"""The kit's core: tasks, traces, units, interventions, effects and attribution on the shipped circuit
(docs/reglu_kit.md). A thin layer over tfs/reglu_lens.py (executor, provenance, attribution), tfs/reglu_gates.py
(static cones, gate kinds, tern source lines) and tfs/reglu_lens2.py (the tensor-level sites it names the same way).

Python, not tern: it drives the ctypes wire-bank executor and the .npz archives, which tern cannot load.

Ticks. Microtick t (1-based) reads the state S_{t-1} and writes S_t. Position p's forward is ticks 6p+1 (begin: the
clock writes t[p], the embedding) to 6p+6 (finish: the logits register); 6p+1+b runs block b (1-4). Every block runs
on the same gates, so a block is a tick, not a gate set.

Units. A unit names what an intervention touches:
  wire units (mid-tick: a patch overrides a wire during one tick, so it runs a modified program; not provable)
    gate:W[,W..]       gates by final wire id
    op:COMPONENT       every gate of a source op (prefix match: op:attn = attn.*); op:COMPONENT/out: output elements
    kind:K             every gate of a kind: learned | model | compiled (optionally kind:K/COMPONENT-prefix)
    node:N[/out]       the gates of one source node (n603 or 603)
    head:H             the per-head attention output (attn.mix einsum, 32 values) of head H
    ffn:C              FFN code projection C (ffn.xy linear, 16 codes = the pp site of reglu_lens2)
    pair:I             FFN pair activation I (ffn.pair, 64)
  state units (at a tick boundary: an edit of S_{t-1} before tick t; the program is unchanged, so it is provable)
    mem:P              token memory t[P]
    cache:B.P[.H][.K|.V]   the K/V cache entry of block B (1-4) at slot P (levels and scales), one head, K or V only
    reg:NAME           a controller register (region.REGS: depth owner ... halt)
    state:PORT[i,j]    any state port, optionally indexed (state:logits, state:x, state:ctx_token, state:t[13])
  U1+U2+...            several units at once (a joint intervention)
A unit spec may carry a phase for tick resolution: head:0@block4 (the tick is then 6*pos+1+4 for the task's --pos).
"""
import functools
import json
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from tfs import actor_mid_data as D
from tfs import reglu_lens as RL

TPT = 6
PHASES = ('begin', 'block1', 'block2', 'block3', 'block4', 'finish')
KINDS = ('learned', 'model', 'compiled')
CACHE_PORTS = ('KT', 'KS', 'VT', 'VS')


class KitError(Exception):
    """A request the kit refuses, with the reason."""


class MidTickPatch(KitError):
    """A wire (mid-tick) patch was asked to be proved."""


def tick_of(pos, phase):
    """The microtick of position `pos` in `phase` (begin, block1..block4, finish)."""
    if isinstance(phase, int):
        return TPT * pos + 1 + phase
    return TPT * pos + 1 + PHASES.index(phase)


def role_of(tick):
    """(position, phase) of microtick `tick`."""
    return (tick - 1) // TPT, PHASES[(tick - 1) % TPT]


def name(t):
    t = int(t)
    if D.NUM <= t < D.LABEL:
        return str(t - D.NUM)
    if t >= D.LABEL:
        return f'label{t - D.LABEL}'
    names = ('BOS ASK GO PUBLISH RET RESULT DONE ERROR QUOTE QEND PAD UNKNOWN BOOK_A BOOK_B BOOK_RAW + = DELEGATE '
             'NEST SIBLINGS CHAIN THEN DEEP').split()
    return names[t] if t < len(names) else str(t)


# ---------------------------------------------------------------------------------------------------------- tasks
@dataclass(frozen=True)
class Task:
    """One conversation and its readout: the token written at position `answer` (None: the root's last label, found
    from the run). limit: the token budget (leaves: 8, as the lens's circuit checks; others: the capacity)."""
    case: tuple
    answer: int = None
    limit: int = None

    @property
    def prompt(self):
        return tuple(D.prompt(list(self.case)))

    @property
    def key(self):
        s = self.case[0] + ':' + ','.join(map(str, self.case[1:]))
        return s + (f'@{self.answer}' if self.answer is not None else '')

    @staticmethod
    def parse(spec):
        """'leaf:2,3,0', 'nested:0,16,0@13', '["chain",2,3,0,4]', optionally '@P' for the readout position."""
        if isinstance(spec, Task):
            return spec
        if isinstance(spec, (tuple, list)):
            case, at = tuple(spec), None
        else:
            spec = spec.strip()
            at = None
            m = re.match(r'^(.*)@(\d+)$', spec)
            if m:
                spec, at = m.group(1), int(m.group(2))
            if spec.startswith('['):
                case = tuple(json.loads(spec))
            else:
                kind, _, rest = spec.partition(':')
                case = (kind, *[int(x) for x in rest.split(',') if x != ''])
        if case[0] == 'leaf':
            return Task(case, 7 if at is None else at, 8)
        return Task(case, at)


def task_set(spec):
    """Tasks of a split: 'leaf-test' (the 72 held-out leaves), 'leaf-train', 'ood-nested' (60), '<kind>-test' for any
    held-out kind of actor_mid_data.cases(), or a ';'-separated list of task specs. A '@P' suffix sets the readout."""
    at = None
    m = re.match(r'^(.*)@(\d+)$', spec)
    if m and not spec.startswith('['):
        spec, at = m.group(1), int(m.group(2))
    train, tests = D.cases()
    sets = {'leaf-train': [c for c in train if c[0] == 'leaf'], 'ood-nested': tests['ood_nested']}
    for k, v in tests.items():
        sets[k.replace('_', '-') + '-test'] = v
    if spec in sets:
        out = [Task.parse(tuple(c)) for c in sets[spec]]
    else:
        out = [Task.parse(s) for s in spec.split(';') if s.strip()]
    if at is not None:
        out = [Task(t.case, at, t.limit) for t in out]
    return out


def donor_of(task, rule, tasks=None):
    """The donor task of a resample patch: other-book (same operands, the other book), other-sum (the next task of the
    list with the same book and another sum: reglu_lens2.other_sum), next (the next task of the list), or a task spec."""
    c = task.case
    if rule == 'other-book':
        return Task(tuple([*c[:3], 1 - c[3], *c[4:]]), task.answer, task.limit)
    if rule == 'other-sum':
        same = [d for d in tasks if d.case[3] == c[3] and d.case[1] + d.case[2] != c[1] + c[2]]
        return same[(tasks.index(task) * 7) % len(same)]
    if rule == 'next':
        return tasks[(tasks.index(task) + 1) % len(tasks)]
    return Task.parse(rule)


# ---------------------------------------------------------------------------------------------------------- traces
class Trace:
    """A recorded run of a task on the shipped circuit: the input state of every microtick (sparse diffs), banks on
    demand (recomputed exactly), tokens and phases. Runs until `until` ticks or the stop handshake."""

    def __init__(self, kit, task, until=None):
        self.kit, self.task = kit, task
        net = kit.net
        r = RL.LensRun(net, provenance=kit.prov if kit.ops else None)
        limit = task.limit or net.meta['capacity']
        prompt = np.asarray(task.prompt, np.int64)
        r.state['p'][:len(prompt)] = prompt
        r.state['prompt_length'][:] = len(prompt)
        r.state['budget'][:] = limit
        n = limit * TPT + 1 if until is None else until
        for _ in range(n):
            obs = r.tick()
            if obs['stopped'][0]:
                break
        net.on_step = None
        self.run = r
        self.ticks = r.ticks
        self._banks = OrderedDict()

    @property
    def tokens(self):
        return list(self.run.tokens)

    @property
    def owners(self):
        return list(self.run.owners)

    def answer_position(self):
        if self.task.answer is not None:
            return self.task.answer
        toks, own = self.tokens, self.owners
        return max(p for p in range(len(toks)) if toks[p] >= D.LABEL and own[p] == 0)

    def flat(self, t):
        """S_{t-1}: the input state of microtick t (t = ticks + 1: the final state)."""
        if t == self.ticks + 1:
            return self.kit.net.flat(self.run.state)
        if not 1 <= t <= self.ticks:
            raise KitError(f'tick {t} outside the trace (1..{self.ticks + 1})')
        return self.run.flat_at(t)

    def state(self, t):
        """S_t, the state after microtick t (S_0: the initial state)."""
        return self.flat(t + 1)

    def bank(self, t):
        """Every wire of microtick t (a copy; the last few are cached)."""
        if t not in self._banks:
            self._banks[t] = self.kit.net.evaluate(self.flat(t)).copy()
            while len(self._banks) > 3:
                self._banks.popitem(last=False)
        return self._banks[t]


# ----------------------------------------------------------------------------------------------------------- units
@dataclass
class Unit:
    spec: str
    where: str                 # 'wire' | 'state'
    family: str                # gate op kind node head ffn pair mem cache reg state
    phase: str = None
    index: np.ndarray = field(default=None, repr=False)   # wires (wire units) or flat state indices (state units)

    def __len__(self):
        return len(self.index)


def _ints(s):
    return [int(x) for x in s.split(',') if x != '']


def parse_unit(kit, spec):
    """A Unit (or a list of Units for 'U1+U2') from its spec (module docstring)."""
    if '+' in spec:
        return [u for part in spec.split('+') for u in _as_list(parse_unit(kit, part))]
    spec = spec.strip()
    phase = None
    if '@' in spec:
        spec, phase = spec.split('@', 1)
        if phase not in PHASES:
            raise KitError(f'unknown phase {phase!r} (one of {", ".join(PHASES)})')
    fam, _, arg = spec.partition(':')
    net, prov = kit.net, kit.prov
    full = spec + (f'@{phase}' if phase else '')
    if fam == 'gate':
        w = np.array(_ints(arg), np.int64)
        bad = w[kit.graph.gate_of[w] < 0] if len(w) else w
        if len(bad):
            raise KitError(f'wire {int(bad[0])} is not a gate output')
        return Unit(full, 'wire', 'gate', phase, w)
    if fam in ('op', 'kind', 'node'):
        outputs = arg.endswith('/out')
        arg = arg[:-4] if outputs else arg
        ow = kit.graph.ow
        node_of = prov.wire_node[ow]
        if fam == 'op':
            nodes = RL.component_nodes(prov, arg)
            if not nodes:
                raise KitError(f'no source op {arg!r} (components: python -m tfs.reglu_kit list ops)')
            sel = np.isin(node_of, nodes)
        elif fam == 'kind':
            k, _, pre = arg.partition('/')
            if k not in KINDS:
                raise KitError(f'kind must be one of {KINDS}')
            sel = prov.node_kind[node_of] == k
            if pre:
                sel &= np.isin(node_of, RL.component_nodes(prov, pre))
        else:
            n = int(arg.lstrip('n'))
            sel = node_of == n
        w = ow[sel]
        if outputs:
            w = w[prov.wire_elem[w] >= 0]
        return Unit(full, 'wire', fam, phase, w)
    if fam in ('head', 'ffn', 'pair'):
        node, size = {'head': (kit.node('attn.mix', 'einsum'), 32), 'ffn': (kit.node('ffn.xy', 'linear'), 1),
                      'pair': (kit.node('ffn.pair', 'pair'), 1)}[fam]
        i = int(arg)
        elems = RL.element_wires(prov, node)
        w = np.array([elems[e] for e in range(i * size, (i + 1) * size) if e in elems], np.int64)
        if not len(w):
            raise KitError(f'{spec}: no such element')
        return Unit(full, 'wire', fam, phase, w)
    if fam == 'mem':
        return Unit(full, 'state', 'mem', phase, np.array([int(net.port_index('t', int(arg)))]))
    if fam == 'cache':
        parts = arg.split('.')
        kv = None
        if parts[-1] in ('K', 'V'):
            kv = parts.pop()
        b, p = int(parts[0]), int(parts[1])
        h = int(parts[2]) if len(parts) > 2 else None
        if not 1 <= b <= 4:
            raise KitError('cache block is 1-4')
        idx = []
        for k in CACHE_PORTS:
            if kv and k[0] != kv:
                continue
            sel = (b - 1, p) if h is None else (b - 1, p, h)
            idx.append(np.asarray(net.port_index(k, sel)).ravel())
        return Unit(full, 'state', 'cache', phase, np.concatenate(idx))
    if fam == 'reg':
        from tfs import region
        if arg not in region.REGS:
            raise KitError(f'register {arg!r}: one of {", ".join(region.REGS)}')
        return Unit(full, 'state', 'reg', phase, np.array([int(net.port_index('regs', region.REGS.index(arg)))]))
    if fam == 'state':
        m = re.match(r'^(\w+)(?:\[([\d,]*)\])?$', arg)
        if not m or m.group(1) not in net.layout:
            raise KitError(f'state port {arg!r}: one of {", ".join(net.layout)}')
        port, ix = m.group(1), m.group(2)
        idx = net.port_index(port, tuple(_ints(ix)) if ix else None)
        return Unit(full, 'state', 'state', phase, np.asarray(idx).ravel())
    raise KitError(f'unknown unit {spec!r}: gate: op: kind: node: head: ffn: pair: mem: cache: reg: state:')


def _as_list(u):
    return u if isinstance(u, list) else [u]


def unit_class(kit, cls, pos=None):
    """The unit specs of a class, for a screen: heads, ffn, pairs, ops (every source op, mid-tick), kinds, cache
    (every block x slot < pos), cache-heads, cache-kv, mem (slots < pos), regs (the controller registers)."""
    if cls == 'heads':
        return [f'head:{h}' for h in range(4)]
    if cls == 'ffn':
        return [f'ffn:{c}' for c in range(16)]
    if cls == 'pairs':
        return [f'pair:{i}' for i in range(64)]
    if cls == 'kinds':
        return [f'kind:{k}' for k in KINDS]
    if cls == 'ops':
        comps = sorted({kit.prov.components[c] for c in kit.prov.node_component[kit.prov.wire_node[kit.graph.ow]]})
        return [f'op:{c}' for c in comps if not c.startswith('state.') and not c.startswith('cache.write')]
    if cls in ('cache', 'cache-heads', 'cache-kv', 'mem'):
        if pos is None:
            raise KitError(f'class {cls} needs --pos (the slots before it)')
        if cls == 'mem':
            return [f'mem:{p}' for p in range(pos)]
        if cls == 'cache':
            return [f'cache:{b}.{p}' for b in range(1, 5) for p in range(pos)]
        if cls == 'cache-kv':
            return [f'cache:{b}.{p}.{kv}' for b in range(1, 5) for p in range(pos) for kv in 'KV']
        return [f'cache:{b}.{p}.{h}' for b in range(1, 5) for p in range(pos) for h in range(4)]
    if cls == 'regs':
        from tfs import region
        return [f'reg:{r}' for r in region.REGS]
    raise KitError(f'unknown class {cls!r}: heads ffn pairs kinds ops cache cache-heads cache-kv mem regs')


# --------------------------------------------------------------------------------------------- the kit (session)
class Kit:
    """The shipped circuit, its provenance, and cached traces. ops=True also records the changed wires per source op
    of every trace (the viewer's per-tick strips)."""

    def __init__(self, net=None, prov=None, ops=False):
        self._net, self._prov, self.ops = net, prov, ops
        self._graph = None
        self._traces = OrderedDict()
        self._kinds = None

    @property
    def net(self):
        if self._net is None:
            self._net = RL.LensNetwork.load()
        return self._net

    @property
    def prov(self):
        if self._prov is None:
            try:
                self._prov = RL.Provenance()
            except FileNotFoundError as e:
                raise KitError('the provenance sidecar is missing: python -m tfs.reglu_lens provenance '
                               f'(docs/reglu_lens.md section 1): {e}') from e
        return self._prov

    @property
    def graph(self):
        if self._graph is None:
            from tfs.reglu_gates import Graph
            self._graph = Graph(self.net)
        return self._graph

    def gate_kinds(self):
        """Per gate (index into ow): kind index into KINDS."""
        if self._kinds is None:
            from tfs.reglu_gates import gate_labels
            self._kinds = gate_labels(self.prov, self.graph)
        return self._kinds

    @functools.lru_cache(maxsize=None)
    def node(self, component, op):
        return next(i for i, n in enumerate(self.prov.nodes) if n['component'] == component and n['op'] == op)

    def trace(self, task, until=None):
        """A Trace of `task` (cached). until: run at most this many ticks (default: to the readout's begin tick when
        the task names its readout, else to the end)."""
        task = Task.parse(task)
        if until is None and task.answer is not None:
            until = TPT * task.answer + 1
        key = (task, until)
        if key not in self._traces:
            for (t, u), tr in self._traces.items():   # a longer trace of the same task serves
                if t == task and (u is None or (until is not None and u >= until)):
                    return tr
            self._traces[key] = Trace(self, task, until)
            while len(self._traces) > 160:
                self._traces.popitem(last=False)
        return self._traces[key]

    def unit(self, spec):
        return _as_list(parse_unit(self, spec))

    # ---------------------------------------------------------------------------------------------- reading
    def read(self, task, tick, spec):
        """Values of a unit at microtick `tick`: wire units from that tick's bank, state units from its input state
        S_{tick-1}. Returns {unit spec: list of ints}."""
        tr = self.trace(task)
        out = {}
        for u in self.unit(spec):
            v = tr.bank(tick)[u.index] if u.where == 'wire' else tr.flat(tick)[u.index]
            out[u.spec] = [int(x) for x in v]
        return out

    # --------------------------------------------------------------------------------------------- patching
    def intervention(self, task, tick, spec, mode='resample', donor=None, value=None):
        """The edits of an intervention: (state edits {flat index: value} applied to S_{tick-1}, wire patches
        [(wire, value)] during tick). mode: set (value: an int or a list), zero, add (value), resample (the donor
        trace's values at the same tick)."""
        tr = self.trace(task)
        dtr = None
        if mode == 'resample':
            if donor is None:
                raise KitError('resample needs a donor task')
            dtr = self.trace(donor)
        edits, patches = {}, []
        for u in self.unit(spec):
            if u.where == 'wire':
                cur = tr.bank(tick)[u.index]
                src = dtr.bank(tick)[u.index] if dtr is not None else None
            else:
                cur = tr.flat(tick)[u.index]
                src = dtr.flat(tick)[u.index] if dtr is not None else None
            vals = _values(mode, cur, src, value)
            if u.where == 'wire':
                patches.extend((int(w), int(v)) for w, v in zip(u.index, vals))
            else:
                edits.update((int(i), int(v)) for i, v in zip(u.index, vals))
        return edits, patches

    def run_from(self, task, tick, edits=None, patches=None, until=None, banks=False):
        """Exact replay from S_{tick-1} (with `edits`) and wire `patches` during `tick`, through microtick `until`.
        Returns {t: S_t} (and the banks of each tick when banks=True)."""
        net = self.net
        tr = self.trace(task)
        flat = tr.flat(tick).copy()
        for i, v in (edits or {}).items():
            flat[i] = v
        net.patches = {tick: list(patches)} if patches else {}
        net.calls = tick - 1
        net.on_step = None
        states, bk = {}, {}
        try:
            for t in range(tick, until + 1):
                out = net.step(flat)
                flat = net.flat(net.typed(out[:net.nf]))
                states[t] = flat
                if banks:
                    bk[t] = net.bank.copy()
        finally:
            net.patches = {}
        return (states, bk) if banks else states

    # -------------------------------------------------------------------------------------------- measuring
    def effect(self, task, tick, spec, mode='resample', donor=None, value=None, footprint=False, to_end=False):
        """The exact effect of an intervention on the task's readout: the token written at the answer position (and
        whether it is the donor's), the logit margin of the unpatched token over the best other token at the
        readout's finish tick (and its change), the state values that differ at the readout tick (by port), and
        with footprint=True the gates that differ from the unpatched run at each tick from the patch to the readout
        (by kind). to_end=True also replays the whole rest of the run and lists the positions whose token changes."""
        task = Task.parse(task)
        tr = self.trace(task)
        ans = tr.answer_position()
        fin, readout = TPT * ans, TPT * ans + 1
        if tick > fin:
            raise KitError(f'tick {tick} is after the readout (position {ans} is chosen at tick {fin})')
        edits, patches = self.intervention(task, tick, spec, mode, donor, value)
        res = self.run_from(task, tick, edits, patches, readout, banks=footprint)
        states, bk = res if footprint else (res, None)
        net = self.net
        base_tok = int(tr.state(readout)[net.port_index('t', ans)])
        tok = int(states[readout][net.port_index('t', ans)])
        lg0 = tr.state(fin)[net.port_index('logits')].astype(np.int64)
        lg1 = states[fin][net.port_index('logits')].astype(np.int64)
        m0, m1 = margin(lg0, base_tok), margin(lg1, base_tok)
        out = dict(task=task.key, unit=spec, tick=tick, phase='%d:%s' % role_of(tick), mode=mode,
                   donor=None if donor is None else Task.parse(donor).key,
                   answer_position=ans, base_token=name(base_tok), token=name(tok), changed=tok != base_tok,
                   margin_base=m0, margin=m1, dmargin=m1 - m0,
                   state_edits=len(edits), wire_patches=len(patches),
                   top_logits=[[name(i), int(lg1[i])] for i in np.argsort(-lg1, kind='stable')[:3]])
        if donor is not None:
            dt = self.trace(donor)
            dtok = int(dt.state(readout)[net.port_index('t', ans)]) if dt.ticks >= readout else None
            out['donor_token'] = None if dtok is None else name(dtok)
            out['donor_hit'] = dtok is not None and tok == dtok and dtok != base_tok
            if dtok is not None:
                out['donor_margin'] = int(lg1[dtok] - lg1[base_tok])
        diff = states[readout] != tr.state(readout)
        out['state_diff'] = int(diff.sum())
        out['state_diff_ports'] = port_counts(net, np.flatnonzero(diff))
        if footprint:
            kind = self.gate_kinds()[1]
            ow = self.graph.ow
            rows = []
            for t in range(tick, readout + 1):
                d = np.flatnonzero(bk[t][ow] != tr.bank(t)[ow])
                k = np.bincount(kind[d], minlength=3)
                rows.append(dict(tick=t, gates=int(len(d)), **{KINDS[i]: int(k[i]) for i in range(3)}))
            out['footprint'] = rows
        if to_end:
            out.update(self._to_end(task, tick, edits, patches))
        return out

    def _to_end(self, task, tick, edits, patches):
        full = self.trace(Task(task.case, None, task.limit))
        flat = full.flat(tick).copy()
        for i, v in edits.items():
            flat[i] = v
        r = RL.replay(self.net, flat, tick, patches={tick: list(patches)} if patches else None)
        self.net.patches, self.net.on_step = {}, None
        a, b = full.tokens, list(r.tokens)
        ch = [p for p in range(min(len(a), len(b))) if a[p] != b[p]]
        if len(a) != len(b):
            ch.append(min(len(a), len(b)))
        return dict(tokens=[name(t) for t in b], changed_positions=ch, equals_unpatched_run=a == b,
                    fault=bool(r.state['fault'][0]))

    # ---------------------------------------------------------------------------------------------- attribution
    def attribute(self, task, tick, spec, by='kind', stop=None, top=8, limit=64):
        """Exact attribution (reglu_lens.attribute) of each wire of a unit at `tick`: wire units' own wires, state
        units' next-state output wires (the value tick writes into S_tick). The parts sum to each value exactly.
        stop: component names whose output elements end the decomposition (e.g. final.norm)."""
        tr = self.trace(task)
        net, prov = self.net, self.prov
        net.evaluate(tr.flat(tick))
        stops = RL.output_stops(net, prov, stop) if stop else None
        out = []
        for u in self.unit(spec):
            wires = u.index if u.where == 'wire' else net._yw[u.index]
            if len(wires) > limit:
                raise KitError(f'{u.spec}: {len(wires)} wires; attribution is per wire (at most {limit}): pick fewer')
            for w in wires:
                r = RL.attribute(net, int(w), stop=stops, prov=prov)
                agg = RL.aggregate(net, prov, r['leaves'], by)
                out.append(dict(unit=u.spec, wire=int(w), label=prov.label(int(w)), value=r['value'], gates=r['gates'],
                                leaves=len(r['leaves']), exact=sum(k * v for k, v in r['leaves'].values()) == r['value'],
                                parts=dict(list(agg.items())[:top]),
                                by_kind=RL.aggregate(net, prov, r['leaves'], 'kind'),
                                elements=dict(list(RL.aggregate(net, prov, r['leaves'], 'element').items())[:top])))
        return out

    # ----------------------------------------------------------------------------------------------- provenance
    def describe(self, wire, task=None, tick=None):
        """A gate's provenance: label, source op, kind, line of tfs/recurrent_actor.py (and, for the compiled clock /
        controller nets when their source lines are cached by tfs/reglu_gates, the .tern line), its gate form, and
        its value at (task, tick)."""
        from tfs import reglu_gates as G
        prov, g = self.prov, self.graph
        w = int(wire)
        n = int(prov.wire_node[w])
        d = dict(wire=w, label=prov.label(w))
        if n >= 0:
            node = prov.nodes[n]
            d.update(node=n, name=node['name'], component=node['component'], kind=node['kind'], op=node['op'],
                     sub=node['sub'], line=node['line'], element=int(prov.wire_elem[w]))
            stacks = {}
            for k in G.NETS:
                if (G.BUILD / 'nets' / k / 'stacks.pkl').exists():
                    stacks[k] = G.wire_lines(k)
            try:
                d['source'] = G.gate_source(prov, w, stacks)
            except (KeyError, IndexError, FileNotFoundError):
                d['source'] = dict(file='tfs/recurrent_actor.py', line=node['line'])
            if d['source'].get('file') == 'tfs/recurrent_actor.py':
                d['source'].update(_current_line(node))
        else:
            d.update(kind='state' if n == -1 else 'const')
        gi = int(g.gate_of[w])
        if gi >= 0:
            d['gate'] = gi
            d['inputs'] = dict(L=[int(x) for x in g.li[g.lp[gi]:g.lp[gi + 1]][:16]],
                               G=[int(x) for x in g.gi[g.gp[gi]:g.gp[gi + 1]][:16]])
        if task is not None and tick is not None:
            d['value'] = int(self.trace(task).bank(tick)[w])
        return d

    def strip(self, task):
        """Per microtick of the task's run: the wires that changed from the previous tick, by kind (needs a Kit with
        ops=True), with the tick's position and phase."""
        tr = self.trace(task)
        if not tr.run.node_changes:
            raise KitError('this trace has no per-op records: use Kit(ops=True)')
        kinds = np.array([KINDS.index(k) for k in self.prov.node_kind])
        out = []
        for i, counts in enumerate(tr.run.node_changes):
            t = tr.run.first_tick + i
            k = np.bincount(kinds, weights=counts, minlength=3).astype(np.int64)
            pos, ph = role_of(t)
            out.append(dict(tick=t, pos=pos, phase=ph, **{KINDS[j]: int(k[j]) for j in range(3)}))
        return out

    def carriers(self, task, min_weight=1 / 64):
        """The cross-tick carrier graph of a whole run, read off the run exactly: between ticks the state is the only
        carrier, and a position's forward reads (a) the cache rows of its owner through attention: an edge C[q] -> p per
        block whose probabilities (the circuit's observer, Q15 per head) put at least min_weight of the four heads'
        total on slot q; (b) for a forced copy, token memory: exact attribution of t[p] at its begin tick
        (reglu_lens.attribute), an edge t[src] -> p when it is state.t[src] with coefficient 1; (c) for a learned
        token, the logits register of p-1's forward (the clock's argmax). Edges say where values are read, not how
        much they matter: the patch-tested edges are reglu_lens2.dataflow's (docs/reglu_lens.md section 7)."""
        task = Task.parse(task)
        tr = self.trace(Task(task.case, None, task.limit))
        net, prov = self.net, self.prov
        toks, owners = tr.tokens, tr.owners
        n = len(toks)
        plen = int(tr.run.state['prompt_length'][0])
        forced = {r['at']: r['forced'] or r['skill_forced'] for r in tr.run.records}
        kind = ['prompt' if p < plen else 'copy' if forced.get(p) else 'learned' for p in range(n)]
        pw = net.observer_wires('probabilities')
        edges = []
        for p in range(n):
            for b in range(1, 5):
                t = tick_of(p, b)
                if t > tr.ticks:
                    break
                pr = tr.bank(t)[pw].reshape(4, -1).astype(np.int64)
                w = pr.sum(0)
                tot = int(pr.sum())
                for q in np.flatnonzero(w):
                    if q != p and tot and w[q] / tot >= min_weight:
                        edges.append(dict(src=f'C[{int(q)}]', dst=p, via=f'block{b}', weight=round(float(w[q] / tot), 4)))
            if kind[p] == 'copy' and tick_of(p, 'begin') <= tr.ticks:
                net.evaluate(tr.flat(tick_of(p, 'begin')))
                r = RL.attribute(net, int(net.output_wires('t', p)), prov=prov)
                leaves = {}
                for key, (k, v) in r['leaves'].items():
                    e = leaves.setdefault(RL.leaf_key(net, prov, key, 'element'), [0, 0])
                    e[0] += int(k)
                    e[1] += int(k) * int(v)
                src = [k for k, e in leaves.items() if k.startswith('state.t[') and e[0] == 1]
                if len(src) == 1 and len(leaves) == 1:
                    edges.append(dict(src=src[0].replace('state.t', 't'), dst=p, via='copy', weight=1.0))
                else:
                    edges.append(dict(src='const', dst=p, via='literal', weight=1.0, leaves=len(leaves)))
            elif kind[p] == 'learned' and p > 0:
                edges.append(dict(src=f'logits[{p - 1}]', dst=p, via='argmax', weight=1.0))
        return dict(task=task.key, tokens=[name(t) for t in toks], owners=owners, kind=kind, edges=edges,
                    ticks=tr.ticks, min_weight=min_weight)

    def diff(self, a, b, tick):
        """Gates whose value differs between traces a and b at `tick`, by kind and by component, and the state
        entries that differ in their input states."""
        ta, tb = self.trace(a), self.trace(b)
        ow = self.graph.ow
        node, kind, comp = self.gate_kinds()
        ba, bb = ta.bank(tick), tb.bank(tick)
        d = np.flatnonzero(ba[ow] != bb[ow])
        k = np.bincount(kind[d], minlength=3)
        c = np.bincount(comp[d], minlength=len(self.prov.components))
        sd = np.flatnonzero(ta.flat(tick) != tb.flat(tick))
        return dict(tick=tick, phase='%d:%s' % role_of(tick), gates=int(len(d)),
                    by_kind={KINDS[i]: int(k[i]) for i in range(3)},
                    by_component={self.prov.components[i]: int(c[i]) for i in np.argsort(-c) if c[i]},
                    state_diff=int(len(sd)), state_ports=port_counts(self.net, sd), wires=ow[d])


def _current_line(node):
    """The sidecar records compile_graph's line when it was built; tfs/recurrent_actor.py may have moved since. Find
    the statement that assigns the node's variable nearest that line in the current file: {line, text, sidecar_line}
    (line None when no such statement is found within 40 lines)."""
    lines = (RL.ROOT / 'tfs' / 'recurrent_actor.py').read_text().splitlines()
    var, at = node.get('var', '?'), int(node['line'])
    key = var[4:] if var.startswith('out.') else var
    if var.startswith('out.'):
        pat = re.compile(r'outputs\[[\'"]' + re.escape(key) + r'[\'"]\]\s*=[^=]')
    else:
        pat = re.compile(r'(^|[\s,(;])' + re.escape(key) + r'\s*(\[[^\]]*\])?\s*=[^=]') if key not in ('?', '') else None
    for d in range(0, 41):
        for ln in (at - d, at + d):
            if pat and 1 <= ln <= len(lines) and pat.search(lines[ln - 1]):
                return dict(line=ln, text=lines[ln - 1].strip()[:160], sidecar_line=at)
    return dict(line=None, text='', sidecar_line=at)


def _values(mode, cur, src, value):
    cur = np.asarray(cur, np.int64)
    if mode == 'zero':
        return np.zeros_like(cur)
    if mode == 'set':
        v = np.asarray(value, np.int64)
        return np.broadcast_to(v, cur.shape) if v.ndim == 0 or v.size == 1 else v.reshape(cur.shape)
    if mode == 'add':
        return cur + int(value)
    if mode == 'resample':
        return np.asarray(src, np.int64)
    raise KitError(f'unknown mode {mode!r}: set zero add resample')


def margin(lg, tok):
    """logit[tok] minus the largest other logit (exact integers)."""
    lg = np.asarray(lg, np.int64)
    other = np.delete(lg, tok)
    return int(lg[tok] - other.max())


def port_counts(net, idx):
    """{port: count} for flat state indices; cache ports as {port: {"layer.slot": count}} too."""
    out = defaultdict(int)
    cache = defaultdict(lambda: defaultdict(int))
    for k, v in net.layout.items():
        sel = idx[(idx >= v['start']) & (idx < v['stop'])]
        if len(sel):
            out[k] = int(len(sel))
            if k in CACHE_PORTS:
                for i in sel:
                    l, p = np.unravel_index(int(i) - v['start'], v['shape'])[:2]
                    cache[k][f'{l + 1}.{p}'] += 1
    res = dict(out)
    if cache:
        res['cache_entries'] = {k: dict(v) for k, v in cache.items()}
    return res
