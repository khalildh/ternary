"""Gate-level analysis of the recurrent ReGLU toy (docs/reglu_gates.md).

Below heads and FFN codes the 5.9M-gate circuit has individual gates. On the case study of docs/reglu_lens.md
(nested(0 + 12) clean, nested(0 + 16) corrupted) this computes, exactly:

  footprint   per microtick, the gates whose value differs between the two runs, by kind (learned / model /
              compiled) and source op; the state ports that differ; the union over the run.
  cut         a small set of individual mid-tick gates in block 2's V computation at the operand position (tick 33)
              whose clean values, written into the corrupted run, make the root write 12 (and the converse), found
              by delta debugging (ddmin) over the footprint and checked minimal under single-gate removal.
  decision    the copy of the operand token into the child's region read gate by gate: each gate of the compiled
              clock / controller nets mapped to its line in examples/wire/clock_net.tern or region_net.tern (the
              nets are rebuilt in the tern interpreter with a hook on wire._wire; the rebuilt nets must be
              byte-identical to the ones the shipped program was lowered from), with its values in this run, and
              the static proof that the decision's in-tick cone reads only state registers and constants.

Python, not tern: it drives tfs/reglu_lens.py (the ctypes wire-bank executor and the .npz archives) and hooks the
Python tern interpreter to recover source lines, none of which tern can do.

    python -m tfs.reglu_gates [--out docs/results/reglu_gates] [--skip-cut]
"""
import argparse
import filecmp
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from ternary.paths import ROOT
from . import actor_mid_data as D
from . import reglu_lens as RL

OUT = ROOT / 'docs' / 'results' / 'reglu_gates'
BUILD = ROOT / 'build' / 'reglu_gates'
CLEAN = ['nested', 0, 12, 0]
CORRUPT = ['nested', 0, 16, 0]
TPT = 6                    # microticks per token: begin, blocks 1-4, finish
OPERAND = 5                # the operand's position in the prompt
V_TICK = OPERAND * TPT + 3  # block 2 of the operand position: its V cache entry (layer index 1) is written here
FINISH = 78                # finish tick of position 12: its logits choose the token at 13 (the child's operand)
COPY_AT = 21               # the child's copy of the operand: token memory t[21], written at its begin tick
KINDS = ('learned', 'model', 'compiled')


def tick_role(t):
    """(position, role) of microtick t (1-based): role 0 begin, 1-4 blocks 1-4, 5 finish."""
    return (t - 1) // TPT, (t - 1) % TPT


# ------------------------------------------------------------------------------------------------- static graph
class Graph:
    """CSR views of the packed program for static cones: gate i writes ow[i] = L * ReLU(G)."""

    def __init__(self, net):
        q = net.packed
        self.ow = q['ow'].astype(np.int64)
        self.lp, self.li = q['lp'].astype(np.int64), q['li'].astype(np.int64)
        self.gp, self.gi = q['gp'].astype(np.int64), q['gi'].astype(np.int64)
        self.fw = q['fw'].astype(np.int64)
        self.gate_of = np.full(net.nw, -1, np.int64)
        self.gate_of[self.ow] = np.arange(len(self.ow))
        self.is_input = np.zeros(net.nw, bool)
        self.is_input[self.fw] = True
        self.fw_index = np.full(net.nw, -1, np.int64)
        self.fw_index[self.fw] = np.arange(len(self.fw))

    @staticmethod
    def _gather(ptr, idx, gates):
        starts, lens = ptr[gates], ptr[gates + 1] - ptr[gates]
        if not lens.sum():
            return np.zeros(0, np.int64)
        offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        return idx[offs + np.arange(lens.sum())]

    def inputs(self, gates):
        gates = np.asarray(gates, np.int64)
        return np.concatenate([self._gather(self.lp, self.li, gates), self._gather(self.gp, self.gi, gates)])

    def cone(self, wires):
        """Gates (sorted indices) the given wires depend on within one microtick, and the leaf wires (state inputs
        and constant cells) the cone reads."""
        mark = np.zeros(len(self.ow), bool)
        leaves = []
        front = np.asarray(wires, np.int64)
        while front.size:
            g = self.gate_of[front]
            leaves.append(front[g < 0])
            g = np.unique(g[g >= 0])
            g = g[~mark[g]]
            mark[g] = True
            front = self.inputs(g) if g.size else np.zeros(0, np.int64)
        return np.flatnonzero(mark), np.unique(np.concatenate(leaves)) if leaves else np.zeros(0, np.int64)


# ------------------------------------------------------------------------------------------------------- runs
def runs(net, prov=None):
    return RL.fresh(net, D.prompt(CLEAN), provenance=prov), RL.fresh(net, D.prompt(CORRUPT), provenance=prov)


def flats(run):
    """The input state of every microtick, in order (a generator over LensRun's sparse state diffs)."""
    flat = run.flat0.copy()
    yield flat
    for d, v in run.state_diffs[1:]:
        flat = flat.copy()
        flat[d] = v
        yield flat


def gate_labels(prov, graph):
    """Per gate: source node, kind index (into KINDS) and component index (into prov.components)."""
    node = prov.wire_node[graph.ow]
    kind = np.array([KINDS.index(k) for k in prov.node_kind])[node]
    return node, kind, prov.node_component[node]


def port_of(net):
    """Per flat state index: its port name."""
    out = np.empty(net.nf, object)
    for k, v in net.layout.items():
        out[v['start']:v['stop']] = k
    return out


def live_gates(graph, net, ba, bb, d, sd):
    """Of the differing gates d (banks ba, bb; differing state inputs sd), those whose difference reaches the next
    state within the tick: a backward search from the differing state outputs through differing wires only. The
    rest are computed and discarded (a block's FFN on a begin tick, the logits on a block tick, ...)."""
    dw = np.zeros(net.nw, bool)
    dw[graph.ow[d]] = True
    dw[graph.fw[sd]] = True
    outs = net._yw[:net.nf]
    front = outs[ba[outs] != bb[outs]]
    live = np.zeros(len(graph.ow), bool)
    while front.size:
        g = graph.gate_of[front]
        g = np.unique(g[g >= 0])
        g = g[~live[g]]
        live[g] = True
        if not g.size:
            break
        ins = graph.inputs(g)
        front = ins[dw[ins]]
    return np.flatnonzero(live)


def footprint(net, prov, a, b, graph=None):
    """Per microtick: gates whose value differs between runs a and b (by kind and component), and the input state
    that differs (by port; for cache ports by (layer, position)). Returns (rows, ever, first, ever_live): ever is a bool mask
    over gates (changed at some tick), first the first tick each gate changed (0: never), ever_live the gates whose
    difference reached the next state at some tick (live_gates)."""
    graph = graph or Graph(net)
    _, kind, comp = gate_labels(prov, graph)
    ports = port_of(net)
    ow = graph.ow
    ever = np.zeros(len(ow), bool)
    first = np.zeros(len(ow), np.int32)
    ever_live = np.zeros(len(ow), bool)
    rows = []
    phases = {p['tick']: p for p in a.phases}
    ticks = min(a.ticks, b.ticks)
    for t, (fa, fb) in enumerate(zip(flats(a), flats(b)), start=1):
        if t > ticks:
            break
        ba = net.evaluate(fa).copy()
        bb = net.evaluate(fb)
        d = np.flatnonzero(ba[ow] != bb[ow])
        new = d[~ever[d]]
        first[new] = t
        ever[d] = True
        sd = np.flatnonzero(fa != fb)
        lv = live_gates(graph, net, ba, bb, d, sd)
        ever_live[lv] = True
        state = defaultdict(int)
        cache = defaultdict(set)
        for i in sd:
            p = ports[i]
            state[p] += 1
            if p in ('KT', 'KS', 'VT', 'VS'):
                lay = net.layout[p]
                layer, pos = np.unravel_index(i - lay['start'], lay['shape'])[:2]
                cache[p].add((int(layer), int(pos)))
        pos, role = tick_role(t)
        k = np.bincount(kind[d], minlength=3)
        c = np.bincount(comp[d], minlength=len(prov.components))
        top = sorted(((int(n), prov.components[i]) for i, n in enumerate(c) if n), reverse=True)
        ph = phases.get(t, {})
        rows.append(dict(tick=t, position=pos, role=('begin', 'block1', 'block2', 'block3', 'block4', 'finish')[role],
                         active=int(ph.get('begin', 0) or ph.get('finish', 0) or any(ph.get('block', []))),
                         gates=int(len(d)), new=int(len(new)), **{k_: int(n) for k_, n in zip(KINDS, k)},
                         live=int(len(lv)), **{'live_' + k_: int(n) for k_, n in zip(KINDS, np.bincount(kind[lv], minlength=3))},
                         components={n: m for m, n in top[:12]}, state={k_: int(v) for k_, v in sorted(state.items())},
                         cache={k_: dict(entries=len(v), layers=sorted({x for x, _ in v}),
                                         positions=sorted({y for _, y in v})) for k_, v in sorted(cache.items())}))
    return rows, ever, first, ever_live


def footprint_summary(prov, graph, rows, ever, first, ever_live, upto=FINISH):
    node, kind, comp = gate_labels(prov, graph)
    n = len(graph.ow)
    totals = np.bincount(kind, minlength=3)
    touched = np.bincount(kind[ever], minlength=3)
    pre = ever & (first <= upto)
    by_comp = np.bincount(comp[ever], minlength=len(prov.components))
    comp_total = np.bincount(comp, minlength=len(prov.components))
    nz = [r for r in rows if r['gates']]
    return dict(
        gates=int(n), ever=int(ever.sum()), ever_fraction=float(ever.sum() / n),
        ever_live=int(ever_live.sum()), ever_live_fraction=float(ever_live.sum() / n),
        ever_live_by_kind={k: int(v) for k, v in zip(KINDS, np.bincount(kind[ever_live], minlength=3))},
        ever_by_kind={k: dict(touched=int(touched[i]), of=int(totals[i]), fraction=float(touched[i] / totals[i]))
                      for i, k in enumerate(KINDS)},
        upto_tick=upto, ever_upto=int(pre.sum()), ever_upto_fraction=float(pre.sum() / n),
        first_tick=nz[0]['tick'] if nz else None,
        max_per_tick=max(r['gates'] for r in rows), max_tick=max(rows, key=lambda r: r['gates'])['tick'],
        mean_per_tick=float(np.mean([r['gates'] for r in rows])),
        mean_per_tick_upto=float(np.mean([r['gates'] for r in rows if r['tick'] <= upto])),
        zero_learned_ticks=ranges([r['tick'] for r in rows if r['tick'] > 31 and r['learned'] == 0 and r['gates']]),
        never_touched_components=[prov.components[i] for i in range(len(prov.components))
                                  if comp_total[i] and not by_comp[i]],
        by_component={prov.components[i]: dict(touched=int(by_comp[i]), of=int(comp_total[i]))
                      for i in np.argsort(-by_comp) if by_comp[i]})


# --------------------------------------------------------------------------------------------- interventions
class Outcome:
    """The token the root writes at position 13 (the argmax of the logits register after FINISH) from a run's
    input at `tick`, with mid-tick patches at that tick. Memoized on the patch set."""

    def __init__(self, net, run, tick, until=FINISH):
        self.net, self.tick, self.until = net, tick, until
        self.flat = run.flat_at(tick)
        self.calls = 0
        self.memo = {}

    def logits(self, patches=()):
        states = RL.feedback(self.net, self.flat, self.tick, self.until - self.tick + 1,
                             patches={self.tick: list(patches)} if patches else None)
        self.net.patches = {}
        return self.net.typed(states[-1])['logits'].astype(np.int64), states

    def __call__(self, patches):
        key = frozenset(w for w, _ in patches)
        if key not in self.memo:
            self.calls += 1
            lg, _ = self.logits(patches)
            self.memo[key] = lg
        return self.memo[key]


def ddmin(items, test, log=None):
    """Zeller's ddmin: a subset of `items` for which test(subset) holds that is 1-minimal (removing any single item
    makes test fail), assuming test(items)."""
    items = list(items)
    n = 2
    while len(items) >= 2:
        size = len(items)
        chunks = [items[i * size // n:(i + 1) * size // n] for i in range(n)]
        for ch in chunks:
            if ch and test(ch):
                items, n = ch, 2
                break
        else:
            for i in range(n if n > 2 else 0):
                comp = [x for j, ch in enumerate(chunks) if j != i for x in ch]
                if test(comp):
                    items, n = comp, max(n - 1, 2)
                    break
            else:
                if n >= len(items):
                    break
                n = min(len(items), 2 * n)
        if log:
            log(len(items), n)
    return items


def search_cut(net, prov, graph, src, dst, tick, candidates, goal, log=print):
    """Gates (wires) among `candidates` whose values in run `src` at `tick`, patched into run `dst`, satisfy
    goal(logits). Returns (minimal wires, record)."""
    sb = src.bank_at(tick).copy()
    oc = Outcome(net, dst, tick)
    wires = [int(w) for w in candidates]

    def test(ws):
        return bool(goal(oc(RL.patch_from(sb, ws))))
    t0 = time.time()
    if not test(wires):
        return None, dict(candidates=len(wires), works=False, tests=oc.calls)
    best = ddmin(wires, test, log=(lambda k, n: log(f'  ddmin {k} gates, granularity {n}, {oc.calls} runs, '
                                                    f'{time.time() - t0:.0f} s')) if log else None)
    one_minimal = all(not test([w for w in best if w != x]) for x in best)
    return sorted(best), dict(candidates=len(wires), works=True, tests=oc.calls, one_minimal=one_minimal,
                              seconds=round(time.time() - t0, 1))


def describe_gates(net, prov, graph, wires, banks):
    """Per wire: its provenance label and its value in each bank {name: bank}; plus L and G of the gate."""
    out = []
    for w in wires:
        node = int(prov.wire_node[w])
        n = prov.nodes[node]
        e = int(prov.wire_elem[w])
        g = int(graph.gate_of[w])
        out.append(dict(wire=int(w), gate=g, label=prov.label(w), component=n['component'], kind=n['kind'],
                        op=n['op'], sub=n['sub'], line=n['line'], element=e,
                        fanin=int(graph.lp[g + 1] - graph.lp[g] + graph.gp[g + 1] - graph.gp[g]),
                        **{k: int(b[w]) for k, b in banks.items()}))
    return out


def element_index(prov, w):
    """(source node, unravelled index into the node's first output shape) of a gate that is an output element."""
    node = prov.nodes[int(prov.wire_node[w])]
    e = int(prov.wire_elem[w])
    if e < 0:
        return None
    off = 0
    for shape in node['shape']:
        size = int(np.prod(shape)) if shape else 1
        if e < off + size:
            return [int(x) for x in np.unravel_index(e - off, shape)] if shape else []
        off += size
    return None


def downstream(net, prov, graph, dst, tick, patches, src):
    """Exact effects of a patch set (values from run `src`) at `tick` on run `dst`: the V/K cache entries of the
    operand position after the tick (vs both runs), the logits at FINISH, and the tokens to the end of the run."""
    flat = dst.flat_at(tick)
    states = RL.feedback(net, flat, tick, FINISH - tick + 1, patches={tick: patches})
    net.patches = {}
    after = net.typed(states[0])
    entry = {}
    for k in ('VT', 'VS', 'KT', 'KS'):
        mine = after[k][1, OPERAND]
        entry[k] = dict(equal_source=bool(np.array_equal(mine, net.typed(src.flat_at(tick + 1))[k][1, OPERAND])),
                        equal_unpatched=bool(np.array_equal(mine, net.typed(dst.flat_at(tick + 1))[k][1, OPERAND])),
                        elements_differing_from_unpatched=int(np.sum(mine != net.typed(dst.flat_at(tick + 1))[k][1, OPERAND])))
    lg = net.typed(states[-1])['logits'].astype(np.int64)
    # the whole run continued with the patch
    r = RL.replay(net, flat, tick, patches={tick: patches})
    net.patches = {}
    return dict(cache_entry_after_tick=entry, argmax=D_name(int(np.argmax(lg))),
                logit_12=int(lg[D.NUM + 12]), logit_4=int(lg[D.NUM + 4]), logit_16=int(lg[D.NUM + 16]),
                tokens=[D_name(x) for x in r.tokens], ticks=r.ticks,
                equals_source_tokens=r.tokens == src.tokens, equals_unpatched_tokens=r.tokens == dst.tokens)


def D_name(t):
    from .reglu_lens_case import name
    return name(t)


# ---------------------------------------------------------------------------------- source lines of the nets
NETS = dict(
    clock=dict(source='examples/wire/clock_net.tern', args=lambda: [str(D.V), '160'],
               built=lambda: RL.source('clock') / 'decision'),
    controller=dict(source='examples/wire/region_net.tern', args=lambda: [str(D.V)],
                    built=lambda: RL.source('data') / 'actors' / 'controller', skip=('build',)),
)


def record_wires(source, args, directory):
    """Run the wire program `source` (relative to the repository) in the tern interpreter with `args` (its last
    argument: `directory`, where it exports the net) and return, per net wire, the call stack at the moment
    wire._wire allocated it: [(function, line, col, file)], outermost first (file: the .tern file of the call site).
    Net wire ids are circuit wire ids (toolnet.export keeps them), so the list indexes the exported net."""
    from tern.interp import Interpreter
    Path(directory).mkdir(parents=True, exist_ok=True)
    stack, rec = [], []
    orig = Interpreter.call

    def call(self, f, args_, pos):
        nm = getattr(getattr(f, 'node', None), 'name', None)
        if nm is None:
            return orig(self, f, args_, pos)
        stack.append((nm, pos))
        if nm == 'wire._wire':
            rec.append([(fn, p[0], p[1], p[2] if len(p) > 2 else source) for fn, p in stack if p])
        try:
            return orig(self, f, args_, pos)
        finally:
            stack.pop()
    Interpreter.call = call
    limit = sys.getrecursionlimit()
    cwd = os.getcwd()
    try:
        sys.setrecursionlimit(max(limit, 100000))
        os.chdir(ROOT)
        Interpreter(out=lambda *a, **k: None, argv=[*args, str(directory)]).run_file(source)
    finally:
        os.chdir(cwd)
        Interpreter.call = orig
        sys.setrecursionlimit(limit)
    n = int(np.load(Path(directory) / 'meta.npy')[0])
    if len(rec) != n:
        raise AssertionError(f'{source}: {len(rec)} recorded wires, net has {n}')
    return rec


def wire_lines(name, directory=None):
    """record_wires for the compiled net `name` (clock / controller) of the shipped program. The rebuilt net must be
    byte-identical to the net the program was lowered from (when that build product is present). Cached in
    build/reglu_gates/nets/<name>/stacks.pkl."""
    spec = NETS[name]
    d = Path(directory or BUILD / 'nets' / name)
    cache = d / 'stacks.pkl'
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    rec = record_wires(spec['source'], spec['args'](), d)
    built = spec['built']()
    if built.exists():
        for f in sorted(os.listdir(built)):
            if not filecmp.cmp(d / f, built / f, shallow=False):
                raise AssertionError(f'rebuilt {name} net differs from {built} in {f}: line labels would not apply')
    cache.write_bytes(pickle.dumps(rec))
    return rec


def source_line(stack, prefer=None, skip=()):
    """The outermost frame of `stack` in the net's own .tern file (the top-level statement, or the statement in a
    `skip` function such as region_net's build), and the innermost helper name (eqb, choose, gate_by, ...)."""
    own = [f for f in stack if (f[3] == prefer if prefer else True) and f[0] not in skip]
    top = own[0] if own else stack[0]
    helper = next((f[0] for f in reversed(stack) if not f[0].startswith('wire.')), stack[-1][0])
    return top[1], helper


_TEXT = {}


def line_text(path, line):
    if path not in _TEXT:
        _TEXT[path] = (ROOT / path).read_text().splitlines()
    return _TEXT[path][line - 1].strip()


NET_OF = {'clock.decision': 'clock', 'actor.control': 'controller', 'actor.control_read': 'controller'}


def gate_source(prov, w, stacks):
    """Source of final wire w: for a gate of a compiled net, (net, net wire, .tern line, text, helper); for other
    gates, the compile_graph line in tfs/recurrent_actor.py."""
    node = prov.nodes[int(prov.wire_node[w])]
    net = NET_OF.get(node['component'])
    if net and node['op'] == 'reglu_level':
        nw = int(prov.wire_elem[w])
        src = NETS[net]['source']
        line, helper = source_line(stacks[net][nw], src, NETS[net].get('skip', ()))
        return dict(net=net, net_wire=nw, file=src, line=line, text=line_text(src, line), helper=helper)
    return dict(net=None, file='tfs/recurrent_actor.py', line=node['line'],
                text=line_text('tfs/recurrent_actor.py', node['line'])[:120], helper=node['op'])


def decision(net, prov, graph, run, target, tick, source_input, stacks):
    """The gate-level dataflow of one compiled decision: target wire at `tick` of `run`.

    cone       all gates the target depends on within the tick (static), with their kinds and the state ports
               they read (the leaves). The claim 'reads only registers' is: no gate of the cone is learned or
               model, every leaf is a state input or a constant cell.
    path       the gates that carry the value of input wire `source_input` to the target in this run (nonzero and
               reading the source or a carrying gate), each with its .tern line and value; and the flags gating
               them (the G sides of path gates).
    lines      the cone grouped by source line: gates, nonzero gates."""
    bank = run.bank_at(tick).copy()
    net.evaluate(run.flat_at(tick))
    _, L, G = net.gates()
    gates, leaves = graph.cone([target])
    node = prov.wire_node[graph.ow[gates]]
    kinds = defaultdict(int)
    for k in prov.node_kind[node]:
        kinds[str(k)] += 1
    ports = port_of(net)
    leaf_ports = defaultdict(int)
    for w in leaves:
        leaf_ports['state.' + ports[graph.fw_index[w]] if graph.is_input[w] else 'const'] += 1
    is_const = lambda ws: all(graph.gate_of[x] < 0 and not graph.is_input[x] for x in ws)  # noqa: E731
    carry = {int(source_input)}            # wires holding a nonzero value derived from the source
    for g in gates:                         # gate indices are a topological order
        w = int(graph.ow[g])
        ls = graph.li[graph.lp[g]:graph.lp[g + 1]]
        gs = graph.gi[graph.gp[g]:graph.gp[g + 1]]
        if bank[w] != 0 and any(int(x) in carry for x in np.concatenate([ls, gs])):
            carry.add(w)
    # The data route: back from the target through every input that carries source-derived data.
    route, todo = set(), [int(graph.gate_of[target])]
    while todo:
        g = todo.pop()
        if g in route:
            continue
        route.add(g)
        ls = graph.li[graph.lp[g]:graph.lp[g + 1]]
        gs = graph.gi[graph.gp[g]:graph.gp[g + 1]]
        for x in np.concatenate([ls, gs]):
            if int(x) in carry and graph.gate_of[x] >= 0:
                todo.append(int(graph.gate_of[x]))
    # Flags: in every cone gate that reads source-derived data on one side, the other side when it varies (the
    # selector of a gate_by / choose, the enable of a mux), whether the flag is on or off.
    flags = set()
    for g in gates:
        ls = graph.li[graph.lp[g]:graph.lp[g + 1]]
        gs = graph.gi[graph.gp[g]:graph.gp[g + 1]]
        cl, cg = any(int(x) in carry for x in ls), any(int(x) in carry for x in gs)
        if cl != cg:
            other = gs if cl else ls
            if not is_const(other):
                flags.update(int(x) for x in other if graph.gate_of[x] >= 0 and int(x) not in carry)

    def row(g, role):
        w = int(graph.ow[g])
        return dict(role=role, wire=w, value=int(bank[w]), L=int(L[g]), G=int(G[g]),
                    component=prov.nodes[int(prov.wire_node[w])]['component'], **gate_source(prov, w, stacks))
    path_rows = [row(g, 'data') for g in sorted(route)]
    check_rows = [row(int(graph.gate_of[w]), 'check') for w in sorted(carry)
                  if graph.gate_of[w] >= 0 and int(graph.gate_of[w]) not in route]
    flag_rows = [row(int(graph.gate_of[w]), 'flag') for w in sorted(flags)]
    lines = defaultdict(lambda: dict(gates=0, nonzero=0))
    for g in gates:
        w = int(graph.ow[g])
        s = gate_source(prov, w, stacks)
        key = f"{s['file'].split('/')[-1]}:{s['line']}"
        lines[key]['gates'] += 1
        lines[key]['nonzero'] += int(bank[w] != 0)
        lines[key]['text'] = s['text']
    return dict(tick=tick, target=int(target), value=int(bank[target]), cone_gates=int(len(gates)),
                cone_kinds=dict(kinds), reads_only_registers=set(kinds) == {'compiled'} and all(
                    p == 'const' or p.startswith('state.') for p in leaf_ports),
                leaves=dict(sorted(leaf_ports.items())), path=path_rows, flags=flag_rows, checks=check_rows,
                lines=dict(sorted(lines.items(), key=lambda kv: (kv[0].split(':')[0], int(kv[0].split(':')[1])))))


# ------------------------------------------------------------------------------------------------------- figure
def ranges(ticks):
    """[[first, last], ...] of runs of consecutive ticks."""
    out = []
    for t in ticks:
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def write_figure(rows, out):
    """footprint.dat (pgfplots columns: tick, differing gates by kind, live (reaching the state) by kind) and
    footprint.pdf / .png: two panels, all differing gates and the live ones, log scale, one line per kind."""
    cols = ['tick', *KINDS, *('live_' + k for k in KINDS)]
    lines = [' '.join(cols)] + [' '.join(str(r[c]) for c in cols) for r in rows]
    (out / 'footprint.dat').write_text('\n'.join(lines) + '\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = np.array([r['tick'] for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 3.6), sharex=True)
    colors = dict(learned='#c4572a', model='#7a8794', compiled='#2a7f62')
    quiet = ranges([r['tick'] for r in rows if r['tick'] > 31 and r['learned'] == 0 and r['gates']])
    for ax, prefix, title in ((axes[0], '', 'gates whose value differs'), (axes[1], 'live_', 'of which reach the next state')):
        for k in KINDS:
            ax.step(t, np.maximum([r[prefix + k] for r in rows], 0.8), where='mid', color=colors[k], lw=0.9, label=k)
        ax.set_yscale('log')
        ax.set_ylim(0.8, 3e6)
        ax.set_ylabel(title, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        for a_, b_ in quiet:
            if b_ - a_ >= 5:
                ax.axvspan(a_ - 0.5, b_ + 0.5, color='#2a7f62', alpha=0.08, lw=0)
        for x in (31, 33, 78):
            ax.axvline(x, color='k', lw=0.4, ls=':')
    axes[0].legend(fontsize=7, frameon=False, ncol=3, loc='lower right')
    for x, lab in ((31, 'operand written'), (78, 'root chooses the child operand')):
        axes[0].text(x + 1, 1.2e6, lab, fontsize=6, va='bottom')
    big = [q for q in quiet if q[1] - q[0] >= 5]
    if big:
        axes[1].text(big[0][0], 2, 'child regions, identical tokens:\n0 learned gates differ', fontsize=6)
    axes[1].set_xlabel('microtick', fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'footprint.pdf')
    fig.savefig(out / 'footprint.png', dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--skip-cut', action='store_true')
    p.add_argument('--cuts-from', type=Path, help="reuse the 'cuts' of an earlier gates.json (the search is ~35 min)")
    a = p.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    net = RL.LensNetwork.load()
    prov = RL.Provenance()
    graph = Graph(net)
    clean, corrupt = runs(net)
    assert clean.tokens[:13] == [t if i != OPERAND else clean.tokens[i] for i, t in enumerate(corrupt.tokens[:13])]
    report = dict(clean=CLEAN, corrupt=CORRUPT, program_sha256=prov.summary['program_sha256'],
                  clean_tokens=[D_name(t) for t in clean.tokens], corrupt_tokens=[D_name(t) for t in corrupt.tokens])
    print('runs', round(time.time() - t0), flush=True)

    # 1. Footprint
    rows, ever, first, ever_live = footprint(net, prov, clean, corrupt, graph)
    report['footprint'] = footprint_summary(prov, graph, rows, ever, first, ever_live)
    report['footprint_ticks'] = rows
    write_figure(rows, out)
    print('footprint', round(time.time() - t0), json.dumps({k: v for k, v in report['footprint'].items()
                                                              if k != 'by_component'}), flush=True)

    # 3. A compiled decision: the child's copy of the root's operand token t[13] into t[21].
    stacks = {k: wire_lines(k) for k in NETS}
    tick = COPY_AT * TPT + 1
    dec = {}
    for label, run in (('corrupt', corrupt), ('clean', clean)):
        dec[label] = decision(net, prov, graph, run, int(net.output_wires('t', COPY_AT)), tick,
                              int(graph.fw[net.port_index('t', 13)]), stacks)
    report['decision'] = dec
    print('decision', round(time.time() - t0), dec['corrupt']['cone_gates'], len(dec['corrupt']['path']), flush=True)

    # 2. Minimal gate-level cuts in block 2's V computation at the operand position (tick 33).
    if a.cuts_from:
        report['cuts'] = json.loads(a.cuts_from.read_text())['cuts']
    elif not a.skip_cut:
        cb, kb = clean.bank_at(V_TICK).copy(), corrupt.bank_at(V_TICK).copy()
        targets = np.concatenate([net.output_wires(k, (1, OPERAND)).ravel() for k in ('VT', 'VS')])
        cone, _ = graph.cone(targets)
        cw = graph.ow[cone]
        comp = np.array(prov.components)[prov.node_component[prov.wire_node[cw]]]
        mid = ~np.char.startswith(comp.astype(str), 'cache.write')
        diff = cb[cw] != kb[cw]
        cand = cw[mid & diff]
        quant = cw[mid & diff & (comp == 'kv.quant.V') & (prov.wire_elem[cw] >= 0)]
        by = defaultdict(int)
        for c in comp[mid & diff]:
            by[str(c)] += 1
        cuts = dict(tick=V_TICK, cone_gates=int(len(cone)), cone_mid_tick=int(mid.sum()),
                    candidates=int(len(cand)), candidates_by_component=dict(by),
                    quant_outputs_differing=int(len(quant)))
        twelve = D.NUM + 12
        for direction, src, dst, goal in (
                ('repair', clean, corrupt, lambda lg: int(np.argmax(lg)) == twelve),
                ('break', corrupt, clean, lambda lg: int(np.argmax(lg)) != twelve)):
            for scope, pool in (('quant_outputs', quant), ('v_cone', cand)):
                print(direction, scope, len(pool), flush=True)
                best, rec = search_cut(net, prov, graph, src, dst, V_TICK, pool, goal)
                if best is None:
                    cuts[f'{direction}_{scope}'] = rec
                    continue
                banks = dict(clean=cb, corrupt=kb)
                gs = describe_gates(net, prov, graph, best, banks)
                for g in gs:
                    g['index'] = element_index(prov, g['wire'])
                pat = RL.patch_from(src.bank_at(V_TICK), best)
                rec.update(size=len(best), gates=gs, downstream=downstream(net, prov, graph, dst, V_TICK, pat, src))
                cuts[f'{direction}_{scope}'] = rec
                print(' ', direction, scope, rec['size'], rec['one_minimal'], rec['downstream']['argmax'],
                      round(time.time() - t0), flush=True)
        report['cuts'] = cuts
    plen = len(D.prompt(CLEAN))
    for k, rec in report.get('cuts', {}).items():
        if isinstance(rec, dict) and 'downstream' in rec:
            src = report['clean_tokens'] if k.startswith('repair') else report['corrupt_tokens']
            rec['downstream']['equals_source_after_prompt'] = rec['downstream']['tokens'][plen:] == src[plen:]
    report['seconds'] = round(time.time() - t0, 1)
    (out / 'gates.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


if __name__ == '__main__':
    main()
