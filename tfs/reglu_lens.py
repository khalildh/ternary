"""Exact interpretability for the recurrent ReGLU toy (docs/reglu_lens.md).

Python, not tern: it drives the existing NumPy/ctypes lowering (tfs/lower_reglu.py), the packed .npz archives and a C
wire-bank executor (tfs/reglu_lens.c), none of which tern can load or call.

Provenance   every wire of the 5.9M-gate program labeled with the source tensor op it was lowered from (the line of
             tfs/recurrent_actor.py compile_graph, the arithmetic circuit of tfs/lower_arithmetic.py, the element of
             the op's output tensor) and a kind: learned (reads trained weights), model (weight-free transformer
             arithmetic: RoPE, softmax, quantizers, residual adds) or compiled (clock, actor controller, phase, cache
             addressing / writes, the skill). Recovered by rebuilding the three lowerings with recorders; the rebuilt
             program must hash to manifest.json's program_sha256, so the labels describe the shipped program.
Traces       LensRun: Run (tfs/recurrent_actor.py) on a C executor that returns every wire, with patches (wire, value)
             at chosen microticks, state snapshots per tick (sparse diffs) and wire diffs per tick on request.
Attribution  attribute(): an exact backward decomposition of one wire into leaves (state inputs, constant cells),
             each gate linear in one factor with the other held at its value; the parts sum to the value exactly.

    python -m tfs.reglu_lens provenance [--mode inline]     # build/reglu_lens/<mode>/provenance.npz + nodes.json
"""
import argparse
import ctypes
import functools
import hashlib
import json
import linecache
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from ternary.paths import ROOT

OUT = ROOT / 'build' / 'reglu_lens'
WEIGHTS = ROOT / 'examples' / 'weights' / 'recurrent_reglu'
_WT = Path(os.environ.get('REGLU_LENS_WORKTREES', ROOT.parent if ROOT.parent.name == 'worktrees'
                          else ROOT / '.claude' / 'worktrees'))
# The build inputs of PR #379 / #381 (checkpoint, actor data, clock and phase nets, arithmetic nets). They are local
# build products, not in git; override each with REGLU_LENS_<NAME>.
SOURCES = dict(
    checkpoint=_WT / 'codex-actors-midlayer-skills/build/actor_mid_final/trained/step_06000',
    data=_WT / 'codex-actors-midlayer-skills/build/actor_mid_final/data',
    clock=_WT / 'codex-compiled-actor-clock/build/compiled_clock/nets',
    phase=_WT / 'codex-recurrent-actor-network/build/recurrent_actor/evaluation/phase',
    arithmetic=_WT / 'codex-recurrent-arithmetic/build/recurrent_arithmetic/nets',
)


def source(name):
    return Path(os.environ.get('REGLU_LENS_' + name.upper(), SOURCES[name]))


# ----------------------------------------------------------------------------------------------------- provenance
# compile_graph variable -> (component, kind). Kinds: learned = reads trained weights; model = the transformer's
# weight-free arithmetic; compiled = runtime (clock, actor controller, phase, cache addressing/writes, skill).
COMPONENTS = {
    'regs': ('actor.regs', 'compiled'), 'read': ('actor.control_read', 'compiled'),
    'dec': ('clock.decision', 'compiled'), 'ph': ('phase', 'compiled'), 'block_enable': ('phase', 'compiled'),
    'candidate': ('actor.control', 'compiled'), 'live': ('actor.control', 'compiled'),
    'newctx': ('actor.latch', 'compiled'), 'skillout': ('skill.add', 'compiled'),
    'delivered': ('skill.result_port', 'compiled'), 'delta': ('skill.projection', 'compiled'),
    'skillvec': ('skill.observe', 'compiled'), 'skillphase': ('phase', 'compiled'),
    'weight': ('weights.select', 'learned'), 'scale': ('weights.select', 'learned'),
    'gain': ('weights.select', 'learned'), 'embedded': ('embed', 'learned'),
    'h': ('attn.norm', 'learned'), 'qkv': ('attn.qkv', 'learned'), 'q': ('attn.rope_q', 'model'),
    'k': ('attn.rope_k', 'model'), 'v': ('attn.v', 'model'), 'writegate': ('cache.address', 'compiled'),
    'z': ('kv.quant', 'model'), 'unit': ('kv.quant', 'model'), 'levels': ('kv.quant', 'model'),
    'new': ('cache.write', 'compiled'), 'caches': ('cache.read', 'compiled'),
    'dots': ('attn.dots', 'model'), 'scores': ('attn.scores', 'model'), 'mask': ('attn.mask', 'compiled'),
    'mx': ('attn.softmax', 'model'), 'exp': ('attn.softmax', 'model'), 'probs': ('attn.softmax', 'model'),
    'pw': ('attn.mix', 'model'), 'attended': ('attn.mix', 'model'), 'quant': ('attn.quant', 'model'),
    'projected': ('attn.o', 'learned'), 'xm': ('attn.residual', 'model'), 'norm': ('ffn.norm', 'learned'),
    'pp': ('ffn.xy', 'learned'), 'codes': ('ffn.codes', 'model'), 'pair': ('ffn.pair', 'model'),
    'block': ('ffn.cube', 'learned'), 'final': ('final.norm', 'learned'), 'logits': ('unembed', 'learned'),
    'pending': ('skill.pending', 'compiled'),
}
SKILL_INJECT = ('skill.inject', 'compiled')   # the line adding the projected skill result to block 3's input


@functools.lru_cache(maxsize=None)
def _statements(filename, function):
    """Leaf statements (lineno, col, end_lineno, end_col, node) of `function` in `filename`, innermost last."""
    import ast
    tree = ast.parse(Path(filename).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    out = []
    for n in ast.walk(fn):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.Expr, ast.Return)):
            out.append((n.lineno, n.col_offset, n.end_lineno, n.end_col_offset, n))
        elif isinstance(n, ast.For):   # ops built in a loop header: label by the variable they read
            i = n.iter
            out.append((i.lineno, i.col_offset, i.end_lineno, i.end_col_offset, i))
    return out


def _statement(frame):
    """The innermost statement of frame's function that contains the executing instruction (an ast node)."""
    code = frame.f_code
    try:
        pos = list(code.co_positions())[frame.f_lasti // 2]
        line, col = pos[0], pos[2] or 0
    except Exception:
        line, col = frame.f_lineno, 0
    best = None
    for a, b, c, d, n in _statements(code.co_filename, code.co_name):
        if (a, b) <= (line, col) <= (c, d) and (best is None or (a, b) >= best[:2]):
            best = (a, b, n)
    return best[2] if best else None


def _variable(stmt, frame):
    """The name a statement assigns: x=..., a,b=..., g.outputs[<key evaluated in frame>]=..., x[...]=..."""
    import ast
    if isinstance(stmt, ast.Assign):
        t = stmt.targets[0]
    elif isinstance(stmt, ast.AugAssign):
        t = stmt.target
    else:
        names = [n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id in COMPONENTS]
        return names[0] if names else None
    if isinstance(t, ast.Tuple):
        t = t.elts[0]
    if isinstance(t, ast.Subscript):
        if ast.unparse(t.value) == 'g.outputs':
            try:
                return 'out.' + str(eval(compile(ast.Expression(t.slice), '<key>', 'eval'), {}, dict(frame.f_locals)))
            except Exception:
                return 'out.' + ast.unparse(t.slice)
        t = t.value
    return t.id if isinstance(t, ast.Name) else None


def _recording_graph(base, describe):
    class Recording(base):
        def __init__(self):
            super().__init__()
            self.labels = []

        def op(self, op, *inputs, **attrs):
            name = super().op(op, *inputs, **attrs)
            self.labels.append(describe(sys._getframe(1)))
            return name
    return Recording


def _describe_compile(frame):
    chain = []
    outer = None
    while frame is not None:
        if frame.f_code.co_filename.endswith('recurrent_actor.py'):
            if frame.f_code.co_name == 'compile_graph':
                outer = frame
                break
            chain.append(frame.f_code.co_name)
        frame = frame.f_back
    if outer is None:
        return dict(var='?', line=0, text='', helpers=[])
    import ast
    stmt = _statement(outer)
    text = ast.unparse(stmt) if stmt is not None else ''
    var = (_variable(stmt, outer) if stmt is not None else None) or '?'
    loc = outer.f_locals
    extra = {k: loc[k] for k in ('prefix', 'suffix') if isinstance(loc.get(k), str)}
    if var in ('weight', 'scale', 'gain'):
        # dict comprehensions are inlined in 3.12+, a separate frame in 3.11: look for the key there.
        f = sys._getframe(0)
        while f is not None and f is not outer:
            if f.f_code.co_name in ('<dictcomp>', '<listcomp>') and isinstance(f.f_locals.get('k'), str):
                extra['k'] = f.f_locals['k']
            f = f.f_back
        if 'k' not in extra and isinstance(loc.get('k'), str):
            extra['k'] = loc['k']
    return dict(var=var, line=stmt.lineno if stmt is not None else outer.f_lineno, text=text[:160], helpers=[c for c in reversed(chain)], **extra)


def _component(label, mode):
    var = label['var']
    if var.startswith('out.'):
        key = var[4:]
        if key in ('KT', 'KS', 'VT', 'VS'):
            return 'cache.write.' + key, 'compiled'
        if key == 'x':
            return 'state.x', 'compiled'
        return 'state.' + key, 'compiled'
    if var == 'block' and 'D.CUT' in label['text']:
        return SKILL_INJECT
    comp, kind = COMPONENTS.get(var, ('other.' + var, 'compiled'))
    if var in ('weight', 'scale', 'gain') and 'k' in label:
        comp = f"weights.{label['k']}"
    if var in ('z', 'unit', 'levels') and 'prefix' in label:
        comp = comp + '.' + label['prefix']
    if var in ('new', 'caches') and 'prefix' in label:
        comp = comp + '.' + label['prefix'] + label.get('suffix', '')
    return comp, kind


def _describe_arith(frame):
    sub = []
    node = None
    while frame is not None:
        name = frame.f_code.co_filename
        if name.endswith('lower_arithmetic.py'):
            if frame.f_code.co_name == 'lower':
                node = frame.f_locals.get('node')
                break
            if frame.f_code.co_name not in ('op', 'c', 'net', 'reshape', 'mul', 'add', 'maximum', 'expand',
                                            'magnitude', 'maxrow', 'sumrow', 'positive'):
                sub.append(frame.f_code.co_name)
        elif name.endswith('arithmetic_circuits.py') and frame.f_code.co_name == 'bind':
            sub.append('circuit:' + Path(frame.f_locals['self'].path).name if hasattr(frame.f_locals['self'], 'path')
                       else 'circuit')
        frame = frame.f_back
    return dict(source=node['name'] if node else None, sub='/'.join(reversed(sub)))


def rebuild(mode='inline'):
    """Rebuild the base graph (PR #379) and the arithmetic graph (PR #381) with recorders.
    Returns (arithmetic graph, per-arithmetic-node label dicts)."""
    from tern import intref_hybrid_decode as HD
    from . import actor_mid_data as D
    from . import recurrent_actor as RA
    from . import lower_arithmetic as LA
    from .actor_mid import Skill
    from .region import Nets as Actors
    from .compiled_clock import Nets
    from .arithmetic_circuits import load
    from . import arithmetic_circuits as AC
    from .tensor_recurrence import Graph
    for k in SOURCES:
        if not source(k).exists():
            raise FileNotFoundError(f'provenance needs {k} at {source(k)} (REGLU_LENS_{k.upper()})')
    cfg, params = HD.load_params(source('checkpoint'))
    actors = Actors(source('data') / 'actors', D.V)
    skill = Skill(source('data'))
    clocks = Nets(source('clock'))
    saved = RA.Graph, LA.Graph
    # Circuit objects need their directory name for the label.
    nets = load(source('arithmetic'))
    for name, net in nets.items():
        net.path = name
    try:
        RA.Graph = _recording_graph(Graph, _describe_compile)
        base = RA.compile_graph(cfg, params, actors, skill, clocks, source('phase'), mode)
        LA.Graph = _recording_graph(Graph, _describe_arith)
        arith = LA.lower(base, nets)
    finally:
        RA.Graph, LA.Graph = saved
    base_labels = {}
    for node, label in zip(base.nodes, base.labels):
        comp, kind = _component(label, mode)
        base_labels[node['name']] = dict(label, component=comp, kind=kind, op=node['op'])
    labels = []
    for node, rec in zip(arith.nodes, arith.labels):
        b = base_labels.get(rec['source'], dict(component='?', kind='compiled', var='?', line=0, op='?'))
        labels.append(dict(component=b['component'], kind=b['kind'], var=b['var'], line=b['line'],
                           base=rec['source'], base_op=b['op'], sub=rec['sub'], op=node['op']))
    return base, arith, labels


def program_digest(program):
    """packed_reglu.program_digest of an unpacked program dict."""
    h = hashlib.sha256()
    for k, a in sorted(program.items()):
        h.update(json.dumps([k, a.dtype.str, list(a.shape)]).encode() + b'\n')
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def build_provenance(mode='inline', out=None, progress=False):
    """Lower the rebuilt graph with provenance, check the program hash against manifest.json, and write the sidecar:
    provenance.npz (wire_node: arithmetic node per final wire, -1 input, -2 constant; wire_elem: flat index in that
    node's output tensor, -1 internal) and nodes.json (one label per node)."""
    from .lower_reglu import lower
    from .arithmetic_circuits import load
    out = Path(out or OUT / mode)
    _, arith, labels = rebuild(mode)
    prov = {}
    net = lower(arith, load(source('arithmetic'))['div63'].program, progress=progress, provenance=prov)
    digest = program_digest(net.program)
    manifest = json.loads((WEIGHTS / 'manifest.json').read_text())
    expected = manifest['artifacts'][mode]['program_sha256']
    if digest != expected:
        raise AssertionError(f'rebuilt {mode} program {digest} != manifest {expected}: labels would not apply')
    retained = prov['retained']
    nw = len(retained)
    old_to_new = np.full(int(retained[-1]) + 1, -1, np.int64)
    old_to_new[retained] = np.arange(nw)
    spans = prov['spans']
    p = net.program
    wire_node = np.full(nw, -2, np.int32)              # constants unless a gate output or input
    wire_node[p['fw']] = -1
    gates = p['ow']
    owner = np.searchsorted(spans[:, 1], retained[gates], side='right')
    ok = (owner < len(spans)) & (spans[np.minimum(owner, len(spans) - 1), 0] <= retained[gates])
    if not np.all(ok):
        raise AssertionError('a gate was allocated outside every source node span')
    wire_node[gates] = owner
    wire_elem = np.full(nw, -1, np.int32)
    shapes = []
    for i, y in enumerate(prov['outputs']):
        parts = y if isinstance(y, tuple) else (y,)
        shapes.append([list(np.shape(a)) for a in parts])
        offset = 0
        for a in parts:
            a = np.asarray(a).ravel()
            new = old_to_new[np.minimum(a, len(old_to_new) - 1)]
            new[a >= len(old_to_new)] = -1
            mine = (new >= 0) & (wire_node[np.maximum(new, 0)] == i)
            wire_elem[new[mine]] = (offset + np.flatnonzero(mine)).astype(np.int32)
            offset += a.size
    nodes = [dict(l, shape=s, name=arith.nodes[i]['name']) for i, (l, s) in enumerate(zip(labels, shapes))]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'provenance.npz', wire_node=wire_node, wire_elem=wire_elem)
    gate_nodes = wire_node[gates]
    comp_of = np.array([n['component'] for n in nodes])
    good = np.array([c != '?' and not c.startswith('other.') for c in comp_of])
    labeled = int(good[gate_nodes].sum())
    kinds = defaultdict(int)
    comps = defaultdict(int)
    for n, c in zip(*np.unique(gate_nodes, return_counts=True)):
        kinds[nodes[n]['kind']] += int(c)
        comps[nodes[n]['component']] += int(c)
    summary = dict(mode=mode, program_sha256=digest, matches_manifest=True, gates=int(len(gates)), wires=int(nw),
                   gates_with_node=int(len(gates)), gates_labeled=labeled, coverage=labeled / len(gates),
                   gates_with_element=int(np.sum(wire_elem[gates] >= 0)), by_kind=dict(kinds),
                   by_component=dict(sorted(comps.items(), key=lambda kv: -kv[1])),
                   source_nodes=len(nodes), inputs=int(len(p['fw'])),
                   constants=int(nw - len(gates) - len(p['fw'])))
    (out / 'nodes.json').write_text(json.dumps(dict(summary=summary, nodes=nodes,
                                                    layout=net.layout, observers=net.observer_layout)) + '\n')
    return summary


class Provenance:
    """The sidecar of build_provenance: label(wire), node / kind / component arrays per wire."""

    def __init__(self, mode='inline', directory=None):
        d = Path(directory or OUT / mode)
        with np.load(d / 'provenance.npz') as z:
            self.wire_node = z['wire_node']
            self.wire_elem = z['wire_elem']
        meta = json.loads((d / 'nodes.json').read_text())
        self.summary, self.nodes = meta['summary'], meta['nodes']
        self.layout, self.observers = meta['layout'], meta['observers']
        self.components = sorted({n['component'] for n in self.nodes})
        cid = {c: i for i, c in enumerate(self.components)}
        self.node_component = np.array([cid[n['component']] for n in self.nodes], np.int32)
        self.node_kind = np.array([n['kind'] for n in self.nodes])
        # Input wires: label by state port; the feedback order is the layout order.
        self.port_of_input = []
        for k, v in sorted(self.layout.items(), key=lambda kv: kv[1]['start']):
            self.port_of_input.extend([(k, i) for i in range(v['stop'] - v['start'])])

    def component_of(self, wires):
        """Component name per wire ('state:<port>' for inputs, 'const' for constant cells)."""
        n = self.wire_node[np.asarray(wires)]
        return np.where(n >= 0, np.array(self.components + ['', ''])[np.where(n >= 0, self.node_component[np.maximum(n, 0)], -1)],
                        np.where(n == -1, 'input', 'const'))

    def kind_of(self, wires):
        n = self.wire_node[np.asarray(wires)]
        return np.where(n >= 0, self.node_kind[np.maximum(n, 0)], np.where(n == -1, 'state', 'const'))

    def label(self, wire, fw_index=None):
        n = int(self.wire_node[wire])
        if n == -2:
            return 'const'
        if n == -1:
            if fw_index is None:
                return 'state'
            port, i = self.port_of_input[fw_index]
            shape = self.layout[port]['shape']
            return f'state.{port}[{",".join(map(str, np.unravel_index(i, shape))) if shape else ""}]'
        node = self.nodes[n]
        e = int(self.wire_elem[wire])
        where = ''
        if e >= 0:
            offset = 0
            for shape in node['shape']:
                size = int(np.prod(shape)) if shape else 1
                if e < offset + size:
                    where = '[' + ','.join(map(str, np.unravel_index(e - offset, shape))) + ']' if shape else '[]'
                    break
                offset += size
        sub = f" ({node['sub']})" if node['sub'] else ''
        return f"{node['component']}{where} {node['kind']} {node['name']}:{node['op']}{sub} L{node['line']}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('provenance')
    q.add_argument('--mode', default='inline', choices=['inline', 'token', 'zero'])
    q.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    if a.cmd == 'provenance':
        print(json.dumps(build_provenance(a.mode, a.out, progress=False), indent=1))


if __name__ == '__main__':
    main()
