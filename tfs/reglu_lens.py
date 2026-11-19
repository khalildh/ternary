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
    arithmetic=OUT / 'arithmetic',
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
    if not source('arithmetic').exists() and 'REGLU_LENS_ARITHMETIC' not in os.environ:
        AC.export(source('arithmetic'))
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
    return write_provenance(net, arith, labels, prov, out, mode=mode, expected_digest=expected)


def write_provenance(net, arith, labels, prov, out, *, mode, expected_digest):
    """Bind lowering provenance to an explicit program digest, including new builds.

    The caller must obtain expected_digest from its own exported artifact;
    build_provenance still checks the immutable shipped manifest first.
    """
    out = Path(out)
    digest = program_digest(net.program)
    if digest != expected_digest:
        raise AssertionError('provenance and requested program differ')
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
    shipped = json.loads((WEIGHTS / 'manifest.json').read_text())['artifacts'].get(mode, {})
    summary = dict(mode=mode, program_sha256=digest, matches_manifest=digest == shipped.get('program_sha256'), gates=int(len(gates)), wires=int(nw),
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


# ------------------------------------------------------------------------------------------- executor and traces
@functools.lru_cache(maxsize=1)
def _library():
    src = Path(__file__).with_name('reglu_lens.c')
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    directory = ROOT / 'build' / 'reglu_lens_c'
    directory.mkdir(parents=True, exist_ok=True)
    lib = directory / (tag + '.so')
    if not lib.exists():
        fd, name = tempfile.mkstemp(suffix='.so', dir=directory)
        os.close(fd)
        tmp = Path(name)
        try:
            subprocess.run(['clang', '-O3', '-std=c11', '-fPIC', '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                            str(src), '-o', str(tmp)], check=True)
            tmp.replace(lib)
        finally:
            tmp.unlink(missing_ok=True)
    from .packed_reglu import U32, U8, I64
    fn = ctypes.CDLL(str(lib)).lens_eval
    fn.argtypes = [ctypes.c_int64] * 4 + [U32, I64, U32, U32, U32, U32, U8, U32, U32, U8, I64, ctypes.c_int64, U32, I64,
                                          I64, I64]
    fn.restype = ctypes.c_int
    return fn


from .packed_reglu import PackedNetwork as _Packed  # noqa: E402
from .recurrent_actor import Run as _Run  # noqa: E402


class LensNetwork(_Packed):
    """A PackedNetwork whose step keeps every wire (self.bank) and applies patches: {tick: [(wire, value), ...]}.
    Ticks count evaluations from 1 (Run.ticks after the call). Results equal PackedNetwork's bit for bit."""

    def __init__(self, p):
        super().__init__(p)
        q = self.packed
        self.nw = int(q['wire_count'][0])
        self.nf = len(q['fw'])
        self.bank = np.zeros(self.nw, np.int64)
        self.patches = {}
        self.calls = 0
        self.on_step = None
        self._yw = q['yw'].astype(np.int64)
        self._gate_cache = None

    @classmethod
    def load(cls, path=None, mode='inline'):
        if path is None:
            from .reglu_weights import ensure
            path = ensure(modes=[mode]) / f'{mode}.npz'
        return super().load(path)

    def evaluate(self, flat, patches=()):
        """One microtick: every wire of the program for input state `flat`, with patches. Returns the bank."""
        from .packed_reglu import U32, I64
        flat = np.ascontiguousarray(flat, dtype=np.int64)
        if flat.shape != (self.nf,):
            raise ValueError('State ABI shape')
        patches = sorted(dict(patches).items())
        pw = np.array([w for w, _ in patches], np.uint32)
        pv = np.array([v for _, v in patches], np.int64)
        failed = np.zeros(1, np.int64)
        q = self.packed
        status = _library()(self.nw, self.nf, len(q['ow']), len(q['constant_index']), *self.ptrs[:10],
                            flat.ctypes.data_as(I64), len(pw), pw.ctypes.data_as(U32), pv.ctypes.data_as(I64),
                            self.bank.ctypes.data_as(I64), failed.ctypes.data_as(I64))
        if status:
            raise ArithmeticError(f'ReGLU overflow {status} at gate {int(failed[0])}')
        return self.bank

    def step(self, flat):
        self.calls += 1
        bank = self.evaluate(flat, self.patches.get(self.calls, ()))
        if self.on_step is not None:
            self.on_step(self.calls, flat, bank)
        return bank[self._yw]

    # flat feedback vector <-> typed state dict (the layout order is the feedback order)
    def flat(self, state):
        return np.concatenate([np.asarray(state[k], np.int64).ravel() for k in self.initial])

    def typed(self, flat):
        return {k: np.asarray(flat[v['start']:v['stop']]).astype(v['dtype']).reshape(v['shape'])
                for k, v in self.layout.items()}

    def port_index(self, port, index=None):
        """Flat state indices of a state port (optionally indexed like the port's tensor, e.g. (2, 5))."""
        v = self.layout[port]
        idx = np.arange(v['start'], v['stop']).reshape(v['shape'])
        return idx if index is None else idx[index]

    def output_wires(self, port, index=None):
        """Output wires (the next state) of a state port."""
        return self._yw[self.port_index(port, index)]

    def observer_wires(self, name, index=None):
        v = self.observer_layout[name]
        idx = np.arange(v['start'], v['stop']).reshape(v['shape'])
        return self._yw[idx if index is None else idx[index]]

    def gates(self):
        """(arrays, L, G) for every gate of the last evaluate(): its two affine values, recomputed from self.bank."""
        q = self.packed
        if self._gate_cache is None:
            def signs(side):
                bits = np.unpackbits(q[side + 'c_sign'], bitorder='little', count=int(q[side + 'c_length'][0]))
                return 1 - 2 * bits.astype(np.int64)
            self._gate_cache = dict(ow=q['ow'].astype(np.int64), lp=q['lp'].astype(np.int64), li=q['li'].astype(np.int64),
                                    lc=signs('l'), gp=q['gp'].astype(np.int64), gi=q['gi'].astype(np.int64), gc=signs('g'))
        c = self._gate_cache
        out = {}
        for side in ('l', 'g'):
            terms = c[side + 'c'] * self.bank[c[side + 'i']]
            ptr = c[side + 'p']
            sums = np.zeros(len(ptr) - 1, np.int64)
            nonempty = ptr[1:] > ptr[:-1]
            if len(terms):
                sums[nonempty] = np.add.reduceat(terms, ptr[:-1][nonempty])
            out[side] = sums
        return c, out['l'], out['g']


class LensRun(_Run):
    """Run on a LensNetwork that records, per tick: the sparse diff of the feedback state, the number of changed wires
    per source node (with a Provenance) and, for ticks in `keep_wires`, the changed wires and their values."""

    def __init__(self, net, patches=None, provenance=None, keep_wires=(), trace=True):
        super().__init__(net, trace=trace)
        net.patches = dict(patches or {})
        net.calls = 0
        self.prov = provenance
        self.keep = set(keep_wires)
        self.flat0 = None
        self.first_tick = 1
        self.state_diffs = []          # per tick: (indices, values) of the input state that differ from tick-1's
        self.node_changes = []         # per tick: changed wires per source node (vs the previous tick's bank)
        self.wire_diffs = {}           # tick -> (indices, values)
        self.changed = []              # per tick: changed wires in total
        self._prev_flat = None
        self._prev_bank = None
        net.on_step = self._record

    def _record(self, tick, flat, bank):
        flat = np.array(flat, np.int64)
        if self._prev_flat is None:
            self.flat0 = flat.copy()
            self.first_tick = tick
            self.state_diffs.append((np.zeros(0, np.int64), np.zeros(0, np.int64)))
        else:
            d = np.flatnonzero(flat != self._prev_flat)
            self.state_diffs.append((d, flat[d]))
        self._prev_flat = flat
        if self._prev_bank is None:
            changed = np.arange(len(bank))
            self._prev_bank = bank.copy()
        else:
            changed = np.flatnonzero(bank != self._prev_bank)
            self._prev_bank[changed] = bank[changed]
        self.changed.append(len(changed))
        if self.prov is not None:
            n = self.prov.wire_node[changed]
            self.node_changes.append(np.bincount(n[n >= 0], minlength=len(self.prov.nodes)).astype(np.int32))
        if tick in self.keep:
            self.wire_diffs[tick] = (changed.astype(np.uint32), bank[changed].copy())

    def flat_at(self, tick):
        """The feedback state that was the input of microtick `tick` (1-based, absolute)."""
        flat = self.flat0.copy()
        for d, v in self.state_diffs[1:tick - self.first_tick + 1]:
            flat[d] = v
        return flat

    def bank_at(self, tick, patches=None):
        """Every wire of microtick `tick`, recomputed exactly from the recorded state (and that tick's patches)."""
        net = self.graph
        p = net.patches.get(tick, ()) if patches is None else patches
        return net.evaluate(self.flat_at(tick), p).copy()


def replay(net, flat, tick, patches=None, ticks=None, provenance=None, keep_wires=()):
    """A run whose input at microtick `tick` is `flat` (from LensRun.flat_at), continued until the stop handshake or
    for `ticks` microticks. Patches use absolute ticks. Returns the LensRun."""
    r = LensRun(net, patches=patches, provenance=provenance, keep_wires=keep_wires)
    r.state = net.typed(flat)
    r.ticks = tick - 1
    net.calls = tick - 1
    budget = int(r.state['budget'][0])
    n = ticks if ticks is not None else budget * net.meta['ticks_per_token'] + 1 - (tick - 1)
    for _ in range(max(n, 0)):
        obs = r.tick()
        if ticks is None and obs['stopped'][0]:
            break
    return r


def feedback(net, flat, tick, n, patches=None):
    """The raw recurrence without the Run shell: n microticks from input `flat` at absolute `tick`, each output's
    state prefix narrowed per port dtype and fed back. Returns the n next states (flat int64 vectors)."""
    net.patches = dict(patches or {})
    net.calls = tick - 1
    net.on_step = None
    states = []
    for _ in range(n):
        out = net.step(flat)
        flat = net.flat(net.typed(out[:net.nf]))
        states.append(flat)
    return states


def fresh(net, prompt, patches=None, provenance=None, keep_wires=(), limit=None, state_edits=None):
    """A fresh LensRun of `prompt` (token ids). state_edits: {tick: {flat index: value}} written into the input
    state before that microtick (an intervention on the state rather than on a wire)."""
    r = LensRun(net, patches=patches, provenance=provenance, keep_wires=keep_wires)
    if state_edits:
        tick_fn = r.tick

        def tick():
            edits = state_edits.get(r.ticks + 1)
            if edits:
                flat = net.flat(r.state)
                for i, v in edits.items():
                    flat[i] = v
                r.state = net.typed(flat)
            return tick_fn()
        r.tick = tick
    r.run(prompt, net.meta['capacity'] if limit is None else limit)
    return r


def state_equal(a, b):
    return set(a.state) == set(b.state) and all(
        a.state[k].dtype == b.state[k].dtype and np.array_equal(a.state[k], b.state[k]) for k in a.state)


def finish_ticks(run):
    """{position: tick}: the finish microtick of position p's forward pass (its logits choose the token at p+1)."""
    return {p['at'] - 1: p['tick'] for p in run.phases if p['finish']}


def gate_wires(net, prov, nodes, outputs_only=False):
    """Gate output wires of the given source nodes (indices into prov.nodes)."""
    ow = net.packed['ow'].astype(np.int64)
    w = ow[np.isin(prov.wire_node[ow], np.asarray(list(nodes)))]
    return w[prov.wire_elem[w] >= 0] if outputs_only else w


def component_nodes(prov, component):
    """Source nodes whose component is `component` or starts with `component.`."""
    return [i for i, n in enumerate(prov.nodes) if n['component'] == component or n['component'].startswith(component + '.')]


def element_wires(prov, node):
    """{flat element index: wire} for the output elements that source node `node` computes itself (elements that
    alias another op's wire, a state input or a constant are absent)."""
    w = np.flatnonzero(prov.wire_node == node)
    e = prov.wire_elem[w]
    return dict(zip(e[e >= 0].tolist(), w[e >= 0].tolist()))


def patch_from(bank, wires):
    """Patches setting `wires` to their values in another run's bank (activation patching)."""
    return [(int(w), int(bank[w])) for w in wires]


# ----------------------------------------------------------------------------------------------------- attribution
def attribute(net, target, stop=None, prov=None):
    """Exact decomposition of wire `target` of the last evaluated bank (net.bank) into leaf terms.

    Convention: every gate is v = L * ReLU(G), linear in one factor when the other is held at its value.
      - G <= 0: v = 0, nothing is passed on.
      - G reads only constant cells (a constant times data): pass through L, input j gets ReLU(G) * sign_j.
      - L reads only constant cells (a ReLU, a constant times a ReLU), or both sides change and |L| <= 1 (a 0/1
        selector times data): hold L, pass through G (G > 0 so ReLU(G) = G): input j of G gets L * sign_j.
      - otherwise (a product of two changing values, e.g. q * k): hold ReLU(G), pass through L: input j of L gets
        ReLU(G) * sign_j.
    Through a step function (a comparison, a bit of a rounding shift) every path is held at a saturated ReLU, so
    a rounded quotient ends in constant cells: start below the rounding (stop=, or a target such as a matmul's
    integer accumulator: reduction_gates) to see the data.
    Leaves are state input wires, constant cells (keyed by the gate that reads them, so a learned weight appears
    as a leaf of the op that uses it) and the wires in `stop`. sum(coefficient * value) over the leaves equals
    bank[target] exactly (Python integers; checked before returning).
    Returns dict(value, leaves={(wire, reader gate or -1): (coefficient, value)}, gates=gates crossed, through=
    {source node: sum of coefficient * value over the node's output elements crossed}) - `through` needs prov; it
    is how much of the linearized target passes the op's outputs, not a partition across ops."""
    import heapq
    c, L, G = net.gates()
    bank = net.bank
    ow = c['ow']
    if getattr(net, '_gate_of', None) is None:
        gate_of = np.full(net.nw, -1, np.int64)
        gate_of[ow] = np.arange(len(ow))
        net._gate_of = gate_of
        net._is_const = gate_of < 0
        net._is_const[net.packed['fw'].astype(np.int64)] = False
    gate_of, is_const = net._gate_of, net._is_const
    stop = set(int(w) for w in (stop if stop is not None else ()))
    adj = defaultdict(int)
    leaves = defaultdict(int)
    through = defaultdict(int)
    heap = []
    seen = set()
    lp, li, lc, gp, gi, gc = c['lp'], c['li'], c['lc'], c['gp'], c['gi'], c['gc']

    def push(w, coeff, reader):
        if coeff == 0:
            return
        w = int(w)
        g = int(gate_of[w])
        if w in stop or g < 0:
            leaves[(w, reader if is_const[w] else -1)] += coeff
            return
        adj[w] += coeff
        if g not in seen:
            seen.add(g)
            heapq.heappush(heap, -g)

    target = int(target)
    if target in stop or gate_of[target] < 0:
        leaves[(target, -1)] = 1
    else:
        push(target, 1, -1)
    crossed = 0
    while heap:
        i = -heapq.heappop(heap)
        w = int(ow[i])
        a = adj.pop(w, 0)
        if a == 0:
            continue
        crossed += 1
        if prov is not None and prov.wire_elem[w] >= 0:
            through[int(prov.wire_node[w])] += a * int(bank[w])
        g = int(G[i])
        if g <= 0:
            continue
        lval = int(L[i])
        lconst = np.all(is_const[li[lp[i]:lp[i + 1]]])
        gconst = np.all(is_const[gi[gp[i]:gp[i + 1]]])
        if not gconst and (lconst or -1 <= lval <= 1):
            for j in range(gp[i], gp[i + 1]):
                push(gi[j], a * lval * int(gc[j]), i)
        else:
            for j in range(lp[i], lp[i + 1]):
                push(li[j], a * g * int(lc[j]), i)
    out = {k: (coeff, int(bank[k[0]])) for k, coeff in leaves.items() if coeff and bank[k[0]]}
    total = sum(k * v for k, v in out.values())
    if total != int(bank[target]):
        raise AssertionError(f'attribution does not sum: {total} != {int(bank[target])}')
    return dict(value=int(bank[target]), leaves=out, gates=crossed, through=dict(through))


def output_stops(net, prov, components):
    """Output-element wires of every source node of the given components: a cut for attribute(stop=)."""
    nodes = [i for c in components for i in component_nodes(prov, c)]
    return set(gate_wires(net, prov, nodes, outputs_only=True).tolist())


def reduction_gates(net, prov, node, fanin):
    """Gate output wires of source node `node` whose left side has exactly `fanin` terms, e.g. the integer
    accumulators acc = sum_d codes[d] * W[t, d] of a 'linear' op (fanin = its input width)."""
    q = net.packed
    ow = q['ow'].astype(np.int64)
    n = np.diff(q['lp'].astype(np.int64))
    sel = (prov.wire_node[ow] == node) & (n == fanin)
    return ow[sel]


def boundary(net, prov, reader_kinds=('compiled',), source_kinds=('learned', 'model')):
    """Static learned-to-compiled boundary: for gates of reader_kinds, the input wires of source_kinds they read,
    as {(source component, reader component): number of edges}, plus the distinct source wires per component."""
    q = net.packed
    ow = q['ow'].astype(np.int64)
    kind = prov.node_kind
    comp = prov.node_component.astype(np.int64)
    K = len(prov.components)
    keys, ws = [], []
    for side in ('l', 'g'):
        ptr = q[side + 'p'].astype(np.int64)
        idx = q[side + 'i'].astype(np.int64)
        rnode = np.repeat(prov.wire_node[ow], np.diff(ptr))
        snode = prov.wire_node[idx]
        ok = (snode >= 0) & np.isin(kind[np.maximum(snode, 0)], source_kinds) & np.isin(kind[rnode], reader_kinds)
        keys.append(comp[snode[ok]] * K + comp[rnode[ok]])
        ws.append(idx[ok])
    keys, ws = np.concatenate(keys), np.concatenate(ws)
    out = {}
    for k, n in zip(*np.unique(keys, return_counts=True)):
        w = np.unique(ws[keys == k])
        out[(prov.components[k // K], prov.components[k % K])] = dict(edges=int(n), wires=int(len(w)),
                                                                      sample=w[:4].tolist())
    return out


def leaf_key(net, prov, key, by='component'):
    """Group name of a leaf (wire, reader): 'state.<port>' (by='element': with its index), the reading op's
    component for a constant ('const@<component>'), or the kind ('state', 'const@<kind>', or the wire's kind)."""
    w, reader = key
    n = int(prov.wire_node[w])
    if n == -1:
        if not hasattr(net, '_fw_index'):
            net._fw_index = {int(x): i for i, x in enumerate(net.packed['fw'])}
            net._ports = sorted(net.layout.items(), key=lambda kv: kv[1]['start'])
            net._starts = np.array([v['start'] for _, v in net._ports])
        i = net._fw_index[w]
        port, v = net._ports[int(np.searchsorted(net._starts, i, side='right')) - 1]
        if by == 'element':
            idx = np.unravel_index(i - v['start'], v['shape']) if v['shape'] else ()
            return f"state.{port}[{','.join(map(str, idx))}]"
        return 'state.' + port if by == 'component' else 'state'
    if n == -2:
        r = int(prov.wire_node[int(net.packed['ow'][reader])]) if reader >= 0 else -1
        if r < 0:
            return 'const'
        return 'const@' + (prov.nodes[r]['kind'] if by == 'kind' else prov.nodes[r]['component'])
    if by == 'kind':
        return prov.nodes[n]['kind']
    if by == 'element':
        return prov.label(w).split(' ')[0]
    return prov.nodes[n]['component']


def aggregate(net, prov, leaves, by='component'):
    """Sum leaf terms (coefficient * value) by component, kind or element; sorted by magnitude. The sums add up to
    the attributed value."""
    out = defaultdict(int)
    for key, (k, v) in leaves.items():
        out[leaf_key(net, prov, key, by)] += k * v
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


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
