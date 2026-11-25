"""The Z units' harness (docs/reglu_incircuit_learn.md, "The Z units"): the task generator, the labeler and the
training buffer are written in tern (tfs/tbuild/z.tern, on the tern ReGLU builder) and spliced into the unified tick;
this module is their Python side: the data the tern build reads (the compiled skill net, the codebook, the projection,
the agent's leaf pairs), the ROMs the executor holds (the TRAIN repair table, the agent's corpus rows), the splice of a
tern-built sub-program into the Python build, and the reference: the self-improve loop's batch for a step (its
pre-registered fuzzer, labeler and driver assembly).

Python: it exports data for the tern build, runs it (tern has no process builtin), splices its program into the Python
lowering, and is the reference the tern circuit is checked against.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from ternary.paths import ROOT
from . import actor_mid_data as D
from .reglu_block_ops import IV

SI = Path(__file__).resolve().parents[1].parent / 'reglu-selfimprove' / 'build' / 'reglu_selfimprove'
AGENT_DATA = SI / 'agent_data'
KINDS = ('leaf', 'delegate', 'nested', 'deep')
LEAF_SLOTS, REPAIR, T0 = 2, 4, 6000
SLOT_OF_ROW = [2, 2, 3, 3, 4, 4, 5, 5, 0, 0, 1, 1, 6, 6, 7, 7]   # the driver's batch: the repair pairs, then leaf, corpus


# ---------------------------------------------------------------- the data and the ROMs

def repair_table():
    """the self-improve loop's repair table (every actor-local conversation under the TRAIN tasks, in build_rows's
    order) as ROM rows (kind, a, b, book, depth), checked to hold TRAIN pairs only."""
    from . import reglu_selfimprove_loop as LP
    from . import reglu_selfimprove_spec as S
    table = LP.repair_table()
    train = {tuple(sorted(p)) for p in S.split()['train']}
    rom = []
    for (kind, a, b, book, *_), depth in table:
        assert tuple(sorted((a, b))) in train, (kind, a, b)        # SEALED / DEV are not in the ROM
        rom.append((KINDS.index(kind), a, b, book, depth))
    return table, np.array(rom, np.int64)


def corpus_roms(data=AGENT_DATA):
    """the agent's corpus rows: tokens, targets and the shift index (0, or s + 1 where the row's shift is the
    projection's row s; checked against the stored shifts)."""
    tok = np.load(data / 'train.tokens.npy').astype(np.int64)
    tgt = np.load(data / 'train.targets.npy').astype(np.int64)
    sh = np.load(data / 'train.shifts.npy').astype(np.int64)
    proj = np.load(data / 'projection.npy').astype(np.int64)
    si = np.zeros(tok.shape, np.int64)
    nz = np.argwhere(np.abs(sh).sum(-1) != 0)
    for r, p in nz:
        k = [s for s in range(31) if np.array_equal(sh[r, p], proj[s])]
        assert len(k) == 1, (r, p)
        si[r, p] = k[0] + 1
    rebuilt = np.where(si[..., None] > 0, proj[np.maximum(si - 1, 0)], 0)
    assert np.array_equal(rebuilt, sh)
    return tok, tgt, si


def export_bundle(d, data=AGENT_DATA):
    """the tern build's data as text (d/bundle.txt): the shape constants, the agent's leaf pairs, the codebook, the
    projection, the token ids, and the compiled skill net (its ops by depth, the values of its constant and position
    wires as the net's own runner gives them, its input and output wires)."""
    from . import region
    from .mid_skill_data import codebooks
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    skill = region.NumericCircuit(data / 'skill', D.V)
    net = skill.net
    v0 = net.inputs(np.zeros(1, np.int64))[:, 0]
    tok = np.load(data / 'train.tokens.npy')
    lines = [f'meta V {D.V} T {D.SEQ} D {D.WIDTH} NTABLE {len(repair_table()[1])} NPAIRS {len(tok) // 2}',
             'tok ' + ' '.join(f'{k} {v}' for k, v in dict(
                 BOS=D.BOS, ASK=D.ASK, GO=D.GO, PUBLISH=D.PUBLISH, RET=D.RET, RESULT=D.RESULT, DONE=D.DONE,
                 ERROR=D.ERROR, QEND=D.QEND, PAD=D.PAD, UNKNOWN=D.UNKNOWN, BOOK_A=D.BOOK_A, PLUS=D.PLUS, EQ=D.EQ,
                 DELEGATE=D.DELEGATE, NEST=D.NEST, DEEP=D.DEEP, NUM=D.NUM, LABEL=D.LABEL).items()),
             'leaves ' + ' '.join(map(str, np.load(data / 'leaf.pairs.npy').tolist())),
             'books ' + ' '.join(map(str, codebooks().reshape(-1).tolist())),
             'proj ' + ' '.join(map(str, np.load(data / 'projection.npy').astype(np.int64).reshape(-1).tolist())),
             f'skill_n {net.n}', 'skill_v0 ' + ' '.join(map(str, v0.tolist()))]
    for name, w in zip(net.fnames, net.fw):
        lines.append(f'skill_in {name} {int(w)}')
    for name, w in net.names.items():
        lines.append(f'skill_out {name} {w}')
    for dd in range(1, net.depth + 1):
        w, (lr, lw, lc), (gr, gw, gc), _ = net.by_depth[dd]
        for j in range(len(w)):
            L = [f'{int(a)} {int(c)}' for a, c in zip(lw[lr == j], lc[lr == j])]
            G = [f'{int(a)} {int(c)}' for a, c in zip(gw[gr == j], gc[gr == j])]
            lines.append(f'op {int(w[j])} {len(L)} {" ".join(L)} {len(G)} {" ".join(G)}'.replace('  ', ' '))
    (d / 'bundle.txt').write_text('\n'.join(lines) + '\n')
    return d / 'bundle.txt'


# ---------------------------------------------------------------- building and splicing the tern sub-programs

Z_TERN = ROOT / 'tfs' / 'tbuild' / 'z.tern'


def build(part, out, data=AGENT_DATA, compiled=True):
    """the tern build of a Z sub-circuit (part 'S': the generator's addresses; 'U': the labeler and the copy),
    cached by the source and the bundle."""
    from .tbuild.harness import load_dir, load_layout, run_tern
    out = Path(out)
    bundle = export_bundle(out / 'data', data)
    key = hashlib.sha256(Z_TERN.read_bytes() + bundle.read_bytes() + part.encode()).hexdigest()[:16]
    d = out / f'{part}-{key}'
    if not (d / 'layout.txt').exists():
        d.mkdir(parents=True, exist_ok=True)
        log = run_tern(Z_TERN, [bundle, part, d], compiled=compiled)
        (d / 'build.log').write_text(log)
    return load_dir(d), load_layout(d)


def splice(L, prog, layout, inputs):
    """a tern-built program spliced into the Python build: inputs {port name: IV} (the program's ports, by name) ->
    {output name: IV}, with the intervals the tern build proved. Constant wires become constant cells; every gate is
    emitted with its own forms (trit coefficients)."""
    ins, outs, _, _ = layout
    b = L.b
    initial = prog['initial']
    nw = len(initial)
    ids = np.full(nw, -1, np.int64)
    fw = prog['fw']
    for name, (a, z, shape, lo, hi) in ins.items():
        x = inputs[name]
        if x.lo < lo or x.hi > hi:
            raise ValueError(f'{name}: [{x.lo}, {x.hi}] outside the port [{lo}, {hi}]')
        ids[fw[a:z]] = np.asarray(x.w).reshape(-1)
    ow = prog['ow']
    isop = np.zeros(nw, bool)
    isop[ow] = True
    cw = np.flatnonzero((ids < 0) & ~isop)
    ids[cw] = b.const(initial[cw])
    lp, li, lc, gp, gi, gc = (prog[k] for k in ('lp', 'li', 'lc', 'gp', 'gi', 'gc'))
    for k in range(len(ow)):
        Lw, Lc = ids[li[lp[k]:lp[k + 1]]], lc[lp[k]:lp[k + 1]]
        Gw, Gc = ids[gi[gp[k]:gp[k + 1]]], gc[gp[k]:gp[k + 1]]
        if not len(Lw):
            Lw, Lc = np.array([b.zero]), np.array([1])
        if not len(Gw):
            Gw, Gc = np.array([b.zero]), np.array([1])
        ids[ow[k]] = b.gate(Lw[None, :], Lc[None, :], Gw[None, :], Gc[None, :])[0]
    yw = prog['yw']
    return {name: IV(ids[yw[a:z]].reshape(shape), lo, hi) for name, (a, z, shape, lo, hi) in outs.items()}


# ---------------------------------------------------------------- the reference: the loop's batch for a step

class Reference:
    """the self-improve loop's batch for run step s on fuzz stream F, as the native driver
    (examples/reglu_selfimprove_train.tern) assembles it: the 8 draws, the repair rows from the labeler (the compiled
    skill, the teacher's templates), the leaf and corpus rows from the agent's data."""

    def __init__(self, data=AGENT_DATA):
        from .reglu_selfimprove_loop import Labeler
        self.labeler = Labeler(data)
        self.table, _ = repair_table()
        self.tok = np.load(data / 'train.tokens.npy').astype(np.int64)
        self.tgt = np.load(data / 'train.targets.npy').astype(np.int64)
        self.sh = np.load(data / 'train.shifts.npy').astype(np.int64)
        self.leaves = np.load(data / 'leaf.pairs.npy').astype(np.int64)
        self._rows = {}

    @staticmethod
    def draws(F, s):
        from .reglu_selfimprove_loop import fuzz_draws
        return fuzz_draws(F, s)

    def repair_rows(self, q):
        if q not in self._rows:
            case, depth = self.table[q]
            self._rows[q] = self.labeler.rows(case, depth)
        return self._rows[q]

    def batch(self, F, s):
        """(tokens (16, T), targets (16, T), shifts (16, T, D), the repair examples [(slot, row, case, depth, sha)])."""
        from .reglu_selfimprove_loop import example_sha
        dr = self.draws(F, s)
        tok, tgt, sh, ex = [], [], [], []
        for j in range(LEAF_SLOTS, LEAF_SLOTS + REPAIR):
            q = int(dr[j]) % len(self.table)
            case, depth = self.table[q]
            for m, (a, b, c) in enumerate(self.repair_rows(q)):
                tok.append(a)
                tgt.append(b)
                sh.append(c.astype(np.int64))
                ex.append(dict(step=s, slot=j, row=m, case=list(case), depth=depth, sha256=example_sha(a, b, c)))
        rows = []
        for j in range(8):
            if j < LEAF_SLOTS:
                q = int(self.leaves[int(dr[j]) % len(self.leaves)])
            elif j >= LEAF_SLOTS + REPAIR:
                q = int(dr[j]) % (len(self.tok) // 2)
            else:
                continue
            rows += [2 * q, 2 * q + 1]
        for r in rows:
            tok.append(self.tok[r])
            tgt.append(self.tgt[r])
            sh.append(self.sh[r])
        return np.array(tok), np.array(tgt), np.array(sh), ex


def examples_sha(lines):
    """the loop's buffer hash: the examples.jsonl file of a segment."""
    return hashlib.sha256(''.join(json.dumps(x) + '\n' for x in lines).encode()).hexdigest()


# ---------------------------------------------------------------- the tern circuits alone, against the reference

class Standalone:
    """the two tern-built Z programs run on their own (the flat executor), with the ROMs as Python arrays: the batch
    a step's 640 cells give, for checking the circuits against the reference before they are spliced in."""

    def __init__(self, out='build/zunit', data=AGENT_DATA):
        from .flat_reglu import Network
        self.parts = {}
        for part in ('S', 'U'):
            prog, lay = build(part, out, data)
            net = Network(prog, {'x': np.zeros(len(prog['fw']), np.int64)}, {}, {}, {})
            self.parts[part] = (net, lay)
        _, self.entry = repair_table()
        self.ctok, self.ctgt, self.csi = corpus_roms(data)

    def run(self, part, vals):
        net, (ins, outs, _, _) = self.parts[part]
        x = np.zeros(len(net.program['fw']), np.int64)
        for n, (a, z, shape, lo, hi) in ins.items():
            v = np.asarray(vals[n], np.int64).reshape(-1)
            assert v.min() >= lo and v.max() <= hi, (n, v, lo, hi)
            x[a:z] = v
        y = net.step(x)
        return {n: y[a:z].reshape(shape) for n, (a, z, shape, lo, hi) in outs.items()}

    def batch(self, F, s):
        T = D.SEQ
        tok, tgt, sh = np.zeros((16, T), np.int64), np.zeros((16, T), np.int64), np.zeros((16, T, D.WIDTH), np.int64)
        flat = (self.ctok.reshape(-1), self.ctgt.reshape(-1), self.csi.reshape(-1))
        for r in range(16):
            for p in range(T):
                a = self.run('S', dict(zrow=r, zpos=p, zctr=s + 1, zF=F))
                e = int(a['addr.Z.entry'])
                c = int(a['addr.Z.ctok'])
                o = self.run('U', {'zrow': r, 'zpos': p, 'Z.entry': self.entry.reshape(-1)[e:e + 5],
                                   'Z.ctok': flat[0][c], 'Z.ctgt': flat[1][c], 'Z.csi': flat[2][c]})
                assert int(o.get('dom', 0)) == 0, (s, r, p)
                tok[r, p], tgt[r, p], sh[r, p] = o['Z.tok'], o['Z.tgt'], o['Z.shift']
        return tok, tgt, sh
