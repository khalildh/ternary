"""Fit the measurements of measure.py (docs/results/reglu_scaling/D*.json) and extrapolate (docs/reglu_scaling.md).

    uv run python scripts/research_reglu_scaling/fit.py        # -> docs/results/reglu_scaling/fit.json + tables on stdout

The gates (and edges) of each group of source ops (the PR #399 provenance labels) are a linear combination of
monomials in the shape (D width, L layers, H heads, N cache slots, V vocabulary, F FFN code width) chosen from the
construction, fitted by least squares over every measured shape; totals are the sums of the groups. Checks: the fit on
every point, leave-one-out, and the largest shape held out of the fit entirely.

Python, not tern: NumPy least squares over the JSON that the Python measurement wrote.
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'docs' / 'results' / 'reglu_scaling'
DIMS = ('D', 'L', 'H', 'N', 'V', 'F')
TOY = dict(D=128, L=4, H=4, N=160, V=85, F=8)
# Extrapolation targets: the toy (a check), and a "small real" model (GPT-2-small widths, a 32k vocabulary, a
# 2048-token cache; F = 80 is the repo's d768 code width, tern/intref_hybrid.py Cfg).
TARGETS = {
    'toy d128 L4 H4 N160 V85 F8': dict(D=128, L=4, H=4, N=160, V=85, F=8),
    'small real d768 L12 H12 N2048 V32768 F80': dict(D=768, L=12, H=12, N=2048, V=32768, F=80),
    'small real with F8': dict(D=768, L=12, H=12, N=2048, V=32768, F=8),
}

# monomials: name -> function of the shape
M = {
    '1': lambda s: 1.0, 'D': lambda s: s['D'], 'D^2': lambda s: s['D'] ** 2, 'F D': lambda s: s['F'] * s['D'],
    'F^2 D': lambda s: s['F'] ** 2 * s['D'], 'F^2': lambda s: s['F'] ** 2, 'F': lambda s: s['F'],
    'H N': lambda s: s['H'] * s['N'], 'H': lambda s: s['H'], 'N': lambda s: s['N'], 'N D': lambda s: s['N'] * s['D'],
    'L N D': lambda s: s['L'] * s['N'] * s['D'], 'L N H': lambda s: s['L'] * s['N'] * s['H'],
    'L N': lambda s: s['L'] * s['N'], 'L': lambda s: s['L'], 'V': lambda s: s['V'], 'V D': lambda s: s['V'] * s['D'],
    'L D': lambda s: s['L'] * s['D'], 'H D': lambda s: s['H'] * s['D'], 'N D/H': lambda s: s['N'] * s['D'] / s['H'],
    'L D^2': lambda s: s['L'] * s['D'] ** 2, 'L F^2 D': lambda s: s['L'] * s['F'] ** 2 * s['D'],
    'L F D': lambda s: s['L'] * s['F'] * s['D'],
    # products with a constant table are shared per (wire, distinct value): int8 weights have <= 255 values
    'V min(D,255)': lambda s: s['V'] * min(s['D'], 255), 'D min(V,255)': lambda s: s['D'] * min(s['V'], 255),
}
OTHER = 'other compiled (actor controller, phase, skill, state latches)'
# Gate groups (by the PR #399 component labels) and the monomials their construction predicts.
GROUPS = {
    'attention over the cache (scores, softmax, mix, mask)': (
        ('attn.softmax', 'attn.scores', 'attn.dots', 'attn.mix', 'attn.mask', 'state.ctx_k'),
        ('H N', 'N D', 'N', 'H', 'D', '1')),
    'K/V cache writes and reads (phase/slot muxes over L banks)': (
        ('cache.',), ('L N D', 'N D', 'L N H', 'L N', 'H N', 'D', 'N', '1')),
    'dense layers (QKV, O, FFN, norms, RoPE, quantizers, weight select)': (
        ('attn.qkv', 'attn.o', 'attn.norm', 'ffn.', 'final.norm', 'attn.rope', 'kv.quant', 'attn.quant', 'weights.',
         'attn.residual', 'skill.inject', 'state.x', 'state.xlast'),
        ('D^2', 'F^2 D', 'F D', 'H D', 'D', 'H', 'F^2', 'F', 'L', 'N D/H', 'N', '1')),
    'vocabulary (embedding, unembedding, argmax clock)': (
        ('embed', 'unembed', 'clock.decision', 'state.logits'),
        ('V', 'V min(D,255)', 'D min(V,255)', 'N', 'D', '1')),
    OTHER: ((), ('N', 'V', 'L', 'D', '1')),
}
# Edges get the gate bases plus the fan-in terms: a reduction gate has one edge per summand (V D for the unembedding
# and embedding sums, L per phase-selected weight).
EDGE_EXTRA = {'vocabulary (embedding, unembedding, argmax clock)': ('V D',),
              'dense layers (QKV, O, FFN, norms, RoPE, quantizers, weight select)': ('L D^2', 'L F^2 D', 'L F D')}
STATE = ('L N D', 'L N H', 'N', 'V', 'D', '1')
CONSTANTS = ('V', 'N', 'D', 'F', 'H', 'L', '1')
METRICS = ('gates', 'edges', 'wires', 'state_bytes_typed', 'gate_rows', 'g_checks')


def load():
    rs = []
    for f in sorted(glob.glob(str(RES / 'D*.json'))):
        r = json.loads(Path(f).read_text())
        r['gate_rows'] = r['stark']['gate_rows']
        r['g_checks'] = r['stark']['g_checks']
        r['gate_rows_by_component'] = r['stark']['gate_rows_by_component']
        r['g_checks_by_component'] = r['stark']['g_checks_by_component']
        rs.append(r)
    return rs


def group_of(comp):
    for g, (prefixes, _) in GROUPS.items():
        if any(comp == p or comp.startswith(p) for p in prefixes):
            return g
    return OTHER


def design(shapes, names):
    return np.array([[M[n](s) for n in names] for s in shapes], float)


def fit(shapes, y, names):
    X = design(shapes, names)
    y = np.asarray(y, float)
    scale = np.abs(X).max(axis=0)
    scale[scale == 0] = 1
    c, *_ = np.linalg.lstsq(X / scale, y, rcond=None)
    c = c / scale
    err = np.abs(X @ c - y) / np.maximum(np.abs(y), 1)
    return dict(coeffs={n: float(v) for n, v in zip(names, c)}, max_rel_err=float(err.max()),
                rank=int(np.linalg.matrix_rank(X / scale)), terms=len(names))


def predict(coeffs, s):
    return sum(v * M[n](s) for n, v in coeffs.items())


def group_values(r, key):
    out = dict.fromkeys(GROUPS, 0)
    for c, v in r[key].items():
        out[group_of(c)] += v
    return out


class Model:
    """Per-group least squares for gates, edges and proof rows (totals: the groups' sums); state bytes exact."""
    def __init__(self, rs):
        shapes = [r['shape'] for r in rs]
        self.gates = {g: fit(shapes, [group_values(r, 'by_component')[g] for r in rs], names)
                      for g, (_, names) in GROUPS.items()}
        self.edges = {g: fit(shapes, [group_values(r, 'edges_by_component')[g] for r in rs],
                             names + EDGE_EXTRA.get(g, ())) for g, (_, names) in GROUPS.items()}
        self.state = {k: fit(shapes, [r[k] for r in rs], STATE) for k in ('state_bytes_typed', 'state_values')}
        self.constants = fit(shapes, [r['constants'] for r in rs], CONSTANTS)
        # a gate's rows are half its dynamic terms, so the rows take the edge bases
        self.rows = {k: {g: fit(shapes, [group_values(r, k + '_by_component')[g] for r in rs],
                                names + EDGE_EXTRA.get(g, ())) for g, (_, names) in GROUPS.items()}
                     for k in ('gate_rows', 'g_checks')}

    def __call__(self, s):
        g = {k: predict(f['coeffs'], s) for k, f in self.gates.items()}
        e = {k: predict(f['coeffs'], s) for k, f in self.edges.items()}
        t = dict(gates=sum(g.values()), edges=sum(e.values()), gates_by_group=g, edges_by_group=e,
                 constants=predict(self.constants['coeffs'], s),
                 **{k: predict(f['coeffs'], s) for k, f in self.state.items()},
                 **{k: sum(predict(f['coeffs'], s) for f in self.rows[k].values()) for k in self.rows})
        t['wires'] = t['gates'] + t['state_values'] + t['constants']
        return t


def proof(t, s, extra):
    """wire_stark's per-tick layout from the counts (as measure.py stark_rows), at the measured prover rate."""
    seg = 1 << 20
    gate_rows, range_rows = t['gate_rows'], t['g_checks'] + t['state_values'] + extra * t['gates']
    nseg = np.ceil(gate_rows / seg) + np.ceil(range_rows / seg)
    padded = seg * nseg + (1 << 18) + 2 * 2 ** np.ceil(np.log2(t['state_values']))
    tpt = s['L'] + 2
    return dict(range_rows=float(range_rows), segments=int(nseg + 3), padded_rows=float(padded), ticks_per_token=tpt,
                prove_s_per_tick=float(padded * 284 / 10223616), prove_s_per_token=float(padded * 284 / 10223616 * tpt),
                proof_bytes_per_tick=float(5017068 / 12 * (nseg + 3)))


def main():
    rs = load()
    model = Model(rs)
    toy = next(r for r in rs if r['shape'] == TOY)
    extra = toy['stark']['extra_checks_share']
    out = dict(points=len(rs), shapes=[r['shape'] for r in rs], gates_groups=model.gates, edges_groups=model.edges,
               state=model.state, constants=model.constants, rows_groups=model.rows, checks={}, targets={})
    fitted = [model(r['shape']) for r in rs]
    out['checks']['max_rel_err'] = {m: float(max(abs(f[m] - r[m]) / r[m] for f, r in zip(fitted, rs))) for m in METRICS}
    loo = dict.fromkeys(METRICS, 0.0)
    for i in range(len(rs)):
        mi = Model(rs[:i] + rs[i + 1:])(rs[i]['shape'])
        for m in METRICS:
            loo[m] = max(loo[m], abs(mi[m] - rs[i][m]) / rs[i][m])
    out['checks']['max_leave_one_out_rel_err'] = loo
    big = max(range(len(rs)), key=lambda i: rs[i]['gates'])
    rest = [r for i, r in enumerate(rs) if i != big]
    hb = Model(rest)(rs[big]['shape'])
    out['checks']['holdout'] = dict(
        shape=rs[big]['shape'], largest_fitted_gates=max(r['gates'] for r in rest),
        **{m: dict(measured=rs[big][m], predicted=hb[m], rel_err=(hb[m] - rs[big][m]) / rs[big][m]) for m in METRICS})
    for name, s in TARGETS.items():
        t = model(s)
        t.update(proof(t, s, extra))
        out['targets'][name] = dict(shape=s, **t)
    (RES / 'fit.json').write_text(json.dumps(out, indent=1) + '\n')
    for g, f in model.gates.items():
        print(f"{g[:62]:62s} gates err {f['max_rel_err']:.1e}")
        print('    gates', ', '.join(f"{v:.4g} {n}" for n, v in f['coeffs'].items() if abs(v) > 1e-6))
        e = model.edges[g]
        print(f"    edges (err {e['max_rel_err']:.1e})",
              ', '.join(f"{v:.4g} {n}" for n, v in e['coeffs'].items() if abs(v) > 1e-6))
    for k, f in model.state.items():
        print(k, ', '.join(f"{v:.4g} {n}" for n, v in f['coeffs'].items() if abs(v) > 1e-6), f"err {f['max_rel_err']:.1e}")
    for k, fs in model.rows.items():
        print(k, {g[:20]: f"{f['max_rel_err']:.1e}" for g, f in fs.items()})
    print(json.dumps(out['checks'], indent=1))
    for name, t in out['targets'].items():
        print(name, {k: f'{v:.4g}' for k, v in t.items() if isinstance(v, (float, int))})
        print('   ', {g[:24]: f'{v:.3g}' for g, v in t['gates_by_group'].items()})


def tables():
    """Markdown tables of the one-dimension-at-a-time sweeps (docs/reglu_scaling.md)."""
    rs = load()
    for d in DIMS:
        rows = [r for r in rs if all(r['shape'][k] == TOY[k] for k in DIMS if k != d)]
        rows.sort(key=lambda r: r['shape'][d])
        print(f'\n| {d} | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |')
        print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in rows:
            print(f"| {r['shape'][d]} | {r['gates']:,} | {r['edges']:,} | {r['wires']:,} | {r['levels']:,} | "
                  f"{r['state_bytes_typed']:,} | {r['state_bytes_raw']:,} | {r['constants']:,} | "
                  f"{r['gate_rows']:,} | {r['stark']['padded_rows_est']:,} |")
    joint = [r for r in rs if sum(r['shape'][k] != TOY[k] for k in DIMS) > 1]
    print('\n| D | L | H | N | V | F | gates | edges | levels | state typed (B) |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in sorted(joint, key=lambda r: r['gates']):
        s = r['shape']
        print(f"| {s['D']} | {s['L']} | {s['H']} | {s['N']} | {s['V']} | {s['F']} | {r['gates']:,} | {r['edges']:,} | "
              f"{r['levels']:,} | {r['state_bytes_typed']:,} |")


if __name__ == '__main__':
    import sys
    tables() if sys.argv[1:] == ['tables'] else main()
