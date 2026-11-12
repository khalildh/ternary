"""How the recurrent ReGLU circuit grows: re-lower the whole program (compile_graph -> lower_arithmetic -> lower_reglu)
at several shapes with random integer weights and count gates, edges, wires, levels, state bytes, constant cells, the
per-component gate split (the PR #399 provenance labels) and the per-tick STARK rows of wire_stark's layout
(docs/reglu_scaling.md).

    uv run python scripts/research_reglu_scaling/measure.py toy                  # the trained toy: must give 5,908,241
    uv run python scripts/research_reglu_scaling/measure.py one --D 64 --L 4 ...  # one shape -> docs/results/reglu_scaling/
    uv run python scripts/research_reglu_scaling/measure.py values               # does the count depend on weight values?

Python, not tern: it drives the existing NumPy lowering (tfs/recurrent_actor.py, tfs/lower_arithmetic.py,
tfs/lower_reglu.py) and its provenance recorders (tfs/reglu_lens.py); tern cannot import or call them.

Shapes other than the toy's are sizing artifacts: random weights, the toy's actor rules and skill (they name the toy's
token ids), and the arithmetic circuits' int64 domain argument, which was made for d128 / cache 160 only. The gate
structure does not depend on those bounds; the numbers they would compute are not checked.
"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_hybrid_decode as HD  # noqa: E402
from tfs import actor_mid_data as D  # noqa: E402
from tfs import reglu_lens as RL  # noqa: E402
from tfs import recurrent_actor as RA  # noqa: E402
from tfs import lower_arithmetic as LA  # noqa: E402
from tfs import compiled_clock as CC  # noqa: E402
from tfs import region  # noqa: E402
from tfs.actor_mid import Skill  # noqa: E402
from tfs.arithmetic_circuits import load as load_circuits  # noqa: E402
from tfs.lower_reglu import lower as lower_flat  # noqa: E402
from tfs.tensor_recurrence import Graph  # noqa: E402

BUILD = ROOT / 'build' / 'reglu_scaling'
OUT = ROOT / 'docs' / 'results' / 'reglu_scaling'
TOY = dict(V=85, D=128, L=4, H=4, N=160, F=8)
SEG = 1 << 20           # wire_stark segment rows (--seg-log 20)
# The toy's measured per-tick layout (docs/wire_stark.md "Per-tick proofs"): L-sum and output range checks come from
# calibration on real runs, so for other shapes they are scaled as this share of the gates.
TOY_EXTRA_CHECKS = (6421 + 809551) / 5908238
PROVER_S_PER_ROW = 284 / 10223616


class Builder(LA.Builder):
    """lower_arithmetic.Builder without the toy's d0 = 128 / F = 8 checks (their int64 domain argument is the toy's);
    the bodies are the same, so the gate structure is unchanged."""
    def norm(self, x, g, d0):
        v = self.net('gain', x, g)['v']; m = self.maxrow(self.magnitude(v))
        setup = self.net('setup', self.maxrow(self.magnitude(x)))
        zx = self.div(self.add(x, self.expand(setup['half'])), self.expand(setup['power']), 'div32')
        ms = self.add(self.div(self.sumrow(self.mul(zx, zx)), self.c(d0)), setup['epsilon'])
        root = self.net('sqrt63', self.mul(ms, self.c(16384)))['root']
        rms = self.mul(root, setup['power'])
        a = self.div(self.mul(m, self.c(1 << 31)), self.mul(rms, self.c(127)))
        reciprocal = self.div(self.c(127 << 32), self.maximum(m, self.c(1)))
        return self.rounded_codes(v, reciprocal), a, rms

    def codes(self, x, f, cq, gate):
        x = self.reshape(x, -1, 2, f); m = self.maxrow(self.magnitude(x))
        reciprocal = self.div(self.c(cq << 32), self.maximum(m, self.c(1)))
        codes = self.rounded_codes(x, reciprocal)
        root = self.net('sqrt63', self.add(self.sumrow(self.mul(x, x)), self.c(IH.EPS_CODE)))['root']
        scale = self.div(self.mul(m, self.c(1 << 32)), self.mul(root, self.c(cq)))
        return self.reshape(codes, -1, 2 * f), scale


# ------------------------------------------------------------------------------------------------ inputs per shape
def tern_run(args, timeout=1800):
    env = {**os.environ, 'TERN_DEVICE': 'cpu', 'TERN_NO_GPU': '1', 'TERN_THREADS': '2'}
    subprocess.run([sys.executable, '-m', 'tern', *map(str, args)], cwd=ROOT, check=True, capture_output=True,
                   timeout=timeout, env=env)


def clock_nets(N, V):
    d = BUILD / 'nets' / f'clock_N{N}_V{V}'
    if not (d / 'clock.json').exists():
        CC.export(d, capacity=N, vocabulary=V)
    return CC.Nets(d)


def phase_dir(N, V, L):
    d = BUILD / 'nets' / f'phase_N{N}_V{V}_L{L}'
    if not (d / 'result' / 'names.txt').exists():
        RA.export_phase(d, capacity=N, vocabulary=V, layers=L)
    return d


def actor_nets(V):
    d = BUILD / 'nets' / f'actors_V{V}'
    if not (d / 'front' / 'front.json').exists():
        region.export(d, V)
    return region.Nets(d, V)


def arithmetic():
    d = RL.source('arithmetic')
    if not d.exists():
        from tfs.arithmetic_circuits import export
        d = BUILD / 'nets' / 'arithmetic'
        if not (d / 'div63').exists():
            export(d)
    nets = load_circuits(d)
    for name, net in nets.items():
        net.path = name
    return nets


def skill_for(width, seed=137):
    s = Skill(RL.source('data'))
    if width != s.projection.shape[1]:
        s.projection = np.random.default_rng(seed).choice([-1, 1], (31, width)).astype(np.int64) * 65536
    return s


def random_checkpoint(shape, seed=3, zero_share=0.0):
    """tests/test_hybrid_decode.py make_ckpt's random float model at `shape`, as integer parameters; zero_share sets
    that share of every matrix's int16 entries to 0 (a check of zero folding)."""
    V, Dm, NL, Hh, F = (shape[k] for k in ('V', 'D', 'L', 'H', 'F'))
    d = BUILD / 'ckpt' / f"V{V}_D{Dm}_L{NL}_H{Hh}_F{F}_s{seed}_z{zero_share}"
    step = d / 'step_00001'
    cfgv = [V, Dm, NL, Hh, F, 4, 1, 40, 127, 0, Dm]
    if not (step / 'E.npy').exists():
        rng = np.random.default_rng(seed)
        parts = [rng.normal(0, 0.3, V * Dm)]
        for _ in range(NL):
            parts += [1 + rng.normal(0, 0.1, Dm), rng.normal(0, 0.15, 3 * Dm * Dm), rng.normal(0, 0.05, Dm * Dm),
                      1 + rng.normal(0, 0.1, Dm), rng.uniform(-Dm ** -0.5, Dm ** -0.5, 2 * F * Dm),
                      rng.normal(0, 0.05, F * F * Dm)]
        parts.append(1 + rng.normal(0, 0.1, Dm))
        cfg = IH.Cfg(*cfgv)
        par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
        step.mkdir(parents=True, exist_ok=True)
        np.save(d / 'cfg.npy', np.array(cfgv, dtype=np.int64))
        zr = np.random.default_rng(seed + 1000)
        for n, _, _ in IH.mat_names(cfg):
            w = np.ascontiguousarray(par[n], dtype=np.int16)
            if zero_share:
                w = np.where(zr.random(w.shape) < zero_share, 0, w).astype(np.int16)
            np.save(step / f"{n}.npy", w)
            np.save(step / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
        for n in IH.gain_names(cfg):
            np.save(step / f"{n}.npy", par[n].astype(np.int64))
    return HD.load_params(step)


# ----------------------------------------------------------------------------------------------------- measuring
_LEVELS_C = r"""
#include <stdint.h>
int64_t levels(int64_t nw,int64_t ng,const int64_t*ow,const int64_t*lp,const int64_t*li,const int64_t*gp,const int64_t*gi,
               int32_t*depth){
  int64_t best=0;
  for(int64_t w=0;w<nw;++w)depth[w]=0;
  for(int64_t k=0;k<ng;++k){int32_t d=0;
    for(int64_t j=lp[k];j<lp[k+1];++j)if(depth[li[j]]>d)d=depth[li[j]];
    for(int64_t j=gp[k];j<gp[k+1];++j)if(depth[gi[j]]>d)d=depth[gi[j]];
    depth[ow[k]]=d+1;if(d+1>best)best=d+1;}
  return best;}
"""


def _levels_fn():
    d = BUILD / 'c'; d.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(_LEVELS_C.encode()).hexdigest()[:12]
    lib = d / f'levels_{tag}.so'
    if not lib.exists():
        src = d / f'levels_{tag}.c'; src.write_text(_LEVELS_C)
        subprocess.run(['clang', '-O2', '-shared', '-fPIC', str(src), '-o', str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).levels
    fn.restype = ctypes.c_int64
    return fn


def levels(p):
    """Dependency levels of one microtick (longest gate chain from the state and the constants)."""
    P = ctypes.POINTER(ctypes.c_int64)
    arrs = [np.ascontiguousarray(p[k], np.int64) for k in ('ow', 'lp', 'li', 'gp', 'gi')]
    depth = np.zeros(len(p['initial']), np.int32)
    return int(_levels_fn()(len(p['initial']), len(p['ow']), *(a.ctypes.data_as(P) for a in arrs),
                            depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))


def stark_rows(p, n_state):
    """wire_stark's per-tick layout (reglu_air.rs plan / layout) computed without proving: gate rows from the dynamic
    terms after constant folding, range rows for every dynamic G and the state inputs, plus the calibrated L / output
    checks taken as the toy's share of the gates (they need widths measured on real runs)."""
    nw = len(p['initial']); ow = p['ow']; ng = len(ow)
    dyn = np.zeros(nw, bool); dyn[p['fw']] = True; dyn[ow] = True
    # all gates, not only the next state's cone: on the toy 3 of 5,908,241 gates feed only observers.
    def merged(ptr, idx):
        n = np.diff(ptr); owner = np.repeat(np.arange(ng), n)
        keep = dyn[idx]
        return owner[keep], idx[keep]
    lo, lw = merged(p['lp'], p['li']); go, gw = merged(p['gp'], p['gi'])
    g_dyn = np.zeros(ng, bool); g_dyn[go] = True
    owner = np.concatenate([lo, go]); wire = np.concatenate([lw, gw])
    key = np.unique(owner.astype(np.int64) * nw + wire)          # a wire in both forms is one term
    terms = np.bincount(key // nw, minlength=ng)
    rows = np.maximum(terms + 1, 2) // 2
    gate_rows = int(rows.sum())
    # greedy segments of at most 2^20 rows, the last padded to a power of two (min 2^4)
    pad = lambda n: max(1 << int(np.ceil(np.log2(max(n, 1)))), 16)
    csum = np.cumsum(rows); segs = []; start = 0
    while start < gate_rows:
        stop = int(np.searchsorted(csum, start + SEG, side='right'))
        upto = int(csum[stop - 1]) if stop else 0
        segs.append(upto - start); start = upto
    g_checks = int(g_dyn.sum())
    range_rows = g_checks + n_state + int(round(TOY_EXTRA_CHECKS * ng))
    range_segs = [min(SEG, range_rows - s) for s in range(0, range_rows, SEG)]
    padded = sum(pad(s) for s in segs) + sum(pad(s) for s in range_segs) + (1 << 18) + 2 * pad(n_state)
    return dict(gate_rows=gate_rows, g_checks=g_checks, range_rows_est=range_rows, extra_checks_share=TOY_EXTRA_CHECKS,
                segments=len(segs) + len(range_segs) + 3, padded_rows_est=padded,
                prove_s_per_tick_est=padded * PROVER_S_PER_ROW), rows, g_dyn


def measure(shape, params_cfg, mode='inline', breakdown=True, label=''):
    cfg, params = params_cfg
    N, V, L = shape['N'], shape['V'], shape['L']
    t0 = time.time()
    clocks = clock_nets(N, V); phase = phase_dir(N, V, L); actors = actor_nets(V); skill = skill_for(cfg.D)
    nets = arithmetic()
    t1 = time.time()
    saved = RA.Graph, LA.Graph, LA.Builder
    try:
        if breakdown:
            RA.Graph = RL._recording_graph(Graph, RL._describe_compile)
        base = RA.compile_graph(cfg, params, actors, skill, clocks, phase, mode, toy_only=False)
        if breakdown:
            LA.Graph = RL._recording_graph(Graph, RL._describe_arith)
        LA.Builder = Builder
        arith = LA.lower(base, nets)
    finally:
        RA.Graph, LA.Graph, LA.Builder = saved
    t2 = time.time()
    prov = {} if breakdown else None
    net = lower_flat(arith, nets['div63'].program, provenance=prov)
    t3 = time.time()
    p = net.program
    ng, nw, nf = len(p['ow']), len(p['initial']), len(p['fw'])
    r = dict(label=label, shape=dict(shape), mode=mode, program_sha256=RL.program_digest(p),
             gates=ng, edges=int(len(p['li']) + len(p['gi'])), wires=nw, state_values=nf,
             state_bytes_raw=8 * nf, state_bytes_typed=int(sum(v.nbytes for v in net.initial.values())),
             constants=int(nw - ng - nf), nonzero_constants=int(np.count_nonzero(p['initial'])),
             levels=levels(p), tensor_nodes=dict(base=len(base.nodes), arithmetic=len(arith.nodes)),
             state_ports={k: int(v.size) for k, v in net.initial.items()})
    r['stark'], rows, g_dyn = stark_rows(p, nf)
    if breakdown:
        labels = {}
        for node, lab in zip(base.nodes, base.labels):
            comp, kind = RL._component(lab, mode)
            labels[node['name']] = (comp, kind)
        comp_of = [labels.get(rec['source'], ('?', 'compiled')) for rec in arith.labels]
        retained = prov['retained']; spans = prov['spans']
        owner = np.searchsorted(spans[:, 1], retained[p['ow']], side='right')
        kinds = defaultdict(int); comps = defaultdict(int)
        for n, c in zip(*np.unique(owner, return_counts=True)):
            comps[comp_of[n][0]] += int(c); kinds[comp_of[n][1]] += int(c)
        # edges per component (sum of both forms' lengths of its gates)
        ne = np.diff(p['lp']) + np.diff(p['gp'])
        ecomp, rcomp, gcomp = defaultdict(int), defaultdict(int), defaultdict(int)
        order = np.argsort(owner, kind='stable'); so = owner[order]
        bounds = np.r_[0, np.flatnonzero(np.diff(so)) + 1, len(so)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            c = comp_of[so[a]][0]; idx = order[a:b]
            ecomp[c] += int(ne[idx].sum()); rcomp[c] += int(rows[idx].sum()); gcomp[c] += int(g_dyn[idx].sum())
        r['stark']['gate_rows_by_component'] = dict(rcomp)
        r['stark']['g_checks_by_component'] = dict(gcomp)
        r['by_kind'] = dict(kinds)
        r['by_component'] = dict(sorted(comps.items(), key=lambda kv: -kv[1]))
        r['edges_by_component'] = dict(sorted(ecomp.items(), key=lambda kv: -kv[1]))
    r['seconds'] = dict(nets=round(t1 - t0, 1), tensor=round(t2 - t1, 1), flat=round(t3 - t2, 1))
    import resource
    r['max_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6 if sys.platform == 'darwin' else None
    return r


def name_of(shape, extra=''):
    return '_'.join(f'{k}{shape[k]}' for k in ('D', 'L', 'H', 'N', 'V', 'F')) + extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('toy', 'one', 'values'))
    for k, v in TOY.items():
        ap.add_argument('--' + k, type=int, default=v)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--zero-share', type=float, default=0.0)
    ap.add_argument('--no-breakdown', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.action == 'toy':
        r = measure(TOY, HD.load_params(RL.source('checkpoint')), label='trained toy')
        manifest = json.loads((RL.WEIGHTS / 'manifest.json').read_text())
        r['matches_shipped_program'] = r['program_sha256'] == manifest['artifacts']['inline']['program_sha256']
        (OUT / 'toy_trained.json').write_text(json.dumps(r, indent=1) + '\n')
    elif a.action == 'values':
        rows = []
        for seed, z in ((3, 0.0), (4, 0.0), (3, 0.5), (3, 1.0)):
            r = measure(TOY, random_checkpoint(TOY, seed, z), breakdown=False, label=f'random seed {seed} zero {z}')
            rows.append(r); print(json.dumps({k: r[k] for k in ('label', 'gates', 'edges', 'wires', 'levels')}), flush=True)
        (OUT / 'weight_values.json').write_text(json.dumps(rows, indent=1) + '\n')
        return
    else:
        shape = {k: getattr(a, k) for k in TOY}
        r = measure(shape, random_checkpoint(shape, a.seed, a.zero_share), breakdown=not a.no_breakdown,
                    label='random weights')
        (OUT / (name_of(shape) + '.json')).write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps({k: r[k] for k in ('label', 'gates', 'edges', 'wires', 'levels', 'state_bytes_typed', 'seconds',
                                        'max_rss_mb')} | {'padded_rows': r['stark']['padded_rows_est']}), flush=True)


if __name__ == '__main__':
    main()
