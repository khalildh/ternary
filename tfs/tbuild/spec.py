"""The tick's build-time data for the tern builder (tfs/tbuild/tick.tern): a tfs/reglu_tick_ref.Shape and its
tfs/reglu_mem_layout.Layout written as plain text lines (names and integers), so the tern build computes no Python
data structure itself. Data only: every gate is the tern builder's.

Python, not tern: it reads the Shape, the Layout and intref_hybrid's rule indices, which are Python objects."""
import numpy as np

from tern import intref_hybrid as HY
from tfs import reglu_mem_layout as ML


def lines(sh):
    c = sh.cfg
    out = [f'dims {sh.V} {sh.D} {sh.NL} {sh.H} {sh.F} {sh.T} {sh.N} {c.KVQ} {sh.DH} {sh.D0} {sh.B}',
           f'sched {sh.steps} {sh.warmup} {sh.lr} {sh.seed} {sh.se} {sh.ticks} {sh.FB} {sh.DW} {sh.Us} {sh.kw} {sh.kc} '
           f'{-1 if sh.latent is None else sh.latent} {int(bool(getattr(sh, "answer", False)))} '
           f'{int(getattr(sh, "t0", 0) or 0)} {int(bool(getattr(sh, "zunit", False)))}',
           f'table {int(sh.table.min())} {int(sh.table.max())}']
    for n, r, cc in sh.mats:
        out.append(f'mat {n} {r} {cc}')
    for g in sh.gains:
        out.append(f'gain {g}')
    for n in [n for n, _, _ in sh.mats] + list(sh.gains):
        out.append(f'rkey {n} {sh.seed + ((1000 + HY.rule_index(c, n)) << 32)}')
    lay = ML.Layout(sh)
    out.append(f'layout {lay.NA} {lay.owners} {lay.owner_slots} {ML.CAND} {ML.NV}')

    def terms(spec):
        return [str(spec['const']), str(len(spec['terms']))] + [f'{k} {r}' for k, r in spec['terms']]

    def cond(cd):
        return f'{cd[0]} {cd[1]} {cd[2] if len(cd) > 2 else 0}'
    for name, spec in lay.reads.items():
        zp = cond(spec['zp']) if spec['zp'] is not None else 'none - 0'
        out.append(' '.join(['read', name, *terms(spec), zp, str(int(bool(spec.get('computed'))))]))
    for name, spec in lay.writes.items():
        out.append(' '.join(['write', name, *terms(spec), str(len(spec['en'])), *[cond(cd) for cd in spec['en']]]))
    if getattr(sh, 'answer', False):
        out += agent_lines_for(sh)
    if getattr(sh, 'zunit', False):     # the Z units' sub-programs, built by tfs/tbuild/z.tern (cached)
        from ternary.paths import ROOT
        from tfs import reglu_zunit as ZS
        for part in ('S', 'U'):
            ZS.build(part, ROOT / 'build' / 'zunit')
            out.append(f'zprog {part} {_zdir(part, ROOT / "build" / "zunit")}')
    return out


def _zdir(part, out):
    """the directory tfs/reglu_zunit.build keeps a part's program in."""
    import hashlib
    from pathlib import Path
    from tfs import reglu_zunit as ZS
    bundle = Path(out) / 'data' / 'bundle.txt'
    key = hashlib.sha256(ZS.Z_TERN.read_bytes() + bundle.read_bytes() + part.encode()).hexdigest()[:16]
    return Path(out) / f'{part}-{key}'


def _j(xs):
    return ' '.join(str(int(x)) for x in np.asarray(xs).reshape(-1))


def net_lines(key, net):
    """a compiled net as tfs/reglu_agent.import_net reads it: initial values, features, names, and per depth the
    gate forms padded as import_net pads them (-1: the builder's zero wire, coefficient 1)."""
    v0 = net.inputs(np.zeros(1, np.int64))[:, 0]
    out = [f'net {key} {net.n} {net.depth}', 'v0 ' + _j(v0)]
    out += [f'fw {n} {int(w)}' for n, w in zip(net.fnames, net.fw)]
    out += [f'nm {n} {int(w)}' for n, w in net.names.items()]
    for dd in range(1, net.depth + 1):
        w, (lr, lw, lc), (gr, gw, gc), _ = net.by_depth[dd]
        n = len(w)
        if not n:
            continue
        forms = []
        for r_, w_, c_ in ((lr, lw, lc), (gr, gw, gc)):
            k = max(1, int(np.bincount(r_, minlength=n).max(initial=0)))
            W = np.full((n, k), -1, np.int64)
            C = np.ones((n, k), np.int64)
            order = np.argsort(r_, kind='stable')
            rs = r_[order]
            pos = np.arange(len(rs)) - np.searchsorted(rs, rs)
            W[rs, pos], C[rs, pos] = w_[order], c_[order]
            forms.append((k, W, C))
        (kl, LW, LC), (kg, GW, GC) = forms
        out += [f'lvl {n} {kl} {kg}', 'w ' + _j(w), 'lw ' + _j(LW), 'lc ' + _j(LC), 'gw ' + _j(GW), 'gc ' + _j(GC)]
    return out


def agent_lines_for(sh):
    """the agent's control (tfs/reglu_agent.py): its constants, the state spec and the compiled nets."""
    from tfs import actor_mid_data as D
    from tfs import reglu_agent as AG
    from tfs import region
    from tfs.compiled_clock import SIGNALS
    src = AG.sources()
    N = src['capacity']
    out = [f'agent {N} {D.CUT} {D.V}', 'proj ' + _j(src['projection']), 'signals ' + ' '.join(SIGNALS),
           'regs ' + ' '.join(region.REGS)]
    for name, shp, lo, hi in AG.state_spec(N, D.V, sh.NL):
        out.append(f'st {name} {lo} {hi} ' + ','.join(map(str, shp)))
    for key in ('control', 'decision', 'phase', 'result', 'skill'):
        out += net_lines(key, src[key])
    return out


def write(sh, path):
    with open(path, 'w') as f:
        f.write('\n'.join(lines(sh)) + '\n')
