"""The tick's build-time data for the tern builder (tfs/tbuild/tick.tern): a tfs/reglu_tick_ref.Shape and its
tfs/reglu_mem_layout.Layout written as plain text lines (names and integers), so the tern build computes no Python
data structure itself. Data only: every gate is the tern builder's.

Python, not tern: it reads the Shape, the Layout and intref_hybrid's rule indices, which are Python objects."""
from tern import intref_hybrid as HY
from tfs import reglu_mem_layout as ML


def lines(sh):
    c = sh.cfg
    out = [f'dims {sh.V} {sh.D} {sh.NL} {sh.H} {sh.F} {sh.T} {sh.N} {c.KVQ} {sh.DH} {sh.D0} {sh.B}',
           f'sched {sh.steps} {sh.warmup} {sh.lr} {sh.seed} {sh.se} {sh.ticks} {sh.FB} {sh.DW} {sh.Us} {sh.kw} {sh.kc} '
           f'{-1 if sh.latent is None else sh.latent} {int(bool(getattr(sh, "answer", False)))}',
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
        out.append(' '.join(['read', name, *terms(spec), zp]))
    for name, spec in lay.writes.items():
        out.append(' '.join(['write', name, *terms(spec), str(len(spec['en'])), *[cond(cd) for cd in spec['en']]]))
    return out


def write(sh, path):
    with open(path, 'w') as f:
        f.write('\n'.join(lines(sh)) + '\n')
