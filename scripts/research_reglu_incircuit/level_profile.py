"""The threaded executor's schedule at the agent's shape (docs/reglu_incircuit_learn.md, "Threads"): per segment of the
program (a skippable unit's op range, or S between them), its ops, its dependency levels, and how many levels (and
ops) are wide enough to split across threads, at several widths.

    uv run python scripts/research_reglu_incircuit/level_profile.py [--z] [--out FILE]

Python: it builds the unified program and reads the C executor's schedule through its ctypes binding.
"""
import argparse
import json

import numpy as np

from tfs import reglu_mem as RM
from tfs import reglu_unified as U

WIDTHS = (64, 256, 1024, 2048, 8192)


def profile(ex):
    seg, width = ex.levels()
    names = {(a, b): u for u, (a, b, _x) in ex.units.items()}
    rows, at = [], 0
    for a, b, nl, _wide in seg.tolist():
        w = width[at:at + nl]
        at += nl
        row = dict(unit=names.get((a, b), 'S'), ops=b - a, levels=nl, max_width=int(w.max()),
                   median_width=float(np.median(w)))
        for m in WIDTHS:
            row[f'levels_ge{m}'] = int((w >= m).sum())
            row[f'ops_ge{m}'] = int(w[w >= m].sum())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--z', action='store_true', help='the program with the Z units')
    ap.add_argument('--out')
    a = ap.parse_args()
    sh = U.shape(z=a.z)
    ex = RM.MemExec(sh, threads=2)
    rows = profile(ex)
    tot = dict(unit='all', ops=sum(r['ops'] for r in rows), levels=sum(r['levels'] for r in rows))
    for m in WIDTHS:
        tot[f'levels_ge{m}'] = sum(r[f'levels_ge{m}'] for r in rows)
        tot[f'ops_ge{m}'] = sum(r[f'ops_ge{m}'] for r in rows)
    f = open(a.out, 'w') if a.out else None
    for r in rows + [tot]:
        print(json.dumps(r), flush=True)
        if f:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
