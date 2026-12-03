"""Audit two negative JF17K relation-path and popularity pilots."""
import argparse
import gzip
import json
from pathlib import Path


def detail(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as handle:
        return {int(row['index']): row for line in handle
                if line.startswith(('DETAIL ', 'QUERY '))
                for row in [dict(token.split('=', 1) for token in line.split()[1:])]}


def scores(rows, modes):
    result = {}
    for kind in (0, 1):
        group = [row for row in rows.values() if int(row['kind']) == kind]
        result[str(kind)] = {'queries': len(group)}
        for mode in modes:
            result[str(kind)][mode] = sum(2 / int(row[mode]) for row in group) / len(group)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('old_cross', type=Path)
    parser.add_argument('degree', type=Path)
    parser.add_argument('typed_strict', type=Path)
    parser.add_argument('typed_permissive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    old = detail(args.old_cross)
    degree = detail(args.degree)
    assert len(degree) == 5001
    modes = 'f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 cr1 cr2 crq'.split()
    for i, row in degree.items():
        assert all(row[mode] == old[i][mode] for mode in modes), i
    typed = {}
    typed_indices = None
    for name, path in [('strict', args.typed_strict), ('permissive', args.typed_permissive)]:
        rows = detail(path)
        assert len(rows) == 256
        assert all(int(row['kind']) in (0, 1) for row in rows.values())
        if typed_indices is None:
            typed_indices = set(rows)
        else:
            assert set(rows) == typed_indices
        typed[name] = {
            'queries': len(rows),
            'raw_two_hop_target_coverage': sum(int(row['raw_target_paths']) > 0 for row in rows.values()),
            'path_target_coverage': sum(int(row['target_path_score']) > 0 for row in rows.values()),
            **{mode + '_mrr': sum(2 / int(row[mode]) for row in rows.values()) / len(rows)
               for mode in ('path', 'direct1', 'direct4')},
        }
    summary = {
        'degree_first_5001_validation': scores(degree, ['cr2', 'dcneg2', 'dcneg1', 'dczero', 'dcpos2']),
        'typed_first_256_binary_validation': typed,
        'audit': 'All original 15 mode ranks match the earlier cross-relation log on the same first 5001 queries.',
    }
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
