"""Offline immutable asset packaging; no model execution or training in Python."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tfs.native_binding import bind, verify


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--verify', metavar='CHECKPOINT')
    for name in ('source', 'runtime', 'calls', 'operator', 'canonical-fs', 'output', 'operator-sha256'):
        p.add_argument('--' + name)
    a = p.parse_args()
    if a.verify:
        value = verify(a.verify)
    else:
        names = ('source', 'runtime', 'calls', 'operator', 'canonical_fs', 'output', 'operator_sha256')
        if any(getattr(a, n) is None for n in names):
            p.error('binding requires all source, profile, output and operator pin arguments')
        value = bind(a.source, a.runtime, a.calls, a.operator, a.canonical_fs, a.output,
                     operator_sha256=a.operator_sha256)
    print('BOUND:', value['kind'], 'files=' + str(len(value['files'])), 'promoted=false')


if __name__ == '__main__':
    main()
