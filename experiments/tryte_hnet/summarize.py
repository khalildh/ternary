"""Aggregate native measurement artifacts; never computes model predictions."""
import argparse
import json
import math
from pathlib import Path
import re
import numpy as np


def summarize(directory, baseline=False):
    x = np.load(directory / 'documents.npy')
    byte_count = int(x[:, 4].sum())
    seconds = float(x[:, 7].sum())
    result = dict(documents=len(x), supervised_bytes=byte_count,
                  byte_nll=float(x[:, 5].sum()), control_nll=float(x[:, 6].sum()),
                  measured_seconds=seconds, bits_per_byte=float(x[:, 5].sum() / byte_count / math.log(2)) if byte_count else None,
                  supervised_bytes_per_second=byte_count / seconds if seconds else None)
    if not baseline:
        symbols, chunks, targets = map(int, (x[:, 3].sum(), x[:, 8].sum(), x[:, 9].sum()))
        result.update(symbols=symbols, chunks=chunks, symbols_per_chunk=symbols / chunks,
                      supervised_symbols=targets, nats_per_supervised_symbol=float(x[:, 5:7].sum() / targets))
        if x.shape[1] >= 13:
            result.update(correct_teacher_forced_symbols=int(x[:, 10].sum()),
                          supervised_framed_events=int(x[:, 11].sum()),
                          exact_teacher_forced_framed_events=int(x[:, 12].sum()))
    guard = directory.with_name(directory.name + '-guard')
    if guard.is_dir():
        result['guard'] = json.loads((guard / 'execution.json').read_text())
        lines = (guard / 'stderr.log').read_text()
        for key in ['maximum resident set size', 'peak memory footprint']:
            match = re.search(r'(\d+)\s+' + key, lines)
            if match:
                result[key.replace(' ', '_') + '_bytes'] = int(match[1])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directories', nargs='+', type=Path)
    p.add_argument('--baseline', action='store_true')
    a = p.parse_args()
    print(json.dumps({str(d): summarize(d, a.baseline) for d in a.directories}, indent=2))


if __name__ == '__main__':
    main()
