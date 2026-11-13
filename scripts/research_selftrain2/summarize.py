"""Summarize a sweep.json of scripts/research_selftrain2/sweep.py: per configuration, the mean and min / max over seeds
of TRAIN and DEV accuracy at the last checkpoint, against the dev baselines."""
import json
import sys
from collections import defaultdict


def main(path):
    d = json.load(open(path))
    g = defaultdict(list)
    for r in d['runs']:
        g[(r['K'], r['D'], r['F'], r['steps'], r['lr_mult'])].append(r)
    for K, b in d['baselines'].items():
        bd = b['dev']
        print(f"K={K}: dev n={bd['n']} uniform {bd['uniform']['correct']:.2f} majority {bd['majority']['correct']} "
              f"copy_b {bd['copy_b']['correct']} copy_a {bd['copy_a']['correct']}  uniform nats {bd['uniform']['nats']:.2f}")
    for k in sorted(g):
        rs = g[k]
        for ci in range(len(rs[0]['curve'])):
            c = [r['curve'][ci] for r in rs]
            tr = [x['train_acc'] for x in c]
            dv = [x['dev_acc'] for x in c]
            dn = [x['dev_nats'] for x in c]
            print(f"K{k[0]} D{k[1]} F{k[2]} st{k[3]} lr{k[4]} @{c[0]['step']:5d}: train {tr} / {rs[0]['n_train']}"
                  f"  dev {dv} / {rs[0]['n_dev']}  dev nats {' '.join(f'{x:.2f}' for x in dn)}")


if __name__ == '__main__':
    main(sys.argv[1])
