"""The pre-registered analysis of step 2b's final runs (docs/verified_selftrain.md "Step 2b", "Pre-registration"):
per model seed the final current weights' dev and SEALED answer accuracy and loss, against the baselines; across
seeds the mean with a t interval, and the pooled accuracy with a Wilson interval; the pre-registered criterion.

    uv run python scripts/research_selftrain2/analyze.py docs/results/verified_selftrain/v2_s1{0,1,2}.json \
        --out docs/results/verified_selftrain/v2_summary.json
"""
import argparse
import json
import math

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def tci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, [m, m]
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return m, [m - h, m + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    rows = []
    base = None
    for p in a.runs:
        r = json.load(open(p))
        f = r['final']
        base = r['baselines']
        rows.append(dict(run=p, model_seed=r['model_seed'], adoptions=r['adoptions'], rounds=len(r['rounds']),
                         cur_t=f['cur_t'], dom_max=r['dom_max'], ledger_ok=r['ledger_ok'],
                         initial_sealed=r['initial']['sealed']['correct'], initial_dev=r['initial']['dev']['correct'],
                         dev=f['dev']['correct'], dev_nats=f['dev']['nats'], sealed=f['sealed']['correct'],
                         sealed_nats=f['sealed']['nats'], train=f['train']['correct'], n=f['sealed']['n'],
                         n_train=f['train']['n'], sealed_wilson=wilson(f['sealed']['correct'], f['sealed']['n'])))
    n = rows[0]['n']
    bs = base['sealed']
    best = max(bs['majority']['correct'], bs['copy_a']['correct'], bs['copy_b']['correct'], bs['uniform']['correct'])
    k = sum(r['sealed'] for r in rows)
    pooled = wilson(k, n * len(rows))
    out = dict(rows=rows, baselines=base, best_sealed_baseline=best,
               sealed_acc_mean_ci=tci([r['sealed'] / n for r in rows]),
               sealed_nats_mean_ci=tci([r['sealed_nats'] for r in rows]),
               dev_acc_mean_ci=tci([r['dev'] / n for r in rows]),
               sealed_pooled=dict(correct=k, n=n * len(rows), wilson=pooled))
    out['criterion'] = dict(
        every_seed_beats_best_baseline=all(r['sealed'] > best for r in rows),
        pooled_lower_bound_beats_best_baseline=pooled[0] > best / n,
        mean_sealed_nats_below_uniform=out['sealed_nats_mean_ci'][0] < bs['uniform']['nats'])
    out['criterion']['met'] = all(out['criterion'].values())
    for r in rows:
        print(f"seed {r['model_seed']}: adopt {r['adoptions']}/{r['rounds']} cur.t {r['cur_t']} train {r['train']}/"
              f"{r['n_train']} dev {r['dev']}/{n} ({r['dev_nats']:.2f} nats) sealed {r['sealed']}/{n} "
              f"({r['sealed_nats']:.2f} nats) [initial sealed {r['initial_sealed']}]")
    print(f"sealed baselines: uniform {bs['uniform']['correct']:.2f} ({bs['uniform']['nats']:.2f} nats), majority "
          f"{bs['majority']['correct']} ({bs['majority']['nats']:.2f} nats), copy_a {bs['copy_a']['correct']}, copy_b "
          f"{bs['copy_b']['correct']}")
    print(json.dumps({k: v for k, v in out.items() if k not in ('rows', 'baselines')}, indent=1))
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
