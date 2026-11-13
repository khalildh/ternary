"""Step 2c's pre-registered analysis (docs/verified_selftrain.md "Step 2c: a loop that learns"): the final current
weights' SEALED exact-match accuracy per seed against the best sealed baseline, Wilson 95% intervals per seed and
pooled, a t interval over the seeds, the criterion, and the judge's cost (the same candidate trained plainly, i.e. the
final candidate, scored on SEALED).

    uv run python scripts/research_selftrain3/analyze.py final_circuit_s2{0,1,2}.json --out final_summary.json

Python: a summary of the JSON run logs written by tfs/selftrain3_eval.py (Python, as it drives the Python lowering).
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
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    rows, base = [], None
    for p in a.runs:
        r = json.load(open(p))
        b = r['baselines']['sealed']
        best = max(v['correct'] for k, v in b.items() if isinstance(v, dict))
        best_name = max((k for k, v in b.items() if isinstance(v, dict)), key=lambda k: b[k]['correct'])
        base = base or dict(best=best, name=best_name, n=b['n'], all={k: v['correct'] for k, v in b.items()
                                                                      if isinstance(v, dict)})
        assert base['best'] == best
        f = r['final']
        cur, cand = f['cur']['sealed'], f['cand']['sealed']
        rs = r['rounds']
        log = dict(selected=[e['round'] for e in rs if e['selected']], adopted=[(e['round'], e['cand_t'],
                   e['cand']['correct']) for e in rs if e['adopt']],
                   vetoed=[(e['round'], e['confirm_gains']) for e in rs if e['selected'] and not e['adopt']],
                   dev_cand=[e['cand']['correct'] for e in rs], dev_cur=[e['cur']['correct'] for e in rs])
        rows.append(dict(model_seed=r['model_seed'], adoptions=r['adoptions'], cur_t=f['cur_t'], cand_t=f['cand_t'],
                         sealed=cur['correct'], n=cur['n'], sealed_nats=cur['nats'], wilson=wilson(cur['correct'],
                         cur['n']), dev=f['cur']['dev']['correct'], train=f['cur']['train']['correct'],
                         plain_sealed=cand['correct'], plain_dev=f['cand']['dev']['correct'],
                         judge_cost=cand['correct'] - cur['correct'], dom_max=r['dom_max'],
                         ledger_ok=r['ledger_ok'], main_ticks=r['main_ticks'], replicate_ticks=r['replicate_ticks'],
                         run_s=r['run_s'], judge_log=log,
                         reports=[dict(round=x['round'], cur_t=x['cur_t'], dev=x['cur']['dev']['correct'],
                                       sealed=x['cur']['sealed']['correct']) for x in r['reports']]))
    n = base['n']
    br = base['best'] / n
    K = sum(x['sealed'] for x in rows)
    Nt = sum(x['n'] for x in rows)
    accs = [x['sealed'] / x['n'] for x in rows]
    m = sum(accs) / len(accs)
    sd = math.sqrt(sum((v - m) ** 2 for v in accs) / (len(accs) - 1)) if len(accs) > 1 else float('nan')
    t = T975.get(len(accs) - 1, 1.96)
    tint = (m - t * sd / math.sqrt(len(accs)), m + t * sd / math.sqrt(len(accs)))
    pw = wilson(K, Nt)
    every = all(x['sealed'] > base['best'] for x in rows)
    pooled = pw[0] > br
    out = dict(baseline=base, best_rate=br, seeds=rows, pooled=dict(correct=K, n=Nt, rate=K / Nt, wilson=pw),
               t_interval_over_seeds=tint, mean_acc=m,
               criterion=dict(every_seed_above_best=every, pooled_wilson_lower_above_best=pooled,
                              met=every and pooled),
               secondary=dict(t_lower_above_best=tint[0] > br,
                              mean_judge_cost=sum(x['judge_cost'] for x in rows) / len(rows)))
    for x in rows:
        print(f"seed {x['model_seed']}: sealed {x['sealed']}/{x['n']} ({x['sealed'] / x['n']:.3f}, Wilson "
              f"[{x['wilson'][0]:.3f}, {x['wilson'][1]:.3f}]), dev {x['dev']}, adoptions {x['adoptions']}, cur.t "
              f"{x['cur_t']}; plain (final candidate) sealed {x['plain_sealed']}, judge cost {x['judge_cost']}")
        print(f"   adopted (round, step, dev): {x['judge_log']['adopted']}; vetoed: {len(x['judge_log']['vetoed'])}")
    print(f"best sealed baseline {base['name']} {base['best']}/{n} ({br:.3f}); pooled {K}/{Nt} = {K / Nt:.3f} "
          f"[{pw[0]:.3f}, {pw[1]:.3f}]; t over seeds [{tint[0]:.3f}, {tint[1]:.3f}]")
    print('criterion:', out['criterion'], 'secondary:', out['secondary'])
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
