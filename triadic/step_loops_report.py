"""Archive complete training and paired hybrid results without checkpoint weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics as stats
from triadic.step_loops_run import VARIANTS, DEPTHS


def pm(xs):
    xs=list(xs)
    return f'{stats.mean(xs):.2f} ± {stats.stdev(xs):.2f}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--internal',type=Path,required=True)
    p.add_argument('--chunked',type=Path,required=True)
    p.add_argument('--onehop',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    protocol=json.loads((a.runs/'protocol.json').read_text())
    root=Path(__file__).resolve().parents[1]
    for name,digest in protocol['source_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    rows={}
    for name in VARIANTS:
        for seed in (0,1,2):
            path=a.runs/f'{name}-s{seed}.json'
            r=json.loads(path.read_text())
            assert r['steps']==protocol['steps'] and r['overlap']==0
            assert hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()==r['checkpoint_sha256']
            rows[name,seed]=r
    for seed in (0,1,2):
        assert len({rows[n,seed]['input_batch_sha256'] for n in VARIANTS})==1
        assert len({rows[n,seed]['evaluation_sha256'] for n in VARIANTS})==1
    internal=json.loads(a.internal.read_text());chunked=json.loads(a.chunked.read_text())
    onehop=json.loads(a.onehop.read_text())
    assert internal['input_sha256']==chunked['input_sha256']==onehop['input_sha256']
    assert len(internal['results'])==len(chunked['results'])==15
    cr={(r['seed'],r['reset_interval']):r for r in chunked['results']}
    for r in internal['results']:
        other=cr[r['seed'],r['reset_interval']]
        for key in ('per_step_correct','first_failure','all_steps_correct','checkpoint_sha256'):
            assert r[key]==other[key],key
        assert r['checkpoint_sha256']==rows['block-trace',r['seed']]['checkpoint_sha256']
    assert len(onehop['results'])==3
    a.out.mkdir(parents=True)
    shutil.copyfile(a.runs/'protocol.json',a.out/'protocol.json')
    for name,seed in rows:
        fn=f'{name}-s{seed}.json';shutil.copyfile(a.runs/fn,a.out/fn)
    for path,name in [(a.internal,'internal_hybrid50.json'),(a.chunked,'chunked_hybrid50.json'),(a.onehop,'onehop50.json')]:
        shutil.copyfile(path,a.out/name)
    (a.out/'hybrid_source_sha256.json').write_text(json.dumps({
        'triadic/hybrid_step_loops.py':hashlib.sha256((root/'triadic/hybrid_step_loops.py').read_bytes()).hexdigest()},indent=2)+'\n')
    lines=['# Recorded integer transition-loop experiment','',
           '[Protocol, architecture and limitations](../../step_supervised_loops.md). '
           'All three seeds are included. Values are mean ± sample standard deviation, not confidence intervals.','',
           '## Held-out node accuracy (%)','',
           '| Condition | 1 hop | 2 hops | 4 hops | 8 hops | 12 hops |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in VARIANTS:
        cells=[pm(100*rows[name,s]['final'][str(d)]['accuracy'] for s in (0,1,2)) for d in DEPTHS]
        lines.append(f'| {name} | '+' | '.join(cells)+' |')
    lines+=['','The one-hop control is trained on one transition and uses its own discrete prediction '
            'as the next query. Other rows train for four iterations. All conditions use the same '
            'structured memory and fixed query/value routes; this is not raw-text reasoning.','',
            '## Removing attention after iteration one','',
            '| block-trace seed | Original 4-hop accuracy | Ablated 4-hop accuracy | Original 12-hop accuracy | Ablated 12-hop accuracy |',
            '| --- | ---: | ---: | ---: | ---: |']
    for s in (0,1,2):
        r=rows['block-trace',s]
        cells=[100*r[key][str(d)]['accuracy'] for d in (4,12) for key in ('final','later_attention_disabled')]
        lines.append(f'| {s} | '+' | '.join(f'{v:.2f}%' for v in cells)+' |')
    lines+=['','## Same-checkpoint hybrid at 50 transitions','',
            'Each row scores 512 cases. The graph is a 16-node cycle; these are 50 successive transitions, '
            'not 50 distinct nodes. Every intermediate step is scored. Resets use predicted nodes only, '
            'inside one recurrent forward, with unchanged weights and residual scale.','',
            '| Seed | Reset every (0 = never) | Correct final node | Entire trajectory correct |',
            '| --- | ---: | ---: | ---: |']
    for r in internal['results']:
        lines.append(f"| {r['seed']} | {r['reset_interval']} | {r['final_correct']}/512 | {r['all_steps_correct']}/512 |")
    lines+=['','The internal and independently implemented chunked versions match all recorded per-step '
            'correct counts, complete-trajectory counts and first-error histograms for all 15 conditions. '
            'Unit tests additionally compare predictions directly and alter labels to check non-leakage.','',
            'The separate one-hop-trained control also has 512/512 completely correct 50-step trajectories '
            'in each of its three seeds with discrete feedback (`onehop50.json`).','',
            '## CPU cost and parameter counts','',
            '| Condition | Total parameters | Learned parameters | Matrix MACs/token | Training seconds | Forward batch ms | Peak RSS MiB |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in VARIANTS:
        rs=[rows[name,s] for s in (0,1,2)];r=rs[0]
        cells=[pm(v[k] for v in rs) for k in ('training_seconds','forward_batch_ms_median')]
        cells.append(pm(v['peak_rss_bytes']/2**20 for v in rs))
        lines.append(f"| {name} | {r['parameters']} | {r['trainable_parameters']} | {r['matrix_macs_per_token']} | "+' | '.join(cells)+' |')
    lines+=['','Timings are Python/NumPy integer reference measurements on a shared Mac, not compiled-kernel '
            'benchmarks. The wider FFN approximately matches matrix compute, not wall time. Raw JSON records '
            'all individual scores, trajectories, histories, hashes, counters, timings and platform metadata. '
            'Model checkpoints are reproducible local outputs and are not committed.','']
    (a.out/'README.md').write_text('\n'.join(lines))
    print(a.out/'README.md')


if __name__=='__main__':main()
