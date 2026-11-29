"""Archive every CPU run and summarize paired integer FFN comparisons."""
import argparse
import hashlib
import json
import shutil
import statistics as stats
from pathlib import Path


VARIANTS = ('current', 'loop2', 'wide2', 'loop4', 'wide4')


def pm(values, digits=3):
    values = list(values)
    return f'{stats.mean(values):.{digits}f} ± {stats.stdev(values) if len(values)>1 else 0:.{digits}f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', nargs='+', choices=['text', 'boolean'], default=['text'])
    a = p.parse_args()
    protocol = json.loads((a.runs / 'protocol.json').read_text())
    rows = {}
    for task in a.tasks:
        for variant in VARIANTS:
            for seed in protocol['seeds']:
                name = f'{task}-{variant}-s{seed}.json'
                r = json.loads((a.runs / name).read_text())
                assert (r['config']['task'], r['config']['variant'], r['config']['seed']) == (task, variant, seed)
                assert r['config']['steps'] == protocol[f'{task}_steps']
                assert r['config']['dim'] == protocol['dim'] and r['config']['batch'] == protocol['batch']
                rows[task, variant, seed] = r
        for seed in protocol['seeds']:
            group = [rows[task, v, seed] for v in VARIANTS]
            assert len({r['batch_sha256'] for r in group}) == 1
            assert all(r['data'] == group[0]['data'] for r in group)
    if a.out.exists():
        raise FileExistsError('Use a fresh archive directory; do not replace earlier results')
    a.out.mkdir(parents=True)
    shutil.copyfile(a.runs / 'protocol.json', a.out / 'protocol.json')
    (a.out / 'reported_tasks.json').write_text(json.dumps(a.tasks)+'\n')
    for task, variant, seed in rows:
        name = f'{task}-{variant}-s{seed}.json'
        shutil.copyfile(a.runs / name, a.out / name)
    root = Path(__file__).resolve().parents[1]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
              ('tern/intref_hybrid.py', 'triadic/looped_ffn.py')}
    (a.out / 'source_sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
    lines = ['# Recorded integer CPU FFN comparison', '',
             '[Protocol and limitations](../../looped_triadic_ffn.md). All seeds are included; '
             'values are mean ± sample standard deviation across seeds, not confidence intervals.', '',
             '`current` is also `loop1`, verified bit-for-bit in the tests. '
             'Lower loss is better; higher accuracy is better.', '']
    for task in a.tasks:
        lines += [f'## {task.title()}', '',
                  '| Variant | Loss (nats) | Accuracy (%) | Training (s) | Forward batch (ms) | Peak RSS (MiB) |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        key = 'heldout' if task == 'text' else 'test'
        for variant in VARIANTS:
            rs = [rows[task, variant, seed] for seed in protocol['seeds']]
            metrics = [pm(r['final'][key]['nats'] for r in rs),
                       pm((100*r['final'][key]['accuracy'] for r in rs), 2),
                       pm((r['training_seconds'] for r in rs), 2),
                       pm((r['forward_batch_ms_median'] for r in rs), 2),
                       pm((r['peak_process_rss_bytes']/2**20 for r in rs), 2)]
            lines.append(f'| {variant} | ' + ' | '.join(metrics) + ' |')
        lines += ['', 'Paired final-loss differences (`loop − control`; negative favors looping):', '',
                  '| Comparison | Mean difference (nats) | Per-seed differences |',
                  '| --- | ---: | --- |']
        for loop, control in [('loop2', 'current'), ('loop4', 'current'), ('loop2', 'wide2'), ('loop4', 'wide4')]:
            delta = [rows[task, loop, s]['final'][key]['nats']-rows[task, control, s]['final'][key]['nats']
                     for s in protocol['seeds']]
            lines.append(f'| {loop} − {control} | {pm(delta, 5)} | '+', '.join(f'{d:+.5f}' for d in delta)+' |')
        if task == 'boolean':
            lines += ['', '| Variant | Depth 1 accuracy (%) | Depth 2 | Depth 3 | Unseen depth 4 |',
                      '| --- | ---: | ---: | ---: | ---: |']
            for variant in VARIANTS:
                rs = [rows[task, variant, s] for s in protocol['seeds']]
                cells = [pm((100*r['final'][k]['accuracy'] for r in rs), 2)
                         for k in ('depth1', 'depth2', 'depth3', 'ood_depth4')]
                lines.append(f'| {variant} | '+' | '.join(cells)+' |')
        lines += ['']
    lines += ['## Parameters and recorded state', '',
              '| Variant | Parameters | Parameter + optimizer arrays (MiB) | FFN forward MACs/token |',
              '| --- | ---: | ---: | ---: |']
    for variant in VARIANTS:
        r = rows[a.tasks[0], variant, protocol['seeds'][0]]
        lines.append(f"| {variant} | {r['parameters']:,} | {r['optimizer_state_array_bytes']/2**20:.3f} | {r['ffn_forward_macs_per_token']:,} |")
    lines += ['', 'State-array bytes exclude activations and object overhead; RSS includes the whole '
              'process. Wider conditions approximately match dense FFN forward MACs, not wall time. '
              'All runs use CPU integer forward, backward and optimizer arithmetic.', '',
              '## Individual final scores', '',
              '| Task | Variant | Seed | Loss (nats) | Accuracy (%) | Saturations (sat / sat_fwd / sat_g) |',
              '| --- | --- | ---: | ---: | ---: | --- |']
    for (task, variant, seed), r in rows.items():
        q = r['final']['heldout' if task == 'text' else 'test']
        sat = r['saturation_counts']
        lines.append(f"| {task} | {variant} | {seed} | {q['nats']:.6f} | {q['accuracy']*100:.2f} | {sat['sat']} / {sat['sat_fwd']} / {sat['sat_g']} |")
    lines += ['', 'Each JSON contains initial scores, the full recorded loss history, dataset and '
              'batch hashes, final-state hash, residual diagnostics, platform and NumPy version. '
              '`source_sha256.json` identifies the implementation used. These are scratch-trained '
              'small-model measurements, not a full-model qualification or a tool benchmark.', '']
    (a.out / 'README.md').write_text('\n'.join(lines))
    print(a.out / 'README.md')


if __name__ == '__main__':
    main()
