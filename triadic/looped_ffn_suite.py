"""Run the predeclared integer CPU comparison serially in isolated processes.

Example: python -m triadic.looped_ffn_suite --data /path/to/data --out runs/looped-ffn
The current model and loop1 are identical (tested outputs, gradients, optimizer
states); train that condition once. No model selection or best-seed filtering.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--text-steps', type=int, default=2000)
    p.add_argument('--boolean-steps', type=int, default=4000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--tasks', nargs='+', choices=['text', 'boolean'], default=['text'])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(text_steps=a.text_steps, boolean_steps=a.boolean_steps, seeds=a.seeds,
                    variants=['current', 'loop2', 'loop4', 'wide2', 'wide4'],
                    dim=32, layers=1, branch_width=16, batch=4, text_length=32,
                    baseline_alias='loop1 == current', data=str(a.data.resolve()),
                    arithmetic='integer', device='cpu', tasks=a.tasks)
    manifest = a.out / 'protocol.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        previous.setdefault('tasks', ['text', 'boolean'])  # original two-task protocol
        if previous != protocol:
            raise ValueError('Existing protocol differs')
    else:
        manifest.write_text(json.dumps(protocol, indent=2)+'\n')
    env = {**os.environ, 'TERN_NO_GPU':'1', 'TERN_DEVICE':'cpu', 'OMP_NUM_THREADS':'1',
           'OPENBLAS_NUM_THREADS':'1', 'VECLIB_MAXIMUM_THREADS':'1'}
    for task, steps in [('text', a.text_steps), ('boolean', a.boolean_steps)]:
        if task not in a.tasks: continue
        for seed in a.seeds:
            # Rotate order across seeds to reduce systematic timing-order bias.
            vs = protocol['variants']; order = vs[seed % len(vs):]+vs[:seed % len(vs)]
            for variant in order:
                out = a.out / f'{task}-{variant}-s{seed}.json'
                if out.exists():
                    print('retaining', out, flush=True); continue
                command = [sys.executable, '-m', 'triadic.looped_ffn', '--task', task,
                           '--variant', variant, '--steps', str(steps), '--seed', str(seed),
                           '--batch', '4', '--data', str(a.data), '--out', str(out)]
                print('running', out, flush=True)
                with out.with_suffix('.log').open('w') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=1800)
                result = json.loads(out.read_text())
                print(json.dumps(dict(run=out.name, final=result['final'],
                                      seconds=result['training_seconds'])), flush=True)
    rows = [json.loads(p.read_text()) for p in sorted(a.out.glob('*-s*.json'))]
    for task in a.tasks:
        for seed in a.seeds:
            group = [r for r in rows if r['config']['task']==task and r['config']['seed']==seed]
            assert len(group)==5
            assert len({r['batch_sha256'] for r in group})==1, 'unmatched training batches'
            assert all(r['data']==group[0]['data'] for r in group), 'unmatched datasets'
    print('Completed every condition; training batches and evaluation splits match.', flush=True)


if __name__ == '__main__': main()
