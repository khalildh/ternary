"""Process/memory orchestration only; model/data/likelihood computation is Tern.

Uses the repo's existing native guard. Requires an exclusive GPU reservation;
this driver cannot grant one. Every run and checkpoint has a fresh output path.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from native_qualification_guard import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['baseline', 'adapt', 'graph', 'compare'])
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lease', required=True)
    p.add_argument('--initial', type=Path)
    p.add_argument('--seconds', type=int, default=1800, help='Total granted wall budget, at most1800s')
    a = p.parse_args()
    if a.phase in ('graph', 'compare') and a.initial is None:
        p.error('--initial is required for graph/compare')
    if not 1 <= a.seconds <= 1800:
        p.error('--seconds must be1..1800')
    a.out.mkdir(parents=True, exist_ok=False)
    a.out = a.out.resolve()
    env = {**os.environ, 'TERN_DEVICE': 'gpu', 'TERN_NO_GPU': '0',
           'TERN_THREADS': '4', 'TERN_GC_MAX_MB': '512',
           'TERN_GPU_LOG': '1', 'TERN_GPU_LOG_LIMIT': '32', 'TERN_METAL_LOG': '0',
           'TERN_LINE_BUFFERED': '1', 'OMP_NUM_THREADS': '4', 'VECLIB_MAXIMUM_THREADS': '4'}
    started = time.monotonic()
    stages = []
    manifest = dict(phase=a.phase, base=str(a.base), initial=str(a.initial),
                    source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in sorted((ROOT/'examples').glob('tryte_*.tern'))},
                    binaries={})

    def stage(name, binary, arguments, cap=120, memory=4096):
        cap = min(cap, int(a.seconds - (time.monotonic() - started)))
        if cap < 1:
            raise RuntimeError('Granted total wall budget exhausted; saved checkpoints retained')
        output = a.out / name
        command = ['/usr/bin/time', '-l', str(ROOT / 'build' / binary),
                   str(a.base), *map(str, arguments(output))]
        manifest['binaries'][binary] = hashlib.sha256((ROOT/'build'/binary).read_bytes()).hexdigest()
        (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        rc = run(command, a.out / (name + '-guard'), seconds=cap, rss_mib=memory,
                 environment=env, lease=a.lease)
        stages.append({'name': name, 'returncode': rc, 'output': str(output)})
        (a.out / 'stages.json').write_text(json.dumps(stages, indent=2) + '\n')
        if rc:
            raise RuntimeError(f'{name} stopped: inspect guard evidence; no automatic retry')
        return output

    lang_train = ROOT / 'runs/language-train-v3'
    lang_valid = ROOT / 'runs/language-valid-v2'
    graph_train = ROOT / 'runs/graph-train-v2'
    graph_valid = ROOT / 'runs/graph-valid-v2'
    if a.phase == 'baseline':
        stage('baseline-language', 'tryte_hnet_baseline',
              lambda out: [lang_valid, out, 32, 2048, 1], cap=120, memory=4096)
        return
    if a.phase == 'compare':
        stage('baseline-language', 'tryte_hnet_baseline',
              lambda out: [lang_valid, out, 32, 2048, 1], cap=90)
        stage('hnet-language', 'tryte_hnet_score',
              lambda out: [lang_valid, out, a.initial, 32, 2048, 1], cap=90)
        stage('hnet-graph', 'tryte_hnet_score',
              lambda out: [graph_valid, out, a.initial, 31, 2048, 1], cap=90)
        stage('baseline-event', 'tryte_hnet_baseline_event',
              lambda out: [graph_valid, out, 31, 1], cap=90)
        stage('hnet-event', 'tryte_hnet_generate',
              lambda out: [graph_valid, out, a.initial, 31, 5, 1], cap=90)
        return
    # Predeclared fixed budget and learning rate; held-out losses do not select
    # checkpoints or hyperparameters. Initial evaluation is a learning curve
    # reference, never a trained model-quality result.
    if a.phase == 'adapt':
        current = stage('initial-language', 'tryte_hnet_adapt',
                        lambda out: [lang_valid, out, '-', -32, 2048, .03, 1], cap=120)
        domains = [('language', lang_train), ('graph', graph_train)]
    else:
        current = a.initial.resolve()
        domains = [('graph', graph_train)]
    for domain, data in domains:
        for offset in range(0, 512, 64):
            # On the first graph block, every numerical retry also executes a
            # fresh direct backward at the accepted scale before any update.
            env['TERN_TRYTE_VERIFY_RETRY'] = '1' if domain == 'graph' and offset == 0 else '0'
            previous = current
            current = stage(f'{domain}-{offset + 64:04}', 'tryte_hnet_adapt',
                            lambda out, previous=previous, offset=offset:
                            [data, out, previous, 64, 2048, .03, 1, offset], cap=120)
        previous = current
        stage(f'{domain}-language-eval', 'tryte_hnet_adapt',
              lambda out: [lang_valid, out, previous, -32, 2048, .03, 1], cap=120)
    previous = current
    stage('final-graph-teacher-forced', 'tryte_hnet_adapt',
          lambda out: [graph_valid, out, previous, -31, 2048, .03, 1], cap=120)
    (a.out / 'completed.json').write_text(json.dumps({
        'wall_seconds': time.monotonic() - started, 'final_outer': str(current),
        'updates_in_run': 512 * len(domains), 'rate': .03, 'maximum_symbols': 2048,
        'quality_limits': 'Frozen original trunk; small random outer; short adaptation; no task-generation score.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
