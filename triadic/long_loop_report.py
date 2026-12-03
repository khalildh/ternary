"""Validate and archive 100/1000-step integer recurrence comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--training', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    records, files, inputs = {}, [], set()
    for depth in (100, 1000):
        for seed in (0, 1, 2):
            for kind, pattern, intervals in (
                ('block', 'block-trace', (0, 1, 2, 4, 8)),
                ('onehop', 'onehop-trace', (1,)),
            ):
                path = a.runs / f'{kind}-s{seed}-d{depth}.json'
                data = json.loads(path.read_text())
                assert data['arithmetic'] == 'integer CPU'
                assert data['checkpoint_pattern'] == pattern
                assert data['execution'] == ('internal' if kind == 'block' else 'chunked')
                assert data['graph_nodes'] == 16 and data['evaluation_seed'] == 913572
                inputs.add(data['input_sha256'])
                rows = data['results']
                assert len(rows) == len(intervals)
                assert {r['reset_interval'] for r in rows} == set(intervals)
                trained = json.loads((a.training / f'{pattern}-s{seed}.json').read_text())
                for r in rows:
                    assert r['seed'] == seed and r['depth'] == depth and r['examples'] == 512
                    assert r['checkpoint_sha256'] == trained['checkpoint_sha256']
                    assert r['alpha_q16'] == (32768 if kind == 'block' else 65536)
                    assert len(r['per_step_correct']) == depth
                    assert r['final_correct'] == r['per_step_correct'][-1]
                    assert all(0 <= n <= 512 for n in r['per_step_correct'])
                    assert 0 <= r['all_steps_correct'] <= min(r['per_step_correct'])
                    assert sum(r['first_failure'].values()) + r['all_steps_correct'] == 512
                    assert all(1 <= int(k) <= depth for k in r['first_failure'])
                    records[depth, seed, kind, r['reset_interval']] = r
                files.append(path)
    assert len(inputs) == 1, 'all depths/conditions must use the same graph/query cases'
    for (depth, seed, kind, interval), r in records.items():
        if depth == 1000:
            assert r['per_step_correct'][:100] == records[100, seed, kind, interval]['per_step_correct']
            prefix_failures = {k: v for k, v in r['first_failure'].items() if int(k) <= 100}
            assert prefix_failures == records[100, seed, kind, interval]['first_failure']
    lines = [
        '# Long-execution follow-up: 100 and 1,000 transitions', '',
        'Same saved checkpoints, no retraining, integer CPU execution. Each condition uses the same 512 graph/query cases in each of three seeds. Every intermediate prediction is checked. The 100-step correct-count vectors match the first 100 steps of the 1,000-step runs.', '',
        'The block-trace checkpoint was trained on four steps. Internal-only never resets; discrete-only resets every step; hybrids reset every 2/4/8 steps inside a single recurrent forward. The separately trained one-hop control feeds back its own prediction between calls. Residual scales remain as trained (Q16 32768 and 65536 respectively).', '',
        '## Entire trajectory correct (cases out of 512)', '',
        '| Depth | Condition | Seed 0 | Seed 1 | Seed 2 |',
        '| ---: | --- | ---: | ---: | ---: |',
    ]
    conditions = [('block', 0, 'Internal only'), ('block', 1, 'Discrete only, same checkpoint'),
                  ('block', 2, 'Hybrid, reset every 2'), ('block', 4, 'Hybrid, reset every 4'),
                  ('block', 8, 'Hybrid, reset every 8'), ('onehop', 1, 'Discrete only, one-hop-trained')]
    for depth in (100, 1000):
        for kind, interval, label in conditions:
            values = ' | '.join(str(records[depth, seed, kind, interval]['all_steps_correct']) for seed in (0, 1, 2))
            lines.append(f'| {depth} | {label} | {values} |')
    lines += ['', '## Final-node accuracy (%)', '',
              '| Depth | Condition | Seed 0 | Seed 1 | Seed 2 |',
              '| ---: | --- | ---: | ---: | ---: |']
    for depth in (100, 1000):
        for kind, interval, label in conditions:
            values = ' | '.join(f"{100*records[depth, seed, kind, interval]['final_correct']/512:.2f}" for seed in (0, 1, 2))
            lines.append(f'| {depth} | {label} | {values} |')
    lines += ['', '## Scope and reproduction', '',
              'These are repeated traversals of 16-node cycles, not 100 or 1,000 distinct nodes. Fixed graph encodings/query/value routes remain in place. The result measures execution stability in this structured task; it does not establish arbitrary-depth reasoning or an advantage over discrete-only feedback. Resets use predicted nodes, never targets, through explicit integer argmax/embedding lookup in the executor.', '',
              'Seeds ran in three concurrent CPU processes. Recorded elapsed times include contention and are not a speed benchmark. No GPU or additional training was used. Checkpoint hashes match the original training records. Raw files preserve every per-step correct count and first-error histogram.', '',
              '```sh',
              'for depth in 100 1000; do',
              '  for seed in 0 1 2; do',
              '    TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.hybrid_step_loops \\',
              '      --checkpoints build/step-loops-main --out "build/step-loops-long/block-s${seed}-d${depth}.json" \\',
              '      --depth "$depth" --seeds "$seed"',
              '    TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.hybrid_step_loops \\',
              '      --checkpoints build/step-loops-main --out "build/step-loops-long/onehop-s${seed}-d${depth}.json" \\',
              '      --depth "$depth" --seeds "$seed" --pattern onehop-trace --intervals 1 --execution chunked',
              '  done', 'done',
              'python -m triadic.long_loop_report --runs build/step-loops-long \\',
              '  --training build/step-loops-main --out docs/results/step_supervised_loops/long_execution',
              '```', '']
    a.out.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, a.out / path.name)
    root = Path(__file__).resolve().parents[1]
    names = ['triadic/hybrid_step_loops.py', 'triadic/step_loops.py', 'tern/intref_hybrid.py',
             'triadic/long_loop_report.py']
    hashes = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}
    (a.out / 'source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    (a.out / 'README.md').write_text('\n'.join(lines))
    print(a.out / 'README.md')


if __name__ == '__main__':
    main()
