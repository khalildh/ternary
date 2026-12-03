"""Archive the complete three-seed 128-node experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    root = Path(__file__).resolve().parents[1]
    runs, rows, inputs = {}, {}, set()
    for seed in (0, 1, 2):
        for variant in ('block', 'onehop'):
            path = a.runs / f'{variant}-s{seed}.json'
            r = json.loads(path.read_text())
            assert r['seed'] == seed and r['variant'] == variant
            assert r['names'] == 128 and r['dim'] == 256 and r['width'] == 16
            assert r['training_steps'] == 2000 and r['batch'] == 8 and r['overlap'] == 0
            assert r['training_hops'] == (4 if variant == 'block' else 1)
            assert r['alpha_q16'] == (32768 if variant == 'block' else 65536)
            assert r['evaluation_examples'] == 512 and r['history'][-1]['step'] == 2000
            assert hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest() == r['checkpoint_sha256']
            for name, digest in r['source_sha256'].items():
                assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
            inputs.add(r['input_sha256'])
            intervals = (0, 1, 2, 4, 8) if variant == 'block' else (1,)
            assert len(r['results']) == len(intervals)
            assert {q['reset_interval'] for q in r['results']} == set(intervals)
            for q in r['results']:
                assert q['depth'] == 1000 and q['examples'] == 512
                assert len(q['per_step_correct']) == 1000
                assert all(0 <= x <= 512 for x in q['per_step_correct'])
                assert q['trajectory_correct']['1000'] + sum(q['first_failure'].values()) == 512
                for d in (1, 4, 12, 100, 1000):
                    failed = sum(v for k, v in q['first_failure'].items() if int(k) <= d)
                    assert q['trajectory_correct'][str(d)] == 512-failed
                rows[variant, seed, q['reset_interval']] = q
            runs[variant, seed] = path
        assert json.loads(runs['block', seed].read_text())['training_input_sha256'] == r['training_input_sha256']
    assert len(inputs) == 1
    lines = ['# 128-node cycles, 1,000 transitions', '',
             'Three seeds, 512 evaluation graphs per seed. Fresh 128-node single cycles; every intermediate prediction is checked. Models train from scratch for 2,000 updates (batch eight), with four-step trace supervision or the one-hop control. No further training occurs during long evaluation.', '',
             '## Complete-trajectory accuracy (%)', '',
             '| Feedback | Steps | Seed 0 | Seed 1 | Seed 2 | Pooled |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    conditions = [('block', 0, 'Internal only'), ('block', 1, 'Discrete only, same checkpoint'),
                  ('block', 2, 'Hybrid every 2'), ('block', 4, 'Hybrid every 4'),
                  ('block', 8, 'Hybrid every 8'), ('onehop', 1, 'Discrete only, one-hop-trained')]
    for variant, interval, label in conditions:
        for depth in (1, 4, 12, 100, 1000):
            values = [rows[variant, seed, interval]['trajectory_correct'][str(depth)] for seed in (0, 1, 2)]
            scores = ' | '.join(f'{100*v/512:.2f}' for v in values)
            lines.append(f'| {label} | {depth} | {scores} | {100*sum(values)/1536:.2f} |')
    lines += ['', '## Final-node accuracy at step 1,000 (%)', '',
              '| Feedback | Seed 0 | Seed 1 | Seed 2 | Pooled |',
              '| --- | ---: | ---: | ---: | ---: |']
    for variant, interval, label in conditions:
        values = [rows[variant, seed, interval]['per_step_correct'][-1] for seed in (0, 1, 2)]
        scores = ' | '.join(f'{100*v/512:.2f}' for v in values)
        lines.append(f'| {label} | {scores} | {100*sum(values)/1536:.2f} |')
    lines += ['', '## Interpretation and controls', '',
              '- This is retraining at 128 nodes, not transferring the 16-node checkpoint to unseen identities. Fixed one-hot source/destination encodings expand D from 32 to 256; triadic branch width remains 16. Total parameters increase from 13,920 to 369,408, with 90,368 learned parameters. Query/value routes, graph encodings and readout remain fixed.',
              '- All feedback variants within a block-trained seed use identical weights and the trained Q16 residual scale 32768. The separately one-hop-trained model retains scale 65536. Correct target nodes are never fed back. The 1/4/12-step scores distinguish failure to learn short transitions from failure of long recurrence.',
              '- A 128-node cycle contains 128 distinct transitions. A 1,000-step trajectory traverses it seven full times plus 104 steps. This is a larger structured lookup task, not a 1,000-distinct-node path or raw-text reasoning.',
              '- For deterministic resets every 1/2/4/8 steps, 128 is a multiple of the reset interval. A completely correct first lap returns to the same predicted-node embedding and reset phase; later laps then repeat the same computation. The test executes all 1,000 updates, but these are not 1,000 independent decisions. Uninterrupted latent state need not return to the same vector after one lap.',
              '- CPU matrices use int64 throughout. SciPy CSR products skip exact zeros; sparse versus dense integer training matches full optimizer state and gradients. Floating-point arithmetic is used only for reports and choosing which equivalent matrix-product implementation to execute.',
              '- Inference caches unchanged memory K/V and executes the query row. Full reference logits match at all 13 test steps, every reset interval, both 16 and 128 nodes; each final checkpoint additionally matches all 12 steps at intervals 0/1/8 on eight cases. All 1,000 query updates are actually executed; no cycle extrapolation is used.',
              '- Three seeds run concurrently on a shared Mac; timings in the raw files are not a controlled speed comparison. Checkpoint hashes, source hashes, training histories, per-step counts and first-error histograms are retained. Checkpoint binaries are local outputs.', '',
              '## Reproduce', '', '```sh',
              'uv pip install --python .venv/bin/python --target build/step-loops-deps --no-deps scipy==1.17.1',
              'export PYTHONPATH=build/step-loops-deps:. TERN_NO_GPU=1 TERN_DEVICE=cpu',
              'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1',
              'python -m pytest -q -n0 tests/test_large_graph_loops.py tests/test_step_loops.py \\',
              '  tests/test_hybrid_step_loops.py tests/test_looped_triadic_ffn.py',
              'for seed in 0 1 2; do', '  for variant in block onehop; do',
              '    python -m triadic.large_graph_run --seed "$seed" --variant "$variant" \\',
              '      --out "build/step-loops-128/${variant}-s${seed}.json"',
              '  done', 'done',
              'python -m triadic.large_graph_report --runs build/step-loops-128 \\',
              '  --out docs/results/step_supervised_loops/nodes128', '```', '']
    a.out.mkdir(parents=True)
    for path in runs.values():
        shutil.copy2(path, a.out/path.name)
    (a.out/'README.md').write_text('\n'.join(lines))
    print(a.out/'README.md')


if __name__ == '__main__':
    main()
