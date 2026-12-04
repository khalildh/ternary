"""Archive completed joint-block runs without selecting seeds or checkpoints."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from .actor_graph_curriculum import leaf


def archive(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(lambda: dict(examples=0, complete=0, pc_correct=0, seconds=0.0))
    failures = defaultdict(Counter)
    operations = defaultdict(Counter)
    details = defaultdict(Counter)
    checks = Counter()
    runs = []
    seen = set()
    cases = {}
    feedback_pairs = defaultdict(dict)
    with gzip.open(out / 'episodes.jsonl.gz', 'wt') as stream:
        for variant, prefix in [('raw', 'joint-actor'), ('normalized', 'joint-actor-normalized')]:
            for seed in range(3):
                train = Path(f'build/{prefix}-s{seed}')
                evaluation = Path(f'build/joint-actor-{variant}-eval-s{seed}')
                report = json.loads((evaluation / 'report.json').read_text())
                training = json.loads((train / 'training.json').read_text())
                assert training['steps'] == 6000 and report['checkpoint_unchanged']
                assert report['checkpoint_sha256'] == training['checkpoint_sha256']
                for name, source in [('training', train / 'training.json'), ('evaluation', evaluation / 'report.json')]:
                    shutil.copyfile(source, out / f'{variant}-s{seed}-{name}.json')
                with np.load(train / 'model.npz') as params:
                    parameter_count = sum(v.size for n, v in params.items() if not n.endswith('.e'))
                    parameter_bytes = sum(v.nbytes for v in params.values())
                runs.append(dict(variant=variant, seed=seed, parameter_count=parameter_count,
                                 parameter_array_bytes=parameter_bytes,
                                 checkpoint_sha256=report['checkpoint_sha256']))
                for row in report['summary']:
                    group = groups[(variant, row['interval'], row['calls'])]
                    for field in group:
                        group[field] += row[field]
                checks['state_preservation'] += report['state_preservation_checks']
                checks['cross_owner_visible_rows'] += report['cross_owner_visible_rows']
                for line in (evaluation / 'episodes.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    row['variant'] = variant
                    identity = (row['requested_calls'], row['index'])
                    key = (variant, seed, row['interval'], *identity)
                    assert key not in seen
                    seen.add(key)
                    signature = json.dumps([row['case'], row['expected_pcs']], sort_keys=True)
                    assert cases.setdefault(identity, signature) == signature
                    feedback_pairs[(variant, seed, *identity)][row['interval']] = row
                    # The old judge uses alternating child books; this model
                    # explicitly requests raw child results. Recompute its
                    # auxiliary prefix statistic with the same raw-book
                    # requests already used by the complete-success judge.
                    value = row['case']['start']
                    wanted = []
                    for step in row['case']['steps']:
                        wanted.append(leaf(value, step['token'], step['right'], 2))
                        value = step['value']
                    row['correct_call_prefix'] = 0
                    for actual, expected in zip(row['actual_requests'], wanted):
                        if actual != expected:
                            break
                        row['correct_call_prefix'] += 1
                    row['first_pc_error'] = next((i for i, (got, want) in enumerate(
                        zip(row['predicted_pcs'][:row['requested_calls']], row['expected_pcs']))
                        if got != want), None)
                    row['pc_prefix_correct'] = row['first_pc_error'] is None
                    stream.write(json.dumps(row) + '\n')
                    key = f"{variant}-interval{row['interval']}"
                    detail = details[f"{key}-calls{row['requested_calls']}"]
                    for field in ('complete_chain', 'correct_ordered_requests', 'answer_correct',
                                  'filesystem_correct', 'halted', 'pc_path_correct', 'pc_prefix_correct'):
                        detail[field] += bool(row[field])
                    detail['examples'] += 1
                    if not row['complete_chain']:
                        failures[key][row['error'] or 'wrong request, answer, or tool result'] += 1
                    checks['compiled_tool_events'] += len(row['events'])
                    if row['complete_chain']:
                        for step in row['case']['steps']:
                            operations[key][f"{step['skill']}:{step['op']}"] += 1
    data = Path('build/actor-graph-curriculum-v2')
    inputs = {name: hashlib.sha256((data / name).read_bytes()).hexdigest()
              for name in ['manifest.json', 'train.graphs.json']}
    assert len(seen) == 2 * 3 * 2 * 7 * 64
    paired = defaultdict(Counter)
    for (variant, *_), pair in feedback_pairs.items():
        a, b = pair[1], pair[2]
        paired[variant]['examples'] += 1
        for field in ('actual_requests', 'events', 'answer', 'complete_chain'):
            paired[variant][field + '_equal'] += a[field] == b[field]
        paired[variant]['latent_histories_differ'] += a['latent_hashes'] != b['latent_hashes']
    sources = ['tfs/joint_actor_block.py', 'tfs/joint_actor_eval.py',
               'tfs/joint_actor_probe.py', 'tfs/joint_actor_report.py',
               'tests/test_joint_actor_block.py']
    result = dict(
        runs=runs, data_sha256=inputs, checks=dict(checks),
        source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources},
        summary=[dict(variant=v, interval=i, calls=n, **g)
                 for (v, i, n), g in sorted(groups.items())],
        failures=dict(failures), successful_operations=dict(operations), detail=dict(details),
        paired_feedback=dict(paired),
    )
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    archive(parser.parse_args().out)
