"""Archive the frozen latent/discrete actor-chain comparison."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows = []; reports = []
    for run in a.runs:
        report = json.loads((run/'report.json').read_text()); reports.append(report)
        rows.extend(json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines())
        (a.out/(run.name+'.json')).write_text(json.dumps(report, indent=2)+'\n')
    assert len({r['child_checkpoint_sha256'] for r in reports}) == 1
    cases = {}; groups = {}; seen = set()
    for row in rows:
        key = (row['requested_calls'], row['index'])
        signature = json.dumps(row['case'], sort_keys=True)
        assert cases.setdefault(key, signature) == signature, 'unpaired evaluation cases'
        condition = (row['seed'], row['reset_interval'])
        identity = (*condition, *key)
        assert identity not in seen, 'duplicate episode'
        seen.add(identity); groups.setdefault(condition, set()).add(key)
    assert all(keys == set(cases) for keys in groups.values()), 'incomplete comparison'
    with gzip.GzipFile(str(a.out/'episodes.jsonl.gz'), 'wb', mtime=0) as f:
        f.write(('\n'.join(json.dumps(r) for r in rows)+'\n').encode())
    table = []
    for length in (2, 4, 5, 7, 8, 12, 16):
        line = {'calls': length}
        for interval, name in ((0, 'internal'), (1, 'discrete'), (2, 'hybrid')):
            batch = [r for r in rows if r['requested_calls']==length and r['reset_interval']==interval]
            line[name] = dict(correct=sum(r['complete_chain'] for r in batch),
                examples=len(batch), transitions=sum(r['transition_correct'] for r in batch),
                ordered_calls=sum(r['correct_ordered_requests'] for r in batch))
        table.append(line)
    source_names = ['tfs/latent_actor_chains.py','triadic/query_loop.py',
                    'triadic/hybrid_step_loops.py','tfs/actor_mid.py','tfs/region.py',
                    'examples/wire/actor_multi_skill_net.tern','tests/test_latent_actor_chains.py']
    result = dict(table=table, episodes=len(rows), seeds=sorted({r['seed'] for r in rows}),
        explicit_state_checks=sum(r['explicit_state_checks'] for r in rows),
        query_resets=sum(r['query_resets'] for r in rows),
        forbidden_attention=sum(r['forbidden_attention'] for r in rows),
        checkpoint_unchanged=all(r['checkpoints_unchanged'] for r in reports),
        errors=dict(Counter(r['error'] for r in rows if r['error'])),
        errors_by_interval={str(i):dict(Counter(r['error'] for r in rows
            if r['error'] and r['reset_interval']==i)) for i in (0, 1, 2)},
        successful_hybrid_operations=dict(Counter(f"{s['skill']}:{s['op']}"
            for r in rows if r['reset_interval']==2 and r['complete_chain']
            for s in r['case']['steps'])),
        sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in source_names},
        dataset_sha256=hashlib.sha256(Path('build/actor-graph-curriculum-v2/manifest.json').read_bytes()).hexdigest())
    (a.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# Frozen latent/discrete recurrence driving actor tool chains', '',
             '| Calls | Internal only | Discrete every step | Hybrid every 2 |',
             '|---|---:|---:|---:|']
    for r in table:
        fields = [f"{r[k]['correct']}/{r[k]['examples']}" for k in ('internal','discrete','hybrid')]
        lines.append(f"| {r['calls']} | " + ' | '.join(fields) + ' |')
    lines += ['', 'Complete ordered calls, exact skill events, final filesystem, answer and halt.',
              'Three frozen transition seeds share one frozen learned child decoder; same cases and layouts.',
              'No retraining or correct intermediate-node/result feedback.',
              'See [protocol and limits](../../latent_actor_chains.md).']
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
