"""Archive bounded native measurements and aligned summaries, no inference."""
from pathlib import Path
import json
import shutil
import numpy as np
from summarize import summarize

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs'
OUT = Path(__file__).resolve().parent / 'results_20261116'
OUT.mkdir(exist_ok=False)
base = RUNS / 'matched-baseline-v2/baseline-language'
outer = RUNS / 'language512-language-forward'
b, h = (np.load(p / 'documents.npy') for p in (base, outer))
np.testing.assert_array_equal(b[:, :3], h[:, :3])
np.testing.assert_array_equal(b[:, 4], h[:, 4])
training = RUNS / 'outer-adaptation-v1'
blocks = sorted(training.glob('language-[0-9][0-9][0-9][0-9]'))
rows = np.concatenate([np.load(p / 'documents.npy') for p in blocks])
assert len(rows) == 512
probe = np.load(RUNS / 'language512-graph-first-event/cases.npy')
report = dict(
    status='512 language updates saved; graph first block aborted on backward saturation before unsafe update',
    hardware=dict(model='Apple M4 Pro', unified_memory_bytes=25769803776),
    baseline=summarize(base, baseline=True), language512=summarize(outer),
    initial_learning_curve=summarize(training / 'initial-language'),
    graph_teacher_forced=summarize(RUNS / 'language512-graph-forward'),
    graph_first_event_probe=dict(cases=len(probe), valid_legacy_events=int(probe[:, 3].sum()),
                                exact_openers=int(probe[:, 4].sum()), seconds=float(probe[:, 5].sum())),
    training=dict(saved_updates=512, discarded_unsaved_graph_updates=15, frozen_trunk=True,
                  observed_symbols=int(rows[:, 3].sum()), supervised_bytes=int(rows[:, 4].sum()),
                  chunks=int(rows[:, 8].sum()), measured_step_seconds=float(rows[:, 7].sum()),
                  block_wall_seconds=sum(json.loads(p.with_name(p.name+'-guard').joinpath('execution.json').read_text())['seconds'] for p in blocks),
                  learning_rate=.03, outer_parameters=212096, maximum_symbols=2048,
                  source_documents=398, optimizer='global-norm-1 clipped SGD'),
    limitations=['Short adaptation with frozen pretrained trunk, not architecture scaling evidence.',
                 'Forward scoring only; event probe is not full task execution or generation throughput.',
                 'Memory is actual unified process RSS/OS footprint, not isolated peak Metal allocation.',
                 'Compiled skill transport conformance uses calculator and labelled FS fixture; full native package/FS unverified.',
                 'No trained graph checkpoint was saved; language-only checkpoint cannot emit valid initial graph frames.',
                 'No byte-alphabet control or full historical pretraining compute match.'],
    baseline_rows=b.tolist(), language512_rows=h.tolist(), graph_probe_rows=probe.tolist())
report['baseline']['timing_scope'] = 'Forward/head only; excludes context allocation and first GPU sync. Not comparable to H-Net timer; paired aligned rerun pending.'
report['language512']['timing_scope'] = 'Context creation, forward, head, CE and metric accumulation.'
(OUT / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
paths = [base, outer, RUNS/'language512-graph-forward', RUNS/'language512-graph-first-event',
         training/'initial-language', training/'language-language-eval', training/'graph-0064', *blocks,
         RUNS/'length-128', RUNS/'length-512', RUNS/'length-2048', RUNS/'base-language-32']
for path in paths:
    target = OUT / path.name
    target.mkdir()
    guard = path.with_name(path.name+'-guard')
    for filename in ['command.json','execution.json','stdout.log','stderr.log']:
        shutil.copy2(guard/filename, target/filename)
    if (path/'configuration.txt').exists():
        shutil.copy2(path/'configuration.txt', target/'configuration.txt')
print(json.dumps({k:report[k] for k in ['status','training','graph_first_event_probe']},indent=2))
