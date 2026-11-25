"""Native Session2 policy training with exact teacher-proof and provenance gates.

The native executable samples the ordinary M5c policy and executes the compiled
package on Metal. Python scores executed requests/results and constructs signed
training weights. Forced events never receive direct loss. This objective mixes
group-baseline policy gradients, reference-action CE and language replay.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from . import graph_rl as G
from .native import file_sha256
from .native_rollouts import NativeRollouts
from .workflow_score import outcome


def combine_proofs(paths,out):
    """Retain failed witnesses and supersede only their explicitly retried rows."""
    report = None
    rows, sources, superseded = {}, [], []
    identities = ('cases_sha256','source_manifest_sha256','session_manifest_sha256',
                  'binding_manifest_sha256','calls_manifest_sha256','source_total_cases')
    for path in map(Path,paths):
        proof = json.loads(path.read_text())
        if report is None:report = {key:proof[key] for key in identities}
        if any(proof[key] != report[key] for key in identities):
            raise ValueError('cannot combine evidence for different inputs')
        expected = proof.get('expected_indices',list(range(proof['worker'],proof['source_total_cases'],proof['workers'])))
        if [r['source_index'] for r in proof['cases']] != expected:
            raise ValueError('cannot combine unfinished proof')
        sources.append(dict(path=str(path.resolve()),sha256=file_sha256(path),
                            implementation_sha256=proof['implementation_sha256'],source_sha256=proof['source_sha256']))
        for row in proof['cases']:
            index = row['source_index']
            if index in rows:
                if rows[index]['passed'] or rows[index]['id'] != row['id']:
                    raise ValueError('proof overlaps a passing or different candidate')
                superseded.append(rows[index])
            rows[index] = row
    if report is None or set(rows) != set(range(report['source_total_cases'])):
        raise ValueError('combined proof does not cover every candidate')
    if not all(row['passed'] for row in rows.values()):
        raise ValueError('combined proof still contains failures')
    report.update(compiled_verified=True,cases=[rows[i] for i in range(len(rows))],
                  evidence=sources,superseded_failures=superseded,model_selected=False,gpu_executed=False,
                  aggregation_sha256=file_sha256(Path(__file__)))
    G.dump(out,report)
    return report


def verified_cases(directory, proof_paths, package, *, split):
    """Require complete disjoint compiled proofs of this exact immutable file."""
    directory, package = Path(directory), Path(package)
    manifest = json.loads((directory / 'manifest.json').read_text())
    digest = file_sha256(directory / 'cases.json')
    if manifest['split'] != split or digest != manifest['cases_sha256']:
        raise ValueError('dataset split or identity differs')
    cases = json.loads((directory / 'cases.json').read_text())
    if len(cases) != manifest['cases'] or not cases:
        raise ValueError('dataset count differs')
    covered = set()
    for path in proof_paths:
        proof = json.loads(Path(path).read_text())
        if (not proof['compiled_verified'] or proof['cases_sha256'] != digest or
                proof['source_manifest_sha256'] != file_sha256(directory / 'manifest.json')):
            raise ValueError('compiled proof incomplete or for different candidates')
        for name, subdir in [('session', 'session'), ('binding', 'binding_v2'), ('calls', 'calls')]:
            if proof[name + '_manifest_sha256'] != file_sha256(package / subdir / 'manifest.json'):
                raise ValueError('compiled proof package differs')
        for row in proof['cases']:
            index = row['source_index']
            if index in covered or not 0 <= index < len(cases) or not row['passed'] or row['id'] != cases[index]['id']:
                raise ValueError('compiled proof duplicate, failed or mismatched index')
            covered.add(index)
    if covered != set(range(len(cases))):
        raise ValueError('compiled proof does not cover every candidate')
    for case in cases:
        prompt, teacher, mask = case['prompt'], case['teacher'], case['teacher_mask']
        if prompt[:2] != [0, 2] or prompt[-2:] != [4, 3]:
            raise ValueError('explicit single-user chat-v1 prompt required')
        if len(teacher) != len(mask) or not teacher or teacher[-1] != 4 or not mask[-1]:
            raise ValueError('teacher completion/provenance differs')
    return cases


def package_pins(step, package):
    return {key: file_sha256(path) for key, path in {
        'session_manifest_sha256': package / 'session/manifest.json',
        'binding_manifest_sha256': package / 'binding_v2/manifest.json',
        'calls_manifest_sha256': package / 'calls/manifest.json',
        'tokenizer_sha256': step / 'tokenizer.json', 'tools_sha256': step / 'tools.json',
    }.items()}


def requests(cases, group, seed, budget, *, greedy=False):
    return [dict(prompt=c['prompt'], user_span=[2, len(c['prompt'])-2], budget=budget,
                 seed=seed+i*group+j, temp_q16=0 if greedy else G.Q16)
            for i, c in enumerate(cases) for j in range(group)]


def score_context(step, package):
    from .session2 import layouts
    tools = layouts(json.loads((step / 'tools.json').read_text()))
    codec = package / 'session/canonical_fs/codec'
    offsets = np.load(codec / 'token_piece_offsets.npy', mmap_mode='r')
    payload = np.load(codec / 'token_piece_bytes.npy', mmap_mode='r')
    def pieces(token):
        offset, length = map(int, offsets[token])
        if offset < 0 or length < 0 or offset + length > len(payload):
            raise ValueError('invalid UTF8 piece')
        return payload[offset:offset+length].tobytes()
    return tools, pieces


def evaluate(api, cases, tools, pieces, budget, out):
    rows = []
    # Private contexts per attempt; weights are shared within each invocation.
    for first in range(0, len(cases), 16):
        batch = cases[first:first+16]
        samples = api.rollout(requests(batch, 1, 700000+first, budget, greedy=True))
        rows.extend(dict(id=c['id'], family=c['family'], sample=s,
                         **outcome(c, s, tools, pieces)) for c, s in zip(batch, samples))
        G.dump(out, dict(complete=False, rows=rows))
        print(f'native evaluation {len(rows)}/{len(cases)}', flush=True)
    capabilities = sorted({a['capability'] for c in cases for a in c['native_program']})
    by_tool, five_call_by_tool = {}, {}
    for cap in capabilities:
        indices = [i for i, c in enumerate(cases) if any(a['capability'] == cap for a in c['native_program'])]
        by_tool[str(cap)] = dict(n=len(indices), success=sum(rows[i]['success'] for i in indices))
        five = [i for i in indices if len(cases[i]['native_program']) == 5]
        five_call_by_tool[str(cap)] = dict(n=len(five),success=sum(rows[i]['success'] for i in five))
    by_length = {}
    for length in sorted({len(c['native_program']) for c in cases}):
        indices = [i for i,c in enumerate(cases) if len(c['native_program']) == length]
        by_length[str(length)] = dict(n=len(indices),success=sum(rows[i]['success'] for i in indices))
    summary = dict(n=len(rows), success=sum(r['success'] for r in rows), by_tool=by_tool,
                   five_call_by_tool=five_call_by_tool,by_length=by_length,
                   invalid=sum(r['invalid'] for r in rows), stopped=sum(r['stopped'] for r in rows))
    G.dump(out, dict(complete=True, summary=summary, rows=rows))
    return summary


def run(config, *, resume=False, stop_after=0):
    from tokenizers import Tokenizer
    a = SimpleNamespace(**config)
    step, package, out = map(lambda p: Path(p).resolve(), (a.step, a.package, a.out))
    if (a.group < 2 or a.graphs_per_update < 1 or a.group*a.graphs_per_update > 256 or
            a.updates < 1 or a.checkpoint_every < 1 or a.eval_every < 1 or
            a.eval_every % a.checkpoint_every or a.microbatch < 1 or not 1 <= a.budget <= 8192 or
            a.lr <= 0 or a.hint_weight <= 0 or a.replay_weight < 0 or not 0 <= a.policy_weight <= 1):
        raise ValueError('invalid training bounds')
    if stop_after and (stop_after > a.updates or stop_after % a.checkpoint_every):
        raise ValueError('stop boundary must have resumable optimizer state')
    train = verified_cases(a.data, a.proofs, package, split='train')
    dev = verified_cases(a.development, a.development_proofs, package, split='development')
    if a.updates * a.graphs_per_update > len(train):
        raise ValueError('distinct training examples required per update')
    if {tuple(c['prompt']) for c in train} & {tuple(c['prompt']) for c in dev}:
        raise ValueError('development prompts overlap training')
    if max(len(c['teacher']) for c in train+dev) > a.budget:
        raise ValueError('event budget truncates verified reference')
    if max(len(c['prompt'])+a.budget for c in train+dev) >= 2048:
        raise ValueError('this training entry point supports actual contexts below 2048')
    retention = G.load_retention(getattr(a,'retention',None),step)
    retention_weight = getattr(a,'retention_weight',0)
    if retention_weight < 0 or retention_weight and not retention:
        raise ValueError('positive retention weight requires compatible original documents')
    pins = package_pins(step, package)
    signature = dict(config=config, pins=pins, inputs={str(p):file_sha256(Path(p)) for p in
        [*a.proofs, *a.development_proofs, str(Path(a.data)/'cases.json'),
         str(Path(a.development)/'cases.json'), a.binary, a.trainer]},
         source_checkpoint={p.name:file_sha256(p) for p in sorted(step.glob('*.npy'))},
         source_code={name:file_sha256(Path(__file__).parent/name) for name in
                      ('workflow_rl.py','workflow_score.py','native_rollouts.py','graph_rl.py')})
    if retention:
        signature['retention_sha256'] = file_sha256(Path(a.retention))
    optimized = getattr(a,'native_optimizations',False)
    if optimized:
        qualification = Path(a.qualification_report)
        evidence = json.loads(qualification.read_text())
        if (not evidence['exact_parity'] or not evidence['long_forced_history_exercised'] or
                evidence['binary_sha256'] != file_sha256(Path(a.binary)) or evidence['pins'] != pins):
            raise ValueError('optimized native execution lacks matching long-history parity proof')
        signature['qualification_sha256'] = file_sha256(qualification)
    out.mkdir(parents=True, exist_ok=resume)
    if resume:
        if json.loads((out/'config.json').read_text()) != signature:
            raise ValueError('resume inputs or configuration changed')
        records = G.resumable_records(json.loads((out/'progress.json').read_text())) if (out/'progress.json').exists() else []
        step = Path(records[-1]['checkpoint']) if records else step
    else:
        G.dump(out/'config.json', signature)
        records = []
    completed = records[-1]['iteration'] if records else 0
    # Training order is reproducible and family-balanced by shuffling the whole
    # immutable source once. No development outcomes enter the training stream.
    permutation = np.random.default_rng(a.seed).permutation(len(train))
    train = [train[int(i)] for i in permutation]
    tools, pieces = score_context(step, package)
    tokenizer = Tokenizer.from_file(str(step/'tokenizer.json'))
    G.check_corpus(a.replay, tokenizer, tools.v0)
    replay = np.memmap(a.replay, dtype=np.uint32, mode='r')
    # The ordinary text corpus has no externally forced result targets.
    replay_mask_path = Path(a.replay).with_suffix('.mask.bin')
    replay_mask = np.memmap(replay_mask_path, dtype=np.uint8, mode='r') if replay_mask_path.exists() else None
    if replay_mask is not None and len(replay_mask) != len(replay):
        raise ValueError('language replay mask length differs')
    environment = G.trainer_env(a.device) | {'TERN_METAL_HEAP_WINDOW_MB':'16',
        'TERN_NATIVE_SKIP_IDLE':str(int(optimized)), 'TERN_NATIVE_FORCED_PREFILL':str(int(optimized))}
    def api(checkpoint, directory):
        return NativeRollouts(checkpoint, package, package/'binding_v2', a.binary, directory,
                              pins, environment=environment, timeout=a.rollout_timeout)
    if not (out/'baseline_summary.json').exists():
        baseline = evaluate(api(step,out/'baseline_rollouts'),dev,tools,pieces,a.budget,out/'baseline.json')
        G.dump(out/'baseline_summary.json', dict(tools=baseline,language_ce=G.language_eval(step,a,out/'baseline_language.log')))
    trainer = G.persistent_trainer(a, step)
    try:
        for iteration in range(completed+1, min(a.updates,stop_after or a.updates)+1):
            start = time.monotonic()
            first = (iteration-1)*a.graphs_per_update
            cases = train[first:first+a.graphs_per_update]
            samples = api(step,out/f'rollouts_{iteration:04d}').rollout(
                requests(cases,a.group,a.seed+first*a.group,a.budget))
            groups, traces = [], []
            for i,c in enumerate(cases):
                ss = samples[i*a.group:(i+1)*a.group]
                scores = [outcome(c,s,tools,pieces) for s in ss]
                rewards = [s['reward'] for s in scores]
                aux = [(c['prompt']+c['teacher'],[0]*len(c['prompt'])+c['teacher_mask'],round(a.hint_weight*G.Q16))]
                rng = np.random.default_rng([a.seed,1000000,first+i])
                offset = int(rng.integers(0,len(replay)-a.replay_length-1))
                ids = replay[offset:offset+a.replay_length+1].astype(int).tolist()
                mask = [0]+(replay_mask[offset+1:offset+a.replay_length+1].astype(int).tolist()
                            if replay_mask is not None else [1]*a.replay_length)
                aux.append((ids,mask,round(a.replay_weight*G.Q16)))
                if retention:
                    original,_ = G.retention_example(retention,a.seed,first+i,retention_weight)
                    aux.append(original)
                groups.append((ss,rewards,aux))
                traces.append(dict(id=c['id'],family=c['family'],samples=ss,scores=scores,
                                   advantages=G.advantages(rewards).tolist()))
            arrays, scale = G.grouped_batch(groups,round(a.policy_weight*G.Q16))
            if arrays[0].shape[0] % a.microbatch:
                raise ValueError('microbatch must divide conversation rows')
            batch = out/f'batch_{iteration:04d}'
            batch.mkdir(exist_ok=resume)
            for name,array in zip(('tok','tgt','weights'),arrays):np.save(batch/f'{name}.npy',array)
            G.dump(batch/'rollouts.json',traces)
            dest = out/f'step_{iteration:04d}'
            full = iteration % a.checkpoint_every == 0 or iteration == a.updates
            fields = ['step',str(batch),str(dest),str(iteration),str(int(full))]
            if any(any(c in v for c in '\t\r\n') for v in fields):raise ValueError('invalid protocol path')
            response = trainer.request('\t'.join(fields),('trained',))
            (batch/'train.log').write_text('\n'.join(' '.join(row) for row in response)+'\n')
            G.dump(dest/'native_bundle.json',dict(version=1,tool_weights=str(package),pins=pins))
            step = dest
            record = dict(iteration=iteration,checkpoint=str(step),resumable=full,
                          cases=[c['id'] for c in cases],shape=list(arrays[0].shape),
                          success=sum(s['success'] for t in traces for s in t['scores']),
                          attempts=len(samples),gradient_scale=scale,
                          rl_groups=sum(bool(np.any(G.advantages(r))) for _,r,_ in groups),
                          saturations=np.load(step/'saturations.npy').tolist(),
                          backward_scale=np.load(step/'backward_scale.npy').tolist(),seconds=time.monotonic()-start)
            records.append(record);G.dump(out/'progress.json',records)
            if full and a.prune_inference:
                G.prune_inference_snapshots(out,records);G.dump(out/'progress.json',records)
            print(json.dumps(record),flush=True)
            if iteration % a.eval_every == 0 or iteration == a.updates:
                score = evaluate(api(step,out/f'eval_{iteration:04d}_rollouts'),dev,tools,pieces,
                                 a.budget,out/f'eval_{iteration:04d}.json')
                ce = G.language_eval(step,a,out/f'eval_{iteration:04d}_language.log')
                G.dump(out/f'eval_{iteration:04d}_summary.json',dict(iteration=iteration,tools=score,language_ce=ce))
    finally:
        trainer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int,default=0)
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()),resume=args.resume,stop_after=args.stop_after)
