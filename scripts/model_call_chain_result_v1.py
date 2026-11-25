"""Checkpoint-bound joint learning receipt with unchanged acceptance gates."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_seed_pilot as P
from scripts.model_call_first_turn import audit
from scripts.model_call_matched_receipt import arm_receipt
from tfs.native_capability import file_hash


def receipt(out):
    plan = P.verify(out)
    candidate = Path(plan['candidate']); inventory = D.read(out / 'checkpoint.json')
    assert inventory['path'] == str(candidate)
    for name, digest in inventory['files'].items(): assert file_hash(candidate / name) == digest
    descriptor = D.read(out / 'candidate_descriptor.json')
    training = D.read(out / 'training.json'); guard = D.read(out / 'training_guard.json')
    assert training['completed'] and guard['code'] == 0 and guard['stop'] is None
    assert guard['metal']['confirmed'] and not guard['metal']['cpu_fallback_seen']
    assert not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
    remote = {name: arm_receipt(out / name, descriptor['pins']['checkpoint_sha256'], descriptor['descriptor_id'], chat)
              for name, chat in [('development', True), ('frozen_remote', False)]}
    first = audit(out / 'frozen_remote')
    if (out / 'frozen_remote/first_turn_receipt.json').exists():
        assert first == D.read(out / 'frozen_remote/first_turn_receipt.json')
    else: D.save(out / 'frozen_remote/first_turn_receipt.json', first)
    chain = {}; tokenizer = Tokenizer.from_file(str(P.PACKAGE / 'tokenizer.json'))
    evaluation = D.read(out / 'chain_evaluation/plan.json')
    for name in ('frozen', 'development'):
        score = D.read(out / f'chain_evaluation/{name}_receipt.json')
        assert score['checkpoint']['checkpoint_sha256'] == descriptor['pins']['checkpoint_sha256']
        assert score['checkpoint']['descriptor_id'] == descriptor['descriptor_id'] and score['cases'] == 8
        details = []
        for row, case in zip(score['rows'], evaluation['arms'][name]):
            assert row['case'] == case['case_id']; folder = Path(case['path'])
            assert row['guard_sha256'] == file_hash(folder / 'guard.json')
            assert row['execution_sha256'] == file_hash(folder / 'execution.json')
            g = D.read(folder / 'guard.json'); e = D.read(folder / 'execution.json')
            assert g['code'] == 0 and g['stop'] is None and not g['leftover_owned_pids'] and not g['leftover_group_pids']
            traces = np.load(folder / 'model.sampled.npy')
            policy = [int(t[1]) for t in traces if t[0] == 0 and t[2] == 0 and t[13] == 1 and t[14] == 0]
            details.append(dict(case=case['case_id'], seconds=g['seconds'], sampled_tokens=e['sampled_tokens'],
                termination=np.load(folder / 'model.termination.npy').tolist(),
                policy_prefix=tokenizer.decode(policy[:32], skip_special_tokens=False),
                policy_suffix=tokenizer.decode(policy[-16:], skip_special_tokens=False),
                evidence_sha256={f: file_hash(folder / f) for f in ('authenticated_frames.json', 'requests.json', 'model.arena.npy', 'model.calls.npy', 'model.sampled.npy')}))
        chain[name] = dict(scores=score, executions=details)
    gate = D.read(out / 'gates/gate.json'); tools = D.read(out / 'gates/tools/plan.json')
    assert tools['checkpoints']['seed2'] == str(candidate) and tools['checkpoint_metadata_sha256']['seed2'] == inventory['files']
    native = []
    assert len(tools['selected']) == 100
    for row in tools['selected']:
        g = D.read(out / 'gates/tools/seed2' / f"case{row['case']:03d}" / 'execution.json')
        assert g['command'][1] == str(candidate) and g['returncode'] == 0 and g['stop_reason'] is None
        assert g['device_env']['TERN_DEVICE'] == 'gpu' and g['device_env']['TERN_NO_GPU'] == '0'
        native.append(g)
    for name in ('retention', 'assistant'):
        g = D.read(out / 'gates' / name / 'guard.json')
        assert g['code'] == 0 and g['stop'] is None and not g['leftover_owned_pids'] and not g['leftover_group_pids']
    combined = {**gate['gates'], 'frozen_single_call': remote['frozen_remote']['scores']['task_passes'] == 4,
                'frozen_single_call_first_turn': first['task_passes'] == 4, 'frozen_chain': chain['frozen']['scores']['passes'] == 8}
    teacher = D.read(D.STAGE / 'model_call_chain_data_v1/teacher_audit.json')
    assert teacher['passed'] == 64 and teacher['signed_requests'] == 192 and teacher['protected_replies'] == 192
    language = D.read(out / 'gates/language.json')
    return dict(format='signed-chain-joint-result-v1', candidate=str(candidate),
        checkpoint_sha256=descriptor['pins']['checkpoint_sha256'], descriptor_id=descriptor['descriptor_id'],
        preregister_sha256=file_hash(out / 'preregister.json'), training=training,
        mixture={k: plan[k] for k in ('unique_chains', 'chain_presentations', 'unique_single_calls', 'single_presentations',
                                     'distinct_native_replay', 'distinct_language_replay', 'native_replay_groups')},
        context=dict(min_tokens=min(r['N'] for r in plan['rows']), max_tokens=max(r['N'] for r in plan['rows']),
                     batch_size=1, padding=False, packing=False, clipping=False, dropped_records=0),
        gpu=dict(device='Apple M4 Pro Metal', peak_rss_kib=guard['peak_group_rss_kib'], min_free_percent=guard['min_free_percent']),
        teacher=dict(cases=64, per_list_length=16, signed_requests=192, protected_replies=192, supervised_chat_end_targets=64,
                     audit_sha256=file_hash(D.STAGE / 'model_call_chain_data_v1/teacher_audit.json')),
        remote={k: v['scores'] for k, v in remote.items()}, frozen_remote_first_turn=first, chains=chain,
        language=dict(retention_ce=language['retention']['weighted_ce'], assistant_ce=language['assistant']['assistant_ce'], deltas=gate['language_deltas']),
        native=dict(metrics=gate['tools'], completed_cases=100, seconds=sum(g['seconds'] for g in native),
                    min_free_percent=min(g['min_free_percent'] for g in native), peak_rss_bytes=max(g['peak_group_rss_bytes'] for g in native)),
        gates=combined, all_gates_pass=all(combined.values()), promoted=False,
        scope='One bounded joint run from RAW896. Real signed local services, full Metal model, independent contexts. Development is diagnostic; frozen gates are reused acceptance checks. No automatic promotion or subsequent run.',
        artifacts={name: file_hash(out / name) for name in ('preregister.json', 'dataset/manifest.json', 'training.json', 'training_guard.json',
            'checkpoint.json', 'candidate_descriptor.json', 'remote_receipt.json', 'frozen_remote/first_turn_receipt.json',
            'chain_evaluation/plan.json', 'chain_evaluation/frozen_receipt.json', 'chain_evaluation/development_receipt.json', 'gates/gate.json')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); p.add_argument('--portable', type=Path, required=True)
    args = p.parse_args(); result = receipt(args.out)
    D.save(args.out / 'result.json', result); D.save(args.portable, result)
    print(json.dumps(dict(candidate=result['candidate'], gates=result['gates'], all_gates_pass=result['all_gates_pass'], promoted=False)), flush=True)
