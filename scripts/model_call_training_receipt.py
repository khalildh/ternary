"""Publish only completed, pinned training/evaluation results; never promote."""
import argparse
import json
from pathlib import Path
from tfs.native_capability import file_hash
from scripts import model_call_seed_pilot as P
from scripts.model_call_matched_receipt import arm_receipt
from scripts.model_call_first_turn import audit


def receipt(out):
    p=P.verify(out)
    training=P.read(out/'training.json');guard=P.read(out/'training_guard.json')
    assert training['completed'] and guard['code']==0 and guard['stop'] is None
    assert guard['metal']['confirmed'] and not guard['metal']['cpu_fallback_seen']
    assert not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
    inventory=P.read(out/'checkpoint.json');candidate=Path(p['candidate'])
    assert inventory['path']==str(candidate)
    for name,digest in inventory['files'].items():assert file_hash(candidate/name)==digest
    for name,entry in P.read(p['source_inventory']).items():assert file_hash(P.RAW/name)==entry['sha256']
    descriptor=P.read(out/'candidate_descriptor.json')
    arms={name:arm_receipt(out/name,descriptor['pins']['checkpoint_sha256'],descriptor['descriptor_id'],chat)
          for name,chat in [('development',True),('frozen_remote',False)]}
    first=audit(out/'frozen_remote')
    assert first==P.read(out/'frozen_remote/first_turn_receipt.json')
    gate=P.read(out/'gates/gate.json');tools=P.read(out/'gates/tools/plan.json')
    assert tools['checkpoints']['seed2']==str(candidate)
    assert tools['checkpoint_metadata_sha256']['seed2']==inventory['files']
    native_guards=[]
    assert len(tools['selected'])==100
    for row in tools['selected']:
        folder=out/'gates/tools/seed2'/f"case{row['case']:03d}"
        g=P.read(folder/'execution.json')
        assert g['command'][1]==str(candidate) and g['returncode']==0 and g['stop_reason'] is None
        assert g['device_env']['TERN_DEVICE']=='gpu' and g['device_env']['TERN_NO_GPU']=='0'
        native_guards.append(g)
    # The unchanged frozen runner calls this arm seed2 internally; bind the
    # actual candidate path and complete file inventory instead of that label.
    language=P.read(out/'gates/language.json')
    for name in ('retention','assistant'):
        g=P.read(out/'gates'/name/'guard.json')
        assert g['code']==0 and g['stop'] is None and not g['leftover_owned_pids'] and not g['leftover_group_pids']
    previous=P.read(P.STAGE/'model_call_diverse_v2/matched_receipt.json')
    return dict(format='signed-call-diverse-learning-result-v1',candidate=str(candidate),
        checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],descriptor_id=descriptor['descriptor_id'],
        preregister_sha256=file_hash(out/'preregister.json'),
        training={**{k:training[k] for k in ('updates','records','positions','targets','seconds','source_unchanged')},
                  'unique_signed_examples':48,'signed_presentations':384,'signed_epochs':8,'distinct_language_examples':128,
                  'sequence_length_range':[min(r['N'] for r in p['rows']),max(r['N'] for r in p['rows'])],
                  'padding':False,'packing':False,'dropped_records':0,'metal_confirmed':True,
                  'peak_rss_kib':guard['peak_group_rss_kib'],'min_free_percent':guard['min_free_percent']},
        optimizer=P.read(out/'optimizer_check.json'),
        development_comparison={'raw':previous['raw']['scores'],'seed2':previous['seed2']['scores'],
                                'diverse64':arms['development']['scores']},
        frozen_remote_archived_scorer=arms['frozen_remote']['scores'],frozen_remote_first_turn=first,
        existing_language={'retention_ce':language['retention']['weighted_ce'],'assistant_ce':language['assistant']['assistant_ce']},
        existing_gates=gate,gate_candidate_binding={'legacy_internal_key':'seed2','actual_checkpoint':str(candidate),
                                                   'plan_sha256':file_hash(out/'gates/tools/plan.json')},
        native_execution=dict(completed_cases=len(native_guards),seconds=sum(g['seconds'] for g in native_guards),
                              min_free_percent=min(g['min_free_percent'] for g in native_guards),
                              peak_rss_bytes=max(g['peak_group_rss_bytes'] for g in native_guards)),
        accepted_remote_tasks=first['task_passes'],promoted=False,
        scope='Bounded calculator CALL learning. Signed loopback service, full Metal model, no supplied CALLs in evaluation. Development is reused; native suite is previously used VALID100. No sort binding, multi-step coordination, general actor, cross-host or TLS claim.',
        artifacts={name:file_hash(out/name) for name in ('preregister.json','training.json','training_guard.json','checkpoint.json','candidate_descriptor.json','optimizer_check.json','remote_receipt.json','frozen_remote/first_turn_receipt.json','gates/gate.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--portable',type=Path,required=True);a=p.parse_args()
    r=receipt(a.out);P.write(a.out/'result.json',r);P.write(a.portable,r)
    print(json.dumps({k:r[k] for k in ('development_comparison','accepted_remote_tasks','existing_gates','promoted')}))
