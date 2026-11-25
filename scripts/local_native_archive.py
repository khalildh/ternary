"""Pinned local-run archive operator; run only under the owner's resource guard.

Preflight writes small receipts only. Materialize is a separate, explicitly
leased operation. Neither mode launches a model, compiler, GPU or data replay.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crowd import agent_package as P
from tfs import native_rebind_plan as R
from tfs import native_training_archive as A

FIXED_METADATA=('cfg.npy','groups.npy','tokenizer.json','qlevels.npy','rope.npy','window.npy','padding.npy')
MODULES=('scripts/local_native_archive.py','scripts/local_native_archive_guard.py',
         'tfs/native_rebind_plan.py','tfs/native_training_archive.py')


def pinned_json(path,pin):
    path=Path(path)
    P._require(path.is_file() and not path.is_symlink() and path.stat().st_size<=1<<20,
               'bounded regular operator receipt required')
    P._require(P.J.file_sha(path)==pin,'operator receipt differs from external raw pin')
    return R._json(path)


def receipts(request):
    """Authenticate local execution provenance, not independent numeric replay."""
    values={name:pinned_json(e['path'],e['sha256']) for name,e in request['receipts'].items()}
    config,execution,completion=(values[n] for n in ('config.json','native-execution.json','completion.json'))
    source=request['initial_binding_sha256']; command=config['command']
    P._require(command==execution['command'] and command[:5]==[
        '/usr/bin/time','-l',request['trainer'],'train',request['run']], 'local native command differs')
    required={'from='+request['parent'],'from_opt=1','etrit=1','batch=4','seq=512','stop=128',
        'ckpt_every=32','resume=0','resume_dir=1',request['sources_argument']}
    P._require(required<=set(command[5:]) and len(command[5:])==len(set(command[5:])),
               'local native continuation options differ')
    P._require(config['source_binding_sha256']==execution['source_binding_sha256']==source and
        config['data_manifest_sha256']==execution['data_manifest_sha256']==request['data_sha256'] and
        config['replay_manifest_sha256']==request['replay_sha256'] and
        config['environment']['TERN_DEVICE']=='gpu' and config['frozen_validation']['test_selection_forbidden'] is True,
        'local source/data/device/held-out receipts differ')
    P._require(execution['returncode']==0 and execution['stop_reason'] is None and
        execution['training_started'] is True and execution['full_model_GPU'] is True and
        execution['quality_promoted'] is False,'native run did not complete as observed')
    P._require(completion['native_execution_sha256']==request['receipts']['native-execution.json']['sha256'] and
        type(completion['completed_updates']) is int and completion['completed_updates']==128 and
        completion['processed_tokens']==262144 and completion['cfg_bytes_match_parent'] is True and
        completion['quality_promoted'] is False,'corrected native completion linkage differs')
    P._require(Path(request['candidate'])==Path(request['run'])/'step_00032' and
        completion['checkpoint_counters']['32']==dict(active_base_counter=313733,
        E_U_counter=313733,E_SRM_counter=[0,0]),'selected checkpoint prefix differs')
    trainer=Path(request['trainer'])
    P._require(trainer.is_file() and not trainer.is_symlink() and P.J.file_sha(trainer)==request['trainer_sha256'],
               'native trainer differs from external executable pin')
    return values


def verify_selected(plan,observation,request):
    receipts(request)
    P._require(plan['initial_binding_sha256']==request['initial_binding_sha256'] and
        plan['parent_embedding_u_steps']==313701 and plan['current_embedding_u_steps']==313733 and
        plan['parent_base_rule_counters']['E']==plan['current_base_rule_counters']['E']==[0,0] and
        plan['parent_base_rule_counters']['0.C'][1]==313701 and
        plan['current_base_rule_counters']['0.C'][1]==313733,'selected native checkpoint clocks differ')
    P._require(observation['session_steps_completed']==32 and observation['native_run_completed_updates']==128 and
        observation['trainer_sha256']==request['trainer_sha256'] and
        observation['data_sha256']==request['data_sha256'] and
        observation['config_sha256']==request['receipts']['config.json']['sha256'] and
        observation['native_execution_sha256']==request['receipts']['native-execution.json']['sha256'] and
        observation['source_parent']==dict(kind='initial-native-binding',sha256=request['initial_binding_sha256']),
        'local observation differs from selected execution')
    expected={n:dict(size=Path(e['path']).stat().st_size,sha256=e['sha256']) for n,e in request['receipts'].items()}
    P._require(observation['evidence_files']==expected,'local evidence linkage differs')
    return True


def module_pins():
    root=Path(__file__).resolve().parents[1]
    return {name:P.J.file_sha(root/name) for name in MODULES}


def preflight(request_path,request_sha,out):
    request=pinned_json(request_path,request_sha);receipts(request)
    out=Path(out)
    P._require(not out.exists() and not out.is_symlink(),'fresh preflight output required')
    for name in ('parent','candidate','run'):P._disjoint(request[name],out)
    # This budget check MUST precede full-model inventory hashing.
    from crowd import agent_joint_package as J
    J._size_bound([Path(request['parent']),Path(request['candidate'])],request['max_input_bytes'])
    binding=pinned_json(Path(request['parent'])/'native_binding.json',request['initial_binding_sha256'])
    run=Path(request['run'])
    fixed={n:dict(size=(run/n).stat().st_size,sha256=binding['files'][n]) for n in FIXED_METADATA}
    inventory=P._files(request['candidate']);candidate_sha=P.digest(inventory)
    plan=R.plan_local_sft_rebind(request['parent'],request['candidate'],
        expected_initial_binding_sha256=request['initial_binding_sha256'],
        expected_candidate_inventory_sha256=candidate_sha,job_run=run,expected_run_files=fixed,
        max_input_bytes=request['max_input_bytes'])
    modules=module_pins()
    observation=dict(format=A.OBSERVATION_FORMAT,evidence_class='native-local-run-observed',
        initial_binding_sha256=request['initial_binding_sha256'],candidate_inventory_sha256=candidate_sha,
        run_metadata_inventory_sha256=P.digest(fixed),trainer_sha256=request['trainer_sha256'],
        data_sha256=request['data_sha256'],config_sha256=request['receipts']['config.json']['sha256'],
        native_execution_sha256=request['receipts']['native-execution.json']['sha256'],
        verifier_sha256=modules['scripts/local_native_archive.py'],session_id_sha256=request['receipts']['config.json']['sha256'],
        session_steps_completed=32,native_run_completed_updates=128,training_state_abi=R.LOCAL_PROFILE,
        gradient_counter_profile=R.GRADIENT_PROFILE,from_opt=1,etrit=1,
        source_parent=dict(kind='initial-native-binding',sha256=request['initial_binding_sha256']),
        evidence_files={n:dict(size=Path(e['path']).stat().st_size,sha256=e['sha256']) for n,e in request['receipts'].items()})
    A._observation(observation,plan,'native-local-run-observed');verify_selected(plan,observation,request)
    out.mkdir(parents=True)
    for name,value in (('candidate-inventory.json',inventory),('plan.json',plan),('observation.json',observation)):
        A._write(out/name,value)
    ready=dict(format='tern-local-native-archive-ready-v1',request_path=str(Path(request_path).resolve()),
        request_sha256=request_sha,modules=modules,plan_sha256=plan['plan_sha256'],
        observation_sha256=P.digest(observation),candidate_inventory_sha256=candidate_sha,
        files={n:P.J.file_sha(out/n) for n in ('candidate-inventory.json','plan.json','observation.json')},
        full_model_execution=False,current_archive_written=False,dataset_rehashed=False)
    A._write(out/'ready.json',ready)
    return dict(ready_path=str((out/'ready.json').resolve()),ready_sha256=P.J.file_sha(out/'ready.json'))


def materialize(ready_path,ready_sha,out):
    ready=pinned_json(ready_path,ready_sha)
    P._require(ready['modules']==module_pins(),'operator/validator code changed after preflight')
    request=pinned_json(ready['request_path'],ready['request_sha256']);base=Path(ready_path).parent
    values={n:pinned_json(base/n,pin) for n,pin in ready['files'].items()}
    plan=values['plan.json'];observation=values['observation.json']
    P._require(P.digest(values['candidate-inventory.json'])==ready['candidate_inventory_sha256'] and
        P.digest(observation)==ready['observation_sha256'] and plan['plan_sha256']==ready['plan_sha256'],
        'ready artifact identity differs')
    result=A.archive_local_sft(request['parent'],request['candidate'],out,
        expected_initial_binding_sha256=request['initial_binding_sha256'],
        expected_candidate_inventory_sha256=ready['candidate_inventory_sha256'],expected_plan_sha256=ready['plan_sha256'],
        observation=observation,expected_observation_sha256=ready['observation_sha256'],
        observation_verifier=lambda p,o:verify_selected(p,o,request),
        expected_verifier_sha256=ready['modules']['scripts/local_native_archive.py'],
        expected_source_parent=dict(kind='initial-native-binding',sha256=request['initial_binding_sha256']),
        evidence_sources={n:e['path'] for n,e in request['receipts'].items()},job_run=request['run'],
        expected_run_files=plan['expected_run_files'],max_input_bytes=request['max_input_bytes'],
        max_output_bytes=request['max_output_bytes'])
    return dict(package=str(Path(out).resolve()),package_id=result['package_id'],
        numerical_replay=False,quality_promotion=False,serving_advertised=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','materialize'))
    parser.add_argument('input');parser.add_argument('expected_raw_sha256');parser.add_argument('out')
    args=parser.parse_args()
    result=(preflight if args.phase=='preflight' else materialize)(args.input,args.expected_raw_sha256,args.out)
    import json
    print(json.dumps(result),flush=True)
