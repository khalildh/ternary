"""Explicit third-invocation receipt staging; never current-model admission.

The earlier two-invocation checker remains unchanged and ends at512. This
extension authenticates the separate saved512 source and512 additional updates.
Only small receipt/config/clock files are read; full source/candidate bytes are
still a separately leased verification gate.
"""
from pathlib import Path

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from tfs import native_binding as NB
from tfs import native_continuation_observation as Prior
from tfs import native_rebind_plan as R

FORMAT='tern-native-continuation-chain-observer-staging-v1'
REQUEST='tern-native-continuation-chain-staging-request-v1'


def stage(request_path,expected_request_sha256,*,selected_step=None):
    q=Prior._pinned(request_path,expected_request_sha256)
    P._require(set(q)=={'format','prior_request','source_snapshot','immediate_source_inventory_sha256','inputs'}
        and q['format']==REQUEST and set(q['inputs'])=={'config','execution','completion','source_state'},
        'unsupported third-invocation request')
    P._require(selected_step is None or type(selected_step) is int and selected_step in (640,768,896,1024),
        'third-invocation selection must be supplied explicitly')
    prior_q=Prior._pinned(q['prior_request']['path'],q['prior_request']['sha256'])
    prior=Prior.stage(q['prior_request']['path'],q['prior_request']['sha256'])
    P._require(prior['native_run_completed_updates']==512 and prior['selected_step'] is None,
               'prior checker must retain its completed512/no-selection scope')
    def read_old(name):
        entry=prior_q['inputs'][name]
        return Prior._pinned(entry['path'],entry['sha256'])
    old_config=read_old('phase2_config');old_done=read_old('completion');old_source=read_old('source_state')
    values={n:Prior._pinned(e['path'],e['sha256']) for n,e in q['inputs'].items()}
    config=values['config'];execution=values['execution'];done=values['completion'];source=values['source_state']
    options=Prior._options(config['command']);previous=Prior._options(old_config['command'])
    P._require(config['command'][:5]==old_config['command'][:5] and config['environment']==old_config['environment'] and
        options.get('stop')=='1024' and previous.get('stop')=='512' and
        {k:v for k,v in options.items() if k!='stop'}=={k:v for k,v in previous.items() if k!='stop'},
        'undeclared third-invocation command/environment change')
    P._require(config['prior_execution_sha256']==prior['evidence_pins']['phase2_execution'] and
        config['source_step']==execution['resumed_from_step']==source['source_step']==512 and
        config['stop_step']==execution['completed_step']==done['completed_steps']==1024 and
        config['additional_updates']==512 and config['additional_tokens']==execution['additional_tokens']==1048576 and
        done['run_tokens_processed']==2097152,'third-invocation linkage/count scope differs')
    P._require(config['new_objective_session'] is False and config['optimizer_and_rng_carried'] is True and
        config['same_numeric_schedule'] is True and options['resume']=='1' and
        'from' not in options and 'from_opt' not in options,
        'third invocation cannot be silently treated as a new objective')
    P._require(execution['command']==config['command'] and type(execution['returncode']) is int and
        execution['returncode']==0 and execution['stop_reason'] is None and execution['full_model_GPU'] is True and
        execution['quality_promoted'] is False and done['quality_promoted'] is False and
        done['native_execution_sha256']==q['inputs']['execution']['sha256'] and
        done['source_snapshot_unchanged'] is True and done['explicit_RUN_cfg_unchanged'] is True,
        'third invocation did not complete with the pinned unchanged-source receipt')
    inventory=source['inventory'];pin=P.digest(inventory)
    P._require(pin==source['inventory_sha256']==config['source_inventory_sha256']==q['immediate_source_inventory_sha256'] and
        source['source_run']==prior_q['run'] and source['portable_package_or_admission'] is False and
        isinstance(inventory,dict) and len(inventory)<=2048,'third immediate source identity differs')
    for name,entry in inventory.items():
        P._relative(name)
        P._require(name.startswith(('resume_00512/','run_metadata/')) and set(entry)=={'size','sha256'} and
            type(entry['size']) is int and entry['size']>=0 and isinstance(entry['sha256'],str) and
            P.SHA.fullmatch(entry['sha256']),'unsupported declared third source member')
    prefix='resume_00512/'
    R._no_other_state({n.removeprefix(prefix) for n in inventory if n.startswith(prefix)})
    root=Path(q['source_snapshot']);checked={}
    def small(name,shape):
        entry=inventory[name];path=NB.regular(root,name)
        P._require(entry['size']<=4096 and path.stat().st_size==entry['size'] and
            P.J.file_sha(path)==entry['sha256'],'small third source metadata differs from pin')
        value=C._small(path,'int64',shape).tolist();checked[name]=dict(**entry,values=value);return value
    driver=small(prefix+'state.npy',(4,));cfg=small('run_metadata/cfg.npy',(12,))
    P._require(driver[0]==512 and driver[3]==1048576 and small('run_metadata/resume.npy',(1,))==[512] and
        inventory['run_metadata/cfg.npy']['sha256']==prior['source_metadata_checked']['run_metadata/cfg.npy']['sha256'] and
        cfg==[179334,768,12,8,80,4,4,512,45,768,768,246], 'third driver/RNG/cfg source differs')
    schedule=small('run_metadata/sched.npy',(9,))
    P._require(schedule==prior['source_metadata_checked']['run_metadata/sched.npy']['values'] and
        inventory['run_metadata/sched.npy']['sha256']==old_source['inventory']['run_metadata/sched.npy']['sha256'] and
        inventory['run_metadata/sources.txt']['sha256']==old_source['inventory']['run_metadata/sources.txt']['sha256'],
        'third source schedule/data declaration differs')
    clocks={n[len(prefix):-len('.ct.npy')]:small(n,(2,)) for n in inventory
        if n.startswith(prefix) and '/' not in n[len(prefix):] and n.endswith('.ct.npy')}
    before=prior['source_rule_counters'];u=small(prefix+'E.tst.npy',(7,))
    P._require(clocks.keys()==before.keys() and all(0<=v[0]<=2**32 and before[k][1]<=v[1]<=2**53-1
        for k,v in clocks.items()) and clocks['0.C'][1]==u[0]==old_done['final_base_and_E_U_counter']==314245 and
        clocks['E']==before['E']==done['E_SRM_counter']==[0,0] and done['final_base_and_E_U_counter']==314757,
        'third source carried clock domains differ')
    setting_name=prefix+'E.tset.txt';entry=inventory[setting_name];path=NB.regular(root,setting_name)
    P._require(entry['size']<=4096 and path.stat().st_size==entry['size'] and P.J.file_sha(path)==entry['sha256'],
        'third source embedding settings differ from pin')
    settings=R._settings(root/'resume_00512')
    P._require(settings==prior['source_embedding_settings'],'third source embedding settings changed')
    checked[setting_name]=dict(**entry,values=settings)
    first=dict(prior['invocations'][0],source_parent=prior['ancestor_parent'])
    second=dict(prior['invocations'][1],source_parent=prior['source_parent'])
    parent=dict(kind='raw-native-checkpoint-inventory',sha256=pin)
    third=dict(mode='exact-resume',start_step=512,end_step=1024,additional_updates=512,
        additional_tokens=1048576,source_parent=parent)
    return dict(format=FORMAT,qualification='unqualified-metadata-staging',
        initial_binding_sha256=prior['initial_binding_sha256'],request_sha256=expected_request_sha256,
        prior_request_sha256=q['prior_request']['sha256'],prior_checker_format=prior['format'],
        source_parent=parent,ancestor_parent=prior['ancestor_parent'],invocations=[first,second,third],
        evidence_pins={n:e['sha256'] for n,e in q['inputs'].items()},prior_evidence_pins=prior['evidence_pins'],
        data_mixture=prior['data_mixture'],native_run_completed_updates=1024,selected_step=selected_step,
        selected_local_updates=None if selected_step is None else selected_step-512,
        source_snapshot_layout=dict(checkpoint='resume_00512',fixed_metadata='run_metadata'),
        source_metadata_checked=checked,source_rule_counters=clocks,source_embedding_u_steps=u[0],
        source_embedding_settings=settings,full_source_bytes_verified=False,candidate_bytes_verified=False,
        current_archive_written=False,candidate_selected_by_this_code=False,
        independent_numerical_replay_verified=False,quality_promotion=False,
        pending_checks=prior['pending_checks'])


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request');parser.add_argument('expected_request_sha256');parser.add_argument('out')
    parser.add_argument('--selected-step',type=int,choices=(640,768,896,1024))
    a=parser.parse_args();out=Path(a.out)
    P._require(not out.exists() and not out.is_symlink(),'fresh chain-staging output required')
    result=stage(a.request,a.expected_request_sha256,selected_step=a.selected_step)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(P.canonical(result)+b'\n')
    print(json.dumps(dict(path=str(out.resolve()),raw_sha256=P.J.file_sha(out),
        qualification=result['qualification'],selected_step=result['selected_step'])),flush=True)
