"""Small-receipt staging for the declared v3 two-invocation continuation.

No full checkpoint hash, model load, candidate selection or archive admission.
Actual source/candidate byte verification remains a separate leased operation.
"""
from pathlib import Path

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from tfs import native_binding as NB
from tfs import native_rebind_plan as R

FORMAT='tern-native-continuation-observer-staging-v1'
INPUTS={'plan','phase1_config','phase1_execution','phase2_config','phase2_execution',
        'completion','source_state','ancestor_witness','trainer'}
DATA={
    'native_verified_skills':(20,'50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff'),
    'assistant_replay':(30,'6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921'),
    'general_replay':(50,'8f9872491123e96e8c1ebffbfb77378c96bc2710332b40d268c9867368a21128'),
}


def _pinned(path,pin):
    path=Path(path)
    P._require(isinstance(pin,str) and P.SHA.fullmatch(pin) and path.is_file() and
        not path.is_symlink() and path.stat().st_size<=1<<20 and P.J.file_sha(path)==pin,
        'small continuation receipt differs from external raw pin')
    return R._json(path)


def _options(command):
    P._require(isinstance(command,list) and len(command)>5 and command[:2]==['/usr/bin/time','-l'] and
        command[3]=='train' and all(isinstance(x,str) for x in command),'unsupported native invocation')
    options={}
    for value in command[5:]:
        key,separator,arg=value.partition('=')
        P._require(separator and key and key not in options,'duplicate/malformed native option')
        options[key]=arg
    return options


def stage(request_path,expected_request_sha256,*,selected_step=None):
    """Check pinned receipts and small source metadata; return an unqualified plan.

    selected_step is supplied by the model owner after its fixed gates; this
    function never compares validation scores or chooses a checkpoint.
    """
    q=_pinned(request_path,expected_request_sha256)
    P._require(set(q)=={'format','repo_root','run','source_snapshot','initial_binding_sha256',
        'ancestor_inventory_sha256','immediate_source_inventory_sha256','inputs'} and
        q['format']=='tern-native-continuation-staging-request-v1' and set(q['inputs'])==INPUTS,
        'unsupported continuation staging request')
    P._require(selected_step is None or type(selected_step) is int and selected_step in (256,384,512),
        'selection must be explicitly supplied from supported saved checkpoints')
    for key in ('initial_binding_sha256','ancestor_inventory_sha256','immediate_source_inventory_sha256'):
        P._require(isinstance(q[key],str) and P.SHA.fullmatch(q[key]),'independent lineage pin required')
    values={n:_pinned(e['path'],e['sha256']) for n,e in q['inputs'].items()}
    p=values['plan'];c1=values['phase1_config'];e1=values['phase1_execution']
    c2=values['phase2_config'];e2=values['phase2_execution'];done=values['completion']
    source=values['source_state'];ancestor=values['ancestor_witness'];trainer=values['trainer']
    P._require(c1['plan_sha256']==q['inputs']['plan']['sha256'] and
        p['source_binding_sha256']==c1['source_binding_sha256']==e1['source_binding_sha256']==q['initial_binding_sha256'] and
        p['source_candidate_inventory_sha256']==q['ancestor_inventory_sha256'],
        'initial baseline or actual first source lineage differs')
    P._require(ancestor['source_parent']==dict(kind='raw-native-checkpoint-inventory',sha256=q['ancestor_inventory_sha256']) and
        P.digest(ancestor['checkpoint_files'])==q['ancestor_inventory_sha256'] and
        ancestor['initial_binding_sha256']==q['initial_binding_sha256'] and
        ancestor['data_rng_resume_verified'] is False,'raw ancestor witness differs')
    for name,(share,pin) in DATA.items():
        P._require(p['sources'][name]['share']==share and p['sources'][name]['manifest_sha256']==pin,
                   'declared data mixture/manifest differs')
    numeric=p['numeric']
    P._require(p['model']['LoRA'] is False and p['model']['latent_training'] is False and
        p['model']['actors_training'] is False and p['model']['compiled_graphs_fixed'] is True,
        'unreviewed training features cannot enter ordinary continuation staging')
    P._require(numeric['grad_counter_profile']==R.GRADIENT_PROFILE and numeric['from_opt']==1 and
        numeric['etrit']==1 and numeric['new_objective_session_counter_starts']==0 and
        numeric['source_base_and_E_U_counter']==313733 and numeric['optimizer_counters_carry'] is True,
        'initial v3 session declaration differs')
    P._require(all(numeric[k]==v for k,v in dict(lr=67109,egamma='0.000125',etau='0.05',
        batch=4,sequence=512,seed=20261108).items()) and
        c1['data_manifest_sha256']==e1['data_manifest_sha256']==DATA['native_verified_skills'][1] and
        c1['replay_manifest_sha256']==DATA['assistant_replay'][1], 'plan/config data or numeric declarations differ')
    first=_options(c1['command']);second=_options(c2['command'])
    expected=dict(batch='4',seq='512',tokens='4194304',lr='67109',egamma='0.000125',etau='0.05',
        sched='wsd',warmup_tokens='16384',decay_tokens='524288',eval_tokens='8192',
        layer_recompute='1',attn='recompute',attn_chunk='128',seed='20261108',resume_dir='1',etrit='1',val_sources='1')
    P._require(all(first.get(k)==second.get(k)==v for k,v in expected.items()),'numeric schedule/options differ')
    root=Path(q['repo_root'])
    locations=[str((root/p['sources'][n]['path']).resolve()) for n in DATA]
    mixture='sources='+','.join(path+':'+str(DATA[n][0]) for n,path in zip(DATA,locations))
    P._require(first['sources']==second['sources']==mixture.removeprefix('sources=') and
        first['data']==second['data']==locations[0] and
        first['from']==str((root/p['source_checkpoint']).resolve()) and
        first['from_opt']=='1' and first['resume']=='0' and first['stop']=='128' and first['ckpt_every']=='32' and
        second['resume']=='1' and second['stop']=='512' and second['ckpt_every']=='128' and
        'from' not in second and 'from_opt' not in second,'two invocation modes/data differ')
    allowed={'from','from_opt','resume','stop','ckpt_every'}
    P._require({k:v for k,v in first.items() if k not in allowed}==
        {k:v for k,v in second.items() if k not in allowed},'undeclared continuation option changed')
    P._require(c1['command'][:5]==c2['command'][:5] and c2['command'][4]==q['run'] and
        p['trainer']['binary_sha256']==trainer['binary_sha256'] and
        c1['environment']==c2['environment'] and c2['environment']['TERN_DEVICE']=='gpu',
        'trainer/run/environment differs')
    for config,execution in ((c1,e1),(c2,e2)):
        P._require(config['command']==execution['command'] and type(execution['returncode']) is int and
            execution['returncode']==0 and execution['stop_reason'] is None and execution['full_model_GPU'] is True and
            execution['quality_promoted'] is False,'native invocation receipt is not a completed unpromoted run')
    P._require(c1['frozen_validation']['test_selection_forbidden'] is True and
        p['gates']['test_use']=='final selected candidate; no test-driven training or checkpoint selection',
        'held-out test isolation declaration differs')
    pin=P.digest(source['inventory'])
    P._require(pin==source['inventory_sha256']==c2['source_inventory_sha256']==q['immediate_source_inventory_sha256'] and
        source['source_step']==c2['source_step']==e2['resumed_from_step']==128 and
        source['source_run']==q['run'] and source['portable_package_or_admission'] is False and
        c2['prior_execution_sha256']==q['inputs']['phase1_execution']['sha256'] and
        c2['new_objective_session'] is False and c2['optimizer_and_rng_carried'] is True,
        'immediate resume snapshot or prior execution link differs')
    P._require(c2['stop_step']==e2['completed_step']==done['completed_steps']==512 and
        c2['additional_updates']==384 and c2['additional_tokens']==e2['additional_tokens']==786432 and
        done['run_tokens_processed']==1048576 and done['native_execution_sha256']==q['inputs']['phase2_execution']['sha256'] and
        done['source_snapshot_unchanged'] is True and done['explicit_RUN_cfg_unchanged'] is True and
        done['quality_promoted'] is False,'continued-run completion/count scope differs')
    inventory=source['inventory'];snapshot=Path(q['source_snapshot']);checked={}
    P._require(isinstance(inventory,dict) and len(inventory)<=2048,'bounded source inventory required')
    for name,entry in inventory.items():
        P._relative(name)
        P._require(name.startswith(('resume_00128/','run_metadata/')) and set(entry)=={'size','sha256'} and
            type(entry['size']) is int and entry['size']>=0 and isinstance(entry['sha256'],str) and
            P.SHA.fullmatch(entry['sha256']),'unsupported declared source inventory member')
    R._no_other_state({n.removeprefix('resume_00128/') for n in inventory if n.startswith('resume_00128/')})
    def small(name,shape):
        entry=inventory[name];path=NB.regular(snapshot,name)
        P._require(set(entry)=={'size','sha256'} and type(entry['size']) is int and
            0<=entry['size']<=4096 and path.stat().st_size==entry['size'] and P.J.file_sha(path)==entry['sha256'],
            'small source metadata differs from snapshot pin')
        value=C._small(path,'int64',shape).tolist();checked[name]=dict(**entry,values=value)
        return value
    driver=small('resume_00128/state.npy',(4,));cfg=small('run_metadata/cfg.npy',(12,))
    P._require(driver[0]==128 and driver[3]==262144 and small('run_metadata/resume.npy',(1,))==[128] and
        cfg==[179334,768,12,8,80,4,4,512,45,768,768,246] and
        inventory['run_metadata/cfg.npy']['sha256']==ancestor['effective_fixed_run_files']['cfg.npy']['sha256'],
        'explicit driver/RNG/cfg source metadata differs')
    schedule=small('run_metadata/sched.npy',(9,))
    P._require(schedule==[1,8,67109,20261108,256,6554,0,2048,0],'serialized numeric schedule differs')
    clocks={n[len('resume_00128/'):-len('.ct.npy')]:small(n,(2,)) for n in inventory
        if n.startswith('resume_00128/') and '/' not in n[len('resume_00128/'):] and n.endswith('.ct.npy')}
    before=ancestor['base_rule_counters'];u=small('resume_00128/E.tst.npy',(7,))
    P._require(clocks.keys()==before.keys() and all(0<=v[0]<=2**32 and before[k][1]<=v[1]<=2**53-1
        for k,v in clocks.items()) and clocks['0.C'][1]==u[0]==313861 and
        clocks['E']==before['E']==done['E_SRM_counter']==[0,0] and done['final_base_and_E_U_counter']==314245,
        'independent carried clock domains differ')
    setting_name='resume_00128/E.tset.txt';setting=inventory[setting_name];path=NB.regular(snapshot,setting_name)
    P._require(setting['size']<=4096 and path.stat().st_size==setting['size'] and
        P.J.file_sha(path)==setting['sha256'],'source embedding settings differ from snapshot pin')
    embedding_settings=R._settings(snapshot/'resume_00128')
    P._require(embedding_settings==dict(egamma='0.000125',etau='0.05',efrac='5',elr='0'),
               'source embedding continuation settings differ')
    checked[setting_name]=dict(**setting,values=embedding_settings)
    return dict(format=FORMAT,qualification='unqualified-metadata-staging',
        initial_binding_sha256=q['initial_binding_sha256'],
        source_parent=dict(kind='raw-native-checkpoint-inventory',sha256=pin),
        ancestor_parent=ancestor['source_parent'],request_sha256=expected_request_sha256,
        evidence_pins={n:e['sha256'] for n,e in q['inputs'].items()},data_mixture={n:dict(share=s,manifest_sha256=h) for n,(s,h) in DATA.items()},
        invocations=[dict(mode='new-objective-with-carried-optimizer',updates=128,old_data_rng_resumed=False),
                     dict(mode='exact-resume',start_step=128,end_step=512,additional_updates=384,additional_tokens=786432)],
        native_run_completed_updates=512,selected_step=selected_step,
        selected_local_updates=None if selected_step is None else selected_step-128,
        source_snapshot_layout=dict(checkpoint='resume_00128',fixed_metadata='run_metadata'),
        source_metadata_checked=checked,source_rule_counters=clocks,source_embedding_u_steps=u[0],
        source_embedding_settings=embedding_settings,
        full_source_bytes_verified=False,candidate_bytes_verified=False,current_archive_written=False,
        candidate_selected_by_this_code=False,independent_numerical_replay_verified=False,quality_promotion=False,
        pending_checks=['actual complete source snapshot bytes','actual selected candidate inventory and typed state',
            'candidate counters against each immediate source domain','fixed compiled assets and metadata',
            'model-owner selection and separately granted archive execution'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request');parser.add_argument('expected_request_sha256');parser.add_argument('out')
    parser.add_argument('--selected-step',type=int,choices=(256,384,512))
    args=parser.parse_args();out=Path(args.out)
    P._require(not out.exists() and not out.is_symlink(),'fresh continuation-staging output required')
    value=stage(args.request,args.expected_request_sha256,selected_step=args.selected_step)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(P.canonical(value)+b'\n')
    import json
    print(json.dumps(dict(path=str(out.resolve()),raw_sha256=P.J.file_sha(out),
        qualification=value['qualification'],selected_step=value['selected_step'])),flush=True)
