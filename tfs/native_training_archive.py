"""Versioned local training archive, separate from untrusted donor admission.

Pinned local-run observation authenticates origin through the operator's verifier.
This preserves bytes/provenance and enables an explicit evaluation-input check;
it never claims independent numerical replay, quality promotion or advertising.
All full-model operations require an externally granted resource lease.
"""
import copy
from pathlib import Path
import shutil

from crowd import agent_package as P
from crowd import agent_joint_package as J
from tfs import native_rebind_plan as R

FORMAT=R.PROPOSED_OUTER_FORMAT
MANIFEST='training-package.json'
MARKER=dict(version=2,kind='bound-native-training-current-state',outer_format=FORMAT,
            training_state_abi=R.LOCAL_PROFILE)
OBSERVATION_FORMAT='tern-native-local-training-observation-v1'
CLASSES=('fixture-local-archive','native-local-run-observed')
OBSERVATION_FIELDS={'format','evidence_class','initial_binding_sha256','candidate_inventory_sha256',
    'run_metadata_inventory_sha256','trainer_sha256','data_sha256','config_sha256','native_execution_sha256',
    'verifier_sha256','session_id_sha256','session_steps_completed','training_state_abi',
    'gradient_counter_profile','from_opt','etrit','source_parent','evidence_files','native_run_completed_updates'}
FIELDS={'version','format','package_id','checkpoint_root','training_state_abi','gradient_counter_profile',
    'files','qualification','initial_binding_sha256','plan_sha256','observation_sha256','observation_verifier_sha256',
    'training_pins','session_id_sha256','session_steps_completed','modification_summary','source_parent',
    'independent_numerical_replay_verified','quality_promotion','serving_advertised',
    'actor_executor','latent_executor','common_adapter','live_io'}
TRAINING_PINS={'trainer_sha256','data_sha256','config_sha256','native_execution_sha256'}
SUMMARY_FIELDS={'learned_weights_modified','optimizer_tensor_payload_modified','optimizer_settings_modified',
                'changed_tensor_payloads','serialized_state_changes','optimizer_modified','comparison_baseline'}


def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(P.canonical(value)+b'\n')


def _source_parent(value,initial_sha256):
    P._require(isinstance(value,dict) and set(value)=={'kind','sha256'} and
        value['kind'] in ('initial-native-binding','bound-native-training-package','raw-native-checkpoint-inventory') and
        isinstance(value['sha256'],str) and P.SHA.fullmatch(value['sha256']), 'typed source parent identity required')
    if value['kind']=='initial-native-binding':
        P._require(value['sha256']==initial_sha256,'initial source parent identity differs')


def _observation(value,plan,expected_class):
    P._require(isinstance(value,dict) and set(value)==OBSERVATION_FIELDS,'unknown/missing local observation fields')
    P._require(expected_class in CLASSES and value['evidence_class']==expected_class and
        value['format']==OBSERVATION_FORMAT and value['training_state_abi']==R.LOCAL_PROFILE and
        value['gradient_counter_profile']==R.GRADIENT_PROFILE,'unsupported local training observation profile')
    for key in OBSERVATION_FIELDS:
        if key.endswith('_sha256'):P._require(isinstance(value[key],str) and P.SHA.fullmatch(value[key]),'invalid observation pin')
    _source_parent(value['source_parent'],plan['initial_binding_sha256'])
    evidence=value['evidence_files']
    P._require(isinstance(evidence,dict) and len(evidence)<=16,'bounded local evidence inventory required')
    for name,entry in evidence.items():
        P._relative(name)
        P._require('/' not in name and isinstance(entry,dict) and set(entry)=={'size','sha256'}
            and type(entry['size']) is int and 0<=entry['size']<=1<<20 and
            isinstance(entry['sha256'],str) and P.SHA.fullmatch(entry['sha256']),'invalid local evidence file pin')
    if expected_class=='native-local-run-observed':
        P._require({'config.json','native-execution.json'}<=evidence.keys() and
            evidence['config.json']['sha256']==value['config_sha256'] and
            evidence['native-execution.json']['sha256']==value['native_execution_sha256'],
            'native local observation requires pinned config/execution receipts')
    if value['source_parent']['kind']=='raw-native-checkpoint-inventory':
        P._require('source-state.json' in evidence,
                   'raw source requires separately pinned source snapshot and effective metadata evidence')
    P._require(value['initial_binding_sha256']==plan['initial_binding_sha256'] and
        value['candidate_inventory_sha256']==plan['candidate_inventory_sha256'] and
        value['run_metadata_inventory_sha256']==P.digest(plan['expected_run_files']),
        'local observation source/candidate/RUN identity differs')
    P._require(type(value['session_steps_completed']) is int and 0<value['session_steps_completed']<=2**53-1
        and type(value['native_run_completed_updates']) is int
        and value['session_steps_completed']<=value['native_run_completed_updates']<=2**53-1
        and type(value['from_opt']) is int and value['from_opt']==1 and
        type(value['etrit']) is int and value['etrit']==1,'explicit carried ordinary-SFT session required')


def archive_local_sft(parent,candidate,out,*,expected_initial_binding_sha256,
                      expected_candidate_inventory_sha256,expected_plan_sha256,
                      observation,expected_observation_sha256,observation_verifier,
                      expected_verifier_sha256,expected_source_parent,expected_evidence_class='native-local-run-observed',
                      evidence_sources=None,job_run=None,expected_run_files=None,max_input_bytes=64<<20,max_output_bytes=128<<20):
    """Materialize an externally authenticated local run, not a donor or promotion.

    The separately supplied verifier must establish actual local execution and
    receipt linkage. A parsed JSON claim or same-caller upload is insufficient.
    Fixture evidence has its own explicit class and cannot become a native claim.
    For a current-package source parent, that verifier also authenticates its
    ordinary ABI, shared initial binding and actual execution-source linkage.
    A raw-checkpoint parent has a distinct inventory-hash domain. Its verifier
    must authenticate the complete source snapshot, explicitly resolved fixed
    metadata, shared initial binding and actual invocation through the pinned
    source-state.json evidence, including every actual source clock domain and
    the declared continuation/settings changes. It never inherits current-package qualification
    or an exact data-RNG-resume claim from an inventory hash.
    """
    parent,candidate,out=Path(parent),Path(candidate),Path(out)
    P._require(not out.exists() and not out.is_symlink(),'fresh native training archive output required')
    for path in (parent,candidate):P._disjoint(path,out)
    if job_run is not None:P._disjoint(job_run,out)
    plan=R.plan_local_sft_rebind(parent,candidate,expected_initial_binding_sha256=expected_initial_binding_sha256,
        expected_candidate_inventory_sha256=expected_candidate_inventory_sha256,job_run=job_run,
        expected_run_files=expected_run_files,max_input_bytes=max_input_bytes)
    P._require(plan['plan_sha256']==expected_plan_sha256,'local rebind plan differs from external pin')
    _observation(observation,plan,expected_evidence_class)
    _source_parent(expected_source_parent,expected_initial_binding_sha256)
    P._require(observation['source_parent']==expected_source_parent,'observed source parent differs from operator pin')
    P._require(P.digest(observation)==expected_observation_sha256 and
        observation['verifier_sha256']==expected_verifier_sha256,
        'local observation differs from independent pins')
    P._require(callable(observation_verifier) and observation_verifier(copy.deepcopy(plan),copy.deepcopy(observation)) is True,
        'local training observation lacks trusted verification')
    evidence_sources=dict(evidence_sources or {})
    P._require(evidence_sources.keys()==observation['evidence_files'].keys(),'local evidence source inventory differs')
    evidence_bytes=0
    for name,source in evidence_sources.items():
        source=Path(source);entry=observation['evidence_files'][name]
        P._require(source.is_file() and not source.is_symlink() and source.stat().st_size==entry['size']
            and P.J.file_sha(source)==entry['sha256'],'local evidence source differs from independent pin')
        evidence_bytes+=entry['size']
    P._require(evidence_bytes<=4<<20,'local evidence exceeds bounded receipt budget')
    P._require(type(max_output_bytes) is int and max_output_bytes>0 and
        sum(e['size'] for e in plan['copies'])+evidence_bytes+2*(1<<20)<=max_output_bytes,
        'native training archive exceeds explicit output budget')
    scopes=dict(parent=parent,candidate=candidate,job_run=Path(job_run) if job_run is not None else None)
    # Compute value changes independently of NPY serialization changes. All
    # typed shapes/dtypes were checked by preflight; no tensor is transformed.
    changed={role:[] for role in ('learned','optimizer')}
    base=R._base(parent)  # Same role/shape schema; candidate was checked with its explicit RUN metadata.
    for name,role in base['roles'].items():
        if role in changed and R._payload_sha(parent/name)!=R._payload_sha(candidate/name):changed[role].append(name)
    summary=dict(learned_weights_modified=bool(changed['learned']),optimizer_tensor_payload_modified=bool(changed['optimizer']),
        optimizer_settings_modified=plan['parent_embedding_settings']!=plan['current_embedding_settings'],
        changed_tensor_payloads=changed,serialized_state_changes=plan['serialized_state_changes'],
        comparison_baseline='immutable-initial-native-binding')
    summary['optimizer_modified']=summary['optimizer_tensor_payload_modified'] or summary['optimizer_settings_modified']
    out.mkdir()
    try:
        for entry in plan['copies']:
            source=scopes[entry['source_scope']]/entry['source_name']
            P._require(source.stat().st_size==entry['size'] and P.J.file_sha(source)==entry['sha256'],
                       'source changed during archive materialization')
            target=out/entry['destination'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        _write(out/'checkpoint/native_binding.json',MARKER)
        _write(out/'provenance/rebind-plan.json',plan)
        _write(out/'provenance/local-observation.json',observation)
        for name,source in evidence_sources.items():
            entry=observation['evidence_files'][name]
            P._require(P.J.file_sha(source)==entry['sha256'],'local evidence changed during materialization')
            target=out/'provenance/local-evidence'/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        files=P._files(out)
        roles={e['destination']:e['role'] for e in plan['copies']}
        roles.update({'checkpoint/native_binding.json':'protected','provenance/rebind-plan.json':'provenance',
                      'provenance/local-observation.json':'provenance'})
        roles.update({'provenance/local-evidence/'+name:'provenance' for name in evidence_sources})
        for name,entry in files.items():entry['role']=roles[name]
        pins={k:observation[k] for k in ('trainer_sha256','data_sha256','config_sha256','native_execution_sha256')}
        body=dict(version=1,format=FORMAT,checkpoint_root='checkpoint',training_state_abi=R.LOCAL_PROFILE,
            gradient_counter_profile=R.GRADIENT_PROFILE,files=files,qualification=expected_evidence_class,
            initial_binding_sha256=expected_initial_binding_sha256,plan_sha256=expected_plan_sha256,
            observation_sha256=expected_observation_sha256,observation_verifier_sha256=expected_verifier_sha256,
            training_pins=pins,session_id_sha256=observation['session_id_sha256'],
            session_steps_completed=observation['session_steps_completed'],modification_summary=summary,
            source_parent=copy.deepcopy(expected_source_parent),
            independent_numerical_replay_verified=False,quality_promotion=False,serving_advertised=False,
            actor_executor=False,latent_executor=False,common_adapter=False,live_io=False)
        body['package_id']=P.digest(body);_write(out/MANIFEST,body)
        checked=check_local_archive(out,body['package_id'],max_package_bytes=max_output_bytes)
        final_plan=R.plan_local_sft_rebind(parent,candidate,expected_initial_binding_sha256=expected_initial_binding_sha256,
            expected_candidate_inventory_sha256=expected_candidate_inventory_sha256,job_run=job_run,
            expected_run_files=expected_run_files,max_input_bytes=max_input_bytes)
        P._require(final_plan==plan,'rebind inputs changed during materialization')
        return checked
    except Exception:
        shutil.rmtree(out)
        raise


def check_local_archive(directory,expected_id,*,max_package_bytes=128<<20):
    """Verify full current bytes against an independently trusted package ID.

    This is integrity verification; it does not rerun the local observer,
    numerical training, held-out quality checks or capability advertisement.
    """
    directory=Path(directory);J._size_bound([directory],max_package_bytes)
    value=R._json(directory/MANIFEST)
    P._require(set(value)==FIELDS and type(value['version']) is int and value['version']==1 and
        value['format']==FORMAT and value['checkpoint_root']=='checkpoint' and
        value['training_state_abi']==R.LOCAL_PROFILE and value['gradient_counter_profile']==R.GRADIENT_PROFILE,
        'unsupported native training archive format')
    P._require(value['package_id']==expected_id==P.digest({k:v for k,v in value.items() if k!='package_id'}),
               'native training archive differs from external identity')
    P._require(value['qualification'] in CLASSES and all(value[k] is False for k in
        ('independent_numerical_replay_verified','quality_promotion','serving_advertised',
         'actor_executor','latent_executor','common_adapter','live_io')),'unsupported archive qualification/features')
    actual=P._files(directory);actual.pop(MANIFEST)
    P._require(actual.keys()==value['files'].keys(),'native training archive inventory differs')
    for name,entry in value['files'].items():
        P._require(set(entry)=={'size','sha256','role'} and type(entry['size']) is int and entry['size']>=0
                   and isinstance(entry['sha256'],str) and P.SHA.fullmatch(entry['sha256'])
                   and {k:entry[k] for k in ('size','sha256')}==actual[name],
                   'native training archive file differs: '+name)
    plan=R._json(directory/'provenance/rebind-plan.json')
    P._require(plan['format']==R.FORMAT and plan['state_profile']==R.LOCAL_PROFILE and
        plan['gradient_counter_profile']==R.GRADIENT_PROFILE and
        plan['plan_sha256']==value['plan_sha256']==P.digest({k:v for k,v in plan.items() if k!='plan_sha256'}),
        'native archive rebind plan identity differs')
    initial=directory/'provenance/initial-native-binding.json'
    P._require(P.J.file_sha(initial)==value['initial_binding_sha256']==plan['initial_binding_sha256'] and
        (directory/'provenance/initial-BOUND.sha256').read_bytes()==value['initial_binding_sha256'].encode()+b'\n',
        'historical initial seal differs')
    initial_files=R._json(initial)['files']
    checkpoint=directory/'checkpoint';base=R._base(checkpoint)
    P._require(set(value['training_pins'])==TRAINING_PINS,'incomplete training receipt pins')
    observation=R._json(directory/'provenance/local-observation.json')
    _observation(observation,plan,value['qualification'])
    expected_roles={}
    for entry in plan['copies']:
        name=entry['destination'];P._relative(name)
        P._require(name not in expected_roles,'duplicate rebind copy destination')
        expected_roles[name]=entry['role']
        P._require(actual.get(name)=={k:entry[k] for k in ('size','sha256')},'rebind copy differs from pinned input')
    expected_roles.update({'checkpoint/native_binding.json':'protected','provenance/rebind-plan.json':'provenance',
                           'provenance/local-observation.json':'provenance'})
    expected_roles.update({'provenance/local-evidence/'+name:'provenance' for name in observation['evidence_files']})
    for name,entry in observation['evidence_files'].items():
        P._require(actual.get('provenance/local-evidence/'+name)==entry,'local archived evidence differs')
    expected_copies={'checkpoint/'+name for name in initial_files}|{
        'provenance/initial-native-binding.json','provenance/initial-BOUND.sha256'}
    P._require({e['destination'] for e in plan['copies']}==expected_copies,'unsupported current archive copy layout')
    P._require(expected_roles.keys()==actual.keys() and all(value['files'][n]['role']==r for n,r in expected_roles.items()),
               'current archive typed roles differ')
    for name,pin in initial_files.items():
        current='checkpoint/'+name;role=base['roles'].get(name,'protected')
        P._require(value['files'].get(current,{}).get('role')==role,'base/current role differs')
        if role=='protected':P._require(actual[current]['sha256']==pin,'current archive changed fixed initial asset')
    current_names={n.removeprefix('checkpoint/') for n in actual if n.startswith('checkpoint/')}
    P._require(current_names==set(initial_files)|{'native_binding.json'} and
        not (checkpoint/'BOUND.sha256').exists() and R._json(checkpoint/'native_binding.json')==MARKER,
        'current checkpoint marker/layout differs')
    R._no_other_state(current_names)
    summary=value['modification_summary']
    P._require(isinstance(summary,dict) and set(summary)==SUMMARY_FIELDS and
        set(summary['changed_tensor_payloads'])=={'learned','optimizer'} and
        all(type(summary[k]) is bool for k in ('learned_weights_modified','optimizer_tensor_payload_modified',
            'optimizer_settings_modified','optimizer_modified')),'unsupported modification summary')
    for role,names in summary['changed_tensor_payloads'].items():
        P._require(isinstance(names,list) and len(names)==len(set(names)) and
                   all(base['roles'].get(name)==role for name in names),'invalid changed-tensor role')
    P._require(summary['learned_weights_modified']==bool(summary['changed_tensor_payloads']['learned']) and
        summary['comparison_baseline']=='immutable-initial-native-binding' and
        summary['optimizer_tensor_payload_modified']==bool(summary['changed_tensor_payloads']['optimizer']) and
        summary['optimizer_settings_modified']==(plan['parent_embedding_settings']!=plan['current_embedding_settings']) and
        summary['optimizer_modified']==(summary['optimizer_tensor_payload_modified'] or summary['optimizer_settings_modified']) and
        summary['serialized_state_changes']==plan['serialized_state_changes'],'modification summary differs from provenance')
    P._require(P.digest(observation)==value['observation_sha256'] and
        observation['verifier_sha256']==value['observation_verifier_sha256'] and
        {k:observation[k] for k in value['training_pins']}==value['training_pins'] and
        observation['session_id_sha256']==value['session_id_sha256'] and
        observation['session_steps_completed']==value['session_steps_completed'] and
        observation['source_parent']==value['source_parent'] and
        base['base_rule_counters']==plan['current_base_rule_counters'] and
        base['embedding_u_steps']==plan['current_embedding_u_steps'] and
        base['embedding_settings']==plan['current_embedding_settings'],
        'local observation/current state linkage differs')
    return value


def verified_model_inputs(directory,expected_id,*,max_package_bytes=128<<20,allow_fixture=False):
    """Return paths for a NEW explicit-marker native launcher; execute nothing."""
    value=check_local_archive(directory,expected_id,max_package_bytes=max_package_bytes)
    P._require(allow_fixture is True or value['qualification']=='native-local-run-observed',
               'fixture archive cannot enter native evaluation launcher')
    root=Path(directory).resolve();checkpoint=root/'checkpoint'
    return dict(checkpoint=str(checkpoint),runtime=str(checkpoint/'native_session'),calls=str(checkpoint/'native_calls'),
        operator=str(checkpoint/'operator_profile.json'),current_manifest=str(root/MANIFEST),
        current_manifest_sha256=P.J.file_sha(root/MANIFEST),current_package_id=expected_id,native_marker=MARKER.copy(),
        qualification=value['qualification'],scope='unpromoted-evaluation-only',
        independent_numerical_replay_verified=False,quality_promotion=False,serving_advertised=False)
