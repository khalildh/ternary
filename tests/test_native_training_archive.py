"""Synthetic filesystem/serializer fixtures, never native training evidence."""
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_package as J
from tfs import native_binding as NB
from tfs import native_rebind_plan as R
from tfs import native_training_archive as A
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def rebind_case(checkpoint,tmp_path):
    parent=checkpoint
    shutil.rmtree(parent/'latent')
    for path in list(parent.iterdir()):
        if path.name.startswith(('bucket.','schedule.')) or path.name in ('policy.seeds.npy','latent_origin.json'):
            path.unlink()
    fixed={'tokenizer.json':{'fixture':True},'canonical_fs_profile.json':{'fixture':True},
        'native_session/manifest.json':{'fixture':True},'native_calls/manifest.json':{'fixture':True}}
    for name,value in fixed.items():
        path=parent/name;path.parent.mkdir(parents=True,exist_ok=True);NB._json(path,value)
    tools=dict(tools=[dict(kind='fixture',dir='component')],native_runtime=dict(version=2,required='skill-session-v2'))
    NB._json(parent/'tools.json',tools)
    (parent/'tool_sources/component').mkdir(parents=True)
    NB._json(parent/'tool_sources/tools.json',tools)
    np.save(parent/'tool_sources/component/fixed.npy',np.array([-1,0,1],np.int8))
    NB._json(parent/'native_bundle.json',dict(version=1,tool_weights='tool_sources'))
    profile=dict(profile='local-native-v3',profile_sha256='c'*64,
        runtime=dict(actor_executor=False,latent_executor=False,common_adapter=False,live_io=False))
    NB._json(parent/'operator_profile.json',profile)
    (parent/'E.tset.txt').write_text('egamma=0.0005\netau=0.05\nefrac=5\nelr=0\n')
    binding=dict(version=1,kind='self-contained-local-native-v3-checkpoint',files=NB.inventory(parent),
                 operator_profile_sha256=profile['profile_sha256'])
    NB._json(parent/'native_binding.json',binding)
    seal=P.J.file_sha(parent/'native_binding.json');(parent/'BOUND.sha256').write_text(seal+'\n')
    candidate=tmp_path/'candidate';shutil.copytree(parent,candidate)
    for name in R.SEALS:(candidate/name).unlink()
    NB._json(candidate/'native_bundle.json',dict(version=1,tool_weights='/must/never/be/followed'))
    path=candidate/'E.npy';value=np.load(path);value[0,0]=256;np.save(path,value)
    path=candidate/'0.qkv.m.npy';value=np.load(path);value[0,0]=7;np.save(path,value)
    return parent,candidate,seal


def plan(case,**kwargs):
    parent,candidate,seal=case
    return R.plan_local_sft_rebind(parent,candidate,expected_initial_binding_sha256=seal,
        expected_candidate_inventory_sha256=P.digest(P._files(candidate)),**kwargs)


def archive(case,out,*,evidence_class='fixture-local-archive',**kwargs):
    parent,candidate,seal=case
    p=plan(case,**{k:v for k,v in kwargs.items() if k in ('job_run','expected_run_files')})
    obs=dict(format=A.OBSERVATION_FORMAT,evidence_class=evidence_class,initial_binding_sha256=seal,
        candidate_inventory_sha256=p['candidate_inventory_sha256'],run_metadata_inventory_sha256=P.digest(p['expected_run_files']),
        trainer_sha256='1'*64,data_sha256='2'*64,config_sha256='3'*64,native_execution_sha256='4'*64,
        verifier_sha256='5'*64,session_id_sha256='6'*64,session_steps_completed=1,
        native_run_completed_updates=1,
        training_state_abi=R.LOCAL_PROFILE,gradient_counter_profile=R.GRADIENT_PROFILE,from_opt=1,etrit=1)
    obs['source_parent']=dict(kind='initial-native-binding',sha256=seal)
    evidence_sources={}
    if evidence_class=='native-local-run-observed':
        # Synthetic receipts plus an injected observer exercise this class's
        # structure. They are not evidence of a real native execution.
        directory=candidate.parent/'fixture-local-evidence';directory.mkdir(exist_ok=True)
        for name in ('config.json','native-execution.json'):
            path=directory/name;path.write_text('{"fixture_only":true,"native_model_executed":false}\n')
            evidence_sources[name]=path
        obs['config_sha256']=P.J.file_sha(evidence_sources['config.json'])
        obs['native_execution_sha256']=P.J.file_sha(evidence_sources['native-execution.json'])
    obs['evidence_files']={n:dict(size=p.stat().st_size,sha256=P.J.file_sha(p)) for n,p in evidence_sources.items()}
    opts=dict(expected_initial_binding_sha256=seal,expected_candidate_inventory_sha256=p['candidate_inventory_sha256'],
        expected_plan_sha256=p['plan_sha256'],observation=obs,expected_observation_sha256=P.digest(obs),
        observation_verifier=lambda proposed,record:proposed==p and record==obs,
        expected_verifier_sha256='5'*64,expected_evidence_class=evidence_class,
        expected_source_parent=dict(kind='initial-native-binding',sha256=seal),evidence_sources=evidence_sources)
    opts.update(kwargs)
    return A.archive_local_sft(parent,candidate,out,**opts)


def rehash(out,value):
    value=copy.deepcopy(value);value.pop('package_id')
    value['package_id']=P.digest(value);A._write(out/A.MANIFEST,value);return value


def test_plan_is_read_only_and_never_follows_borrowed_pointer(rebind_case):
    parent,candidate,_=rebind_case;before=P._files(parent),P._files(candidate)
    p=plan(rebind_case)
    assert not p['current_package_written'] and not p['training_execution_verified']
    assert p['metadata_transitions'][0]['kind']=='borrowed-pointer-to-pinned-local-layout-v1'
    pointer=next(e for e in p['copies'] if e['source_name']=='native_bundle.json')
    assert pointer['source_scope']=='parent' and pointer['destination']=='checkpoint/native_bundle.json'
    assert p['parent_base_rule_counters']['E']==[0,0] and p['parent_embedding_u_steps']==9
    assert before==(P._files(parent),P._files(candidate))


def test_embedding_validation_streams_every_value_without_a_resident_mapping(tmp_path,monkeypatch):
    path=tmp_path/'E.npy'
    values=np.zeros((3000,256),np.int16);values[-1,-1]=256;np.save(path,values)
    original=Path.open;reads=[]
    class Stream:
        def __init__(self,stream):self.stream=stream
        def read(self,size=-1):
            assert 0<=size<=1<<20
            reads.append(size);return self.stream.read(size)
        def __getattr__(self,name):return getattr(self.stream,name)
        def __enter__(self):return self
        def __exit__(self,*args):self.stream.close()
    def opened(self,*args,**kwargs):
        stream=original(self,*args,**kwargs)
        return Stream(stream) if self==path and args==('rb',) else stream
    monkeypatch.setattr(Path,'open',opened)
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('embedding validation must not map/load the whole array'))
    R._embedding_values(path)
    assert reads.count(1<<20)==1 and sum(reads)>=values.nbytes
    # A forbidden value in the last chunk must still be detected.
    values[-1,-1]=1;np.save(path,values)
    with pytest.raises(ValueError,match='embedding conversion'):R._embedding_values(path)


def test_archive_preserves_current_state_fixed_layout_and_historical_seal(rebind_case,tmp_path):
    parent,candidate,seal=rebind_case;before=P._files(parent),P._files(candidate)
    out=tmp_path/'archive';m=archive(rebind_case,out)
    assert A.check_local_archive(out,m['package_id'])==m
    assert m['qualification']=='fixture-local-archive' and not m['independent_numerical_replay_verified']
    assert not m['quality_promotion'] and not m['serving_advertised']
    assert m['modification_summary']['learned_weights_modified'] and m['modification_summary']['optimizer_modified']
    for n,role in R._base(candidate)['roles'].items():
        if role in ('learned','optimizer','continuation'):assert (out/'checkpoint'/n).read_bytes()==(candidate/n).read_bytes()
    assert (out/'checkpoint/tool_sources/component/fixed.npy').read_bytes()==(parent/'tool_sources/component/fixed.npy').read_bytes()
    assert (out/'checkpoint/native_bundle.json').read_bytes()==(parent/'native_bundle.json').read_bytes()
    assert (out/'provenance/initial-native-binding.json').read_bytes()==(parent/'native_binding.json').read_bytes()
    assert (out/'provenance/initial-BOUND.sha256').read_text()==seal+'\n'
    assert not (out/'checkpoint/BOUND.sha256').exists()
    with pytest.raises(ValueError):J.check_source_package(out/'checkpoint',m['package_id'])
    with pytest.raises((ValueError,FileNotFoundError)):NB.verify(out/'checkpoint')
    with pytest.raises((ValueError,FileNotFoundError)):P.check_package(out,m['package_id'])
    assert before==(P._files(parent),P._files(candidate))


@pytest.mark.parametrize('fault',('none','missing-source-evidence','changed-source','changed-effective-metadata'))
def test_raw_checkpoint_parent_is_distinct_and_requires_external_snapshot_authentication(rebind_case,tmp_path,fault):
    parent,_,seal=rebind_case
    initial=tmp_path/'initial-archive';archive(rebind_case,initial)
    observation=R._json(initial/'provenance/local-observation.json')
    raw=tmp_path/'raw-source';shutil.copytree(parent,raw)
    for name in R.SEALS:(raw/name).unlink()
    source_files=P._files(raw);pin=P.digest(source_files)
    source_parent=dict(kind='raw-native-checkpoint-inventory',sha256=pin)
    # This fixture explicitly pins the effective fixed metadata. Production
    # observers additionally bind the actual source invocation/run receipts.
    trusted_state=dict(fixture_only=True,checkpoint_inventory_sha256=pin,
        fixed_metadata={'cfg.npy':source_files['cfg.npy']},initial_binding_sha256=seal)
    state=copy.deepcopy(trusted_state)
    if fault=='changed-effective-metadata':state['fixed_metadata']['cfg.npy']['sha256']='f'*64
    source_receipt=tmp_path/'source-state.json';A._write(source_receipt,state)
    observation['source_parent']=source_parent
    observation['evidence_files']={'source-state.json':dict(size=source_receipt.stat().st_size,
        sha256=P.J.file_sha(source_receipt))}
    sources={'source-state.json':source_receipt}
    if fault=='missing-source-evidence':observation['evidence_files']={};sources={}
    if fault=='changed-source':(raw/'E.tset.txt').write_text('changed source fixture\n')
    def observer(proposed,record):
        return (record==observation and proposed['initial_binding_sha256']==seal and
            record['source_parent']==source_parent and P.digest(P._files(raw))==pin and
            R._json(source_receipt)==trusted_state)
    out=tmp_path/'raw-parent-archive'
    args=dict(observation=observation,expected_observation_sha256=P.digest(observation),
        expected_source_parent=source_parent,observation_verifier=observer,evidence_sources=sources)
    if fault!='none':
        with pytest.raises(ValueError):archive(rebind_case,out,**args)
        assert not out.exists()
    else:
        result=archive(rebind_case,out,**args)
        assert result['source_parent']==source_parent and result['initial_binding_sha256']==seal
        assert result['modification_summary']['comparison_baseline']=='immutable-initial-native-binding'
        assert not result['independent_numerical_replay_verified'] and not result['quality_promotion']
        assert A.check_local_archive(out,result['package_id'])==result


def test_cfg_header_normalization_is_explicit_and_does_not_rewrite_model_state(rebind_case,tmp_path):
    parent,candidate,_=rebind_case
    path=candidate/'cfg.npy';value=np.load(path)
    with path.open('wb') as stream:np.lib.format.write_array(stream,value,version=(2,0),allow_pickle=False)
    before=path.read_bytes();p=plan(rebind_case)
    transition=next(e for e in p['metadata_transitions'] if e['name']=='cfg.npy')
    assert transition['kind']=='cfg-identical-values-header-canonicalization-v1'
    out=tmp_path/'archive';archive(rebind_case,out)
    assert (out/'checkpoint/cfg.npy').read_bytes()==(parent/'cfg.npy').read_bytes() and path.read_bytes()==before


def test_serialization_changes_do_not_claim_effective_parameter_updates(rebind_case,tmp_path):
    parent,candidate,_=rebind_case
    for name in ('E.npy','0.qkv.m.npy'):shutil.copyfile(parent/name,candidate/name)
    path=candidate/'E.npy';value=np.load(path)
    with path.open('wb') as stream:np.lib.format.write_array(stream,value,version=(2,0),allow_pickle=False)
    m=archive(rebind_case,tmp_path/'archive')
    assert not m['modification_summary']['learned_weights_modified']
    assert 'E.npy' in m['modification_summary']['serialized_state_changes']['learned']


def test_explicit_pinned_run_metadata_is_materialized_without_ancestor_search(rebind_case,tmp_path):
    parent,candidate,_=rebind_case
    (candidate/'tokenizer.json').unlink()
    run=tmp_path/'run';run.mkdir();shutil.copyfile(parent/'tokenizer.json',run/'tokenizer.json')
    run_files=P._files(run);out=tmp_path/'archive'
    p=plan(rebind_case,job_run=run,expected_run_files=run_files)
    assert next(e for e in p['copies'] if e['source_name']=='tokenizer.json')['source_scope']=='job_run'
    archive(rebind_case,out,job_run=run,expected_run_files=run_files)
    assert (out/'checkpoint/tokenizer.json').read_bytes()==(parent/'tokenizer.json').read_bytes()


def test_actual_run_parent_cfg_layout_is_explicitly_resolved(rebind_case,tmp_path):
    parent,candidate,seal=rebind_case
    run=tmp_path/'run';run.mkdir();step=run/'step_00128';candidate.rename(step)
    for name in ('cfg.npy','tokenizer.json'):shutil.move(step/name,run/name)
    case=parent,step,seal;run_files={n:P._files(run)[n] for n in ('cfg.npy','tokenizer.json')}
    # The explicit scope may be the checkpoint's actual parent. There is no
    # recursive RUN inventory or implicit lookup of its other checkpoints.
    p=plan(case,job_run=run,expected_run_files=run_files)
    assert p['fixed_metadata_sources']['cfg.npy']['source_scope']=='job_run'
    out=tmp_path/'archive';m=archive(case,out,job_run=run,expected_run_files=run_files)
    assert A.check_local_archive(out,m['package_id'])==m
    assert (out/'checkpoint/cfg.npy').read_bytes()==(parent/'cfg.npy').read_bytes()
    with pytest.raises(ValueError,match='explicit pinned RUN metadata'):plan(case)


def test_conflicting_run_cfg_cannot_be_hidden_by_checkpoint_cfg(rebind_case,tmp_path):
    parent,_,_=rebind_case;run=tmp_path/'run';run.mkdir()
    cfg=np.load(parent/'cfg.npy');cfg[6]+=1;np.save(run/'cfg.npy',cfg)
    with pytest.raises(ValueError,match='RUN cfg values'):
        plan(rebind_case,job_run=run,expected_run_files=P._files(run))


@pytest.mark.parametrize('change',['fixed-asset','cfg-value','scale-value','bad-trit','missing-optimizer','extra','stale-seal','latent','lora','rewound-clock'])
def test_repinned_candidate_cannot_change_fixed_semantics_or_state_profile(rebind_case,change):
    parent,candidate,_=rebind_case
    if change=='fixed-asset':(candidate/'tool_sources/component/fixed.npy').write_bytes(b'corrupt')
    elif change=='cfg-value':
        path=candidate/'cfg.npy';value=np.load(path);value[-1]+=1;np.save(path,value)
    elif change in ('scale-value','bad-trit'):
        path=candidate/('E.e.npy' if change=='scale-value' else 'E.npy');value=np.load(path);value.flat[0]=2 if change=='scale-value' else 255;np.save(path,value)
    elif change=='missing-optimizer':(candidate/'0.qkv.m.npy').unlink()
    elif change=='extra':(candidate/'unexplained').write_bytes(b'x')
    elif change=='stale-seal':shutil.copyfile(parent/'BOUND.sha256',candidate/'BOUND.sha256')
    elif change=='latent':(candidate/'latent').mkdir();(candidate/'latent/meta.npy').write_bytes(b'x')
    elif change=='rewound-clock':np.save(candidate/'gf.ct.npy',np.array([0,0],np.int64))
    else:np.save(candidate/'lora.npy',np.zeros(1,np.int64))
    with pytest.raises((ValueError,FileNotFoundError)):plan(rebind_case)


@pytest.mark.parametrize('change',['verifier','observation-pin','plan-pin','verifier-pin','class','budget'])
def test_unverified_local_observation_never_publishes_archive(rebind_case,tmp_path,change):
    opts={}
    if change=='verifier':opts['observation_verifier']=lambda *a:False
    elif change=='observation-pin':opts['expected_observation_sha256']='f'*64
    elif change=='plan-pin':opts['expected_plan_sha256']='f'*64
    elif change=='verifier-pin':opts['expected_verifier_sha256']='f'*64
    elif change=='class':opts['expected_evidence_class']='native-local-run-observed'
    else:opts['max_output_bytes']=1
    out=tmp_path/'rejected'
    with pytest.raises(ValueError):archive(rebind_case,out,**opts)
    assert not out.exists()


@pytest.mark.parametrize('field',['independent_numerical_replay_verified','quality_promotion','serving_advertised','actor_executor'])
def test_self_rehash_cannot_grant_replay_promotion_or_serving(rebind_case,tmp_path,field):
    out=tmp_path/'archive';m=archive(rebind_case,out);m[field]=True;m=rehash(out,m)
    with pytest.raises(ValueError):A.check_local_archive(out,m['package_id'])


def test_fixture_requires_explicit_fixture_evaluation_opt_in(rebind_case,tmp_path):
    out=tmp_path/'archive';m=archive(rebind_case,out)
    with pytest.raises(ValueError):A.verified_model_inputs(out,m['package_id'])
    result=A.verified_model_inputs(out,m['package_id'],allow_fixture=True)
    assert result['checkpoint']==str((out/'checkpoint').resolve()) and result['scope']=='unpromoted-evaluation-only'


@pytest.mark.parametrize('change',['missing-training-pins','false-value-change'])
def test_self_rehash_cannot_discard_proof_links_or_mislabel_changes(rebind_case,tmp_path,change):
    out=tmp_path/'archive';m=archive(rebind_case,out)
    if change=='missing-training-pins':m['training_pins']={}
    else:m['modification_summary']['learned_weights_modified']=False
    m=rehash(out,m)
    with pytest.raises(ValueError):A.check_local_archive(out,m['package_id'])


def test_small_default_budget_rejects_before_any_source_inventory(rebind_case,monkeypatch):
    monkeypatch.setattr(NB,'verify',lambda *a:pytest.fail('unexpected wide verification'))
    with pytest.raises(ValueError,match='resource budget'):plan(rebind_case,max_input_bytes=1)
