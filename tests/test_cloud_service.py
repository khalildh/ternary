import copy
import threading
import time

import pytest

from crowd import agent_package as P
from scripts.webgpu_train.cloud_service import Service, accept_result


def receipt():
    request = dict(campaign_id='campaign',package_id='base',shards=[{'job_sha256':'a'},{'job_sha256':'b'}])
    pins = {'heldout_sha256':'heldout'}
    outcome = dict(native_replay_verified=True,promoted=False,active_package_id='base',
        shard_receipts=[dict(job_sha256=s['job_sha256'],native_replay_verified=True) for s in request['shards']],
        evaluation=dict(approved=False,evaluation_pins=pins,source_package_id='base',candidate_package_id='candidate'))
    result = dict(guard=dict(returncode=0,stop_reason=None,leftover_owned_pids=[]),checkpoint=None,kernel_launches=10,
        result=dict(completed=True,request_sha256=P.digest(request),source_package_id='base',campaign_id='campaign',outcome=outcome))
    return request,pins,result


@pytest.mark.parametrize('mutation', ['guard','pin','source','missing-shard','approval','candidate'])
def test_failures_cannot_authorize_promotion(mutation):
    request,pins,result = receipt()
    assert not accept_result(result,request,pins)['promoted']
    if mutation=='guard': result['guard']['stop_reason']='memory_floor'
    if mutation=='pin': result['result']['request_sha256']='another'
    if mutation=='source': result['result']['source_package_id']='another'
    if mutation=='missing-shard': result['result']['outcome']['shard_receipts'].pop()
    if mutation=='approval': result['result']['outcome']['promoted']=True
    if mutation=='candidate': result['result']['outcome']['active_package_id']='candidate'
    with pytest.raises(ValueError): accept_result(result,request,pins)


def test_rejected_round_advances_once_and_keeps_existing_checkpoint():
    request,pins,result = receipt(); token=P.digest(request)
    service=Service.__new__(Service)
    service.failed=False; service.namespace='pilot'; service.initial={'evaluation_pins':pins}
    service.co=None; service.package='original'
    service.journal=dict(verification=token,history=[],round=0,checkpoint=None,package_id='base',submitted_status={})
    service.store={'pilot/request/'+token:request,'pilot/result/'+token:result}
    service.refresh()
    service.refresh()  # Duplicate delivery/poll cannot apply the round twice.
    assert service.journal['round']==1 and len(service.journal['history'])==1
    assert service.package=='original' and service.journal['package_id']=='base'
    assert service.journal['checkpoint'] is None
    assert service.store['pilot/journal']['verification'] is None


def test_failed_persistence_closes_receiver():
    class Broken(dict):
        def __setitem__(self,key,value): raise OSError('store unavailable')
    service=Service.__new__(Service)
    service.failed=False; service.namespace='pilot'; service.store=Broken(); service.journal={}
    with pytest.raises(OSError): service.commit()
    assert service.failed
    with pytest.raises(RuntimeError): service.refresh()


def test_gpu_evidence_preserves_captured_native_launch_counts(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from crowd import llm_jobs as J
    path=tmp_path/'gpu.jsonl'
    monkeypatch.setattr(J.subprocess,'run',lambda *a,**k:SimpleNamespace(
        stdout='train result',stderr='gpu: kernel first\ngpu: kernel second\n',returncode=0))
    assert J.run(['trainer','train'],device='gpu',env={'TERN_GPU_EVIDENCE_LOG':str(path)})=='train result'
    assert json.loads(path.read_text())['kernel_launches']==2
    J.run(['tool','merge'],device='cpu',env={'TERN_GPU_EVIDENCE_LOG':str(path)})
    assert len(path.read_text().splitlines())==1


@pytest.mark.parametrize('round_number,attempts,expires_at', [(0,0,None),(8,12,1),(100,200,1)])
def test_preparation_keeps_status_and_wait_replies_responsive(round_number,attempts,expires_at):
    service=Service.__new__(Service)
    service.lock=threading.RLock(); service.failed=False; service.co=None
    service.preparing=False; service.namespace='pilot'; service.store={}
    service.journal=dict(verification=None,history=[],round=round_number,attempts=attempts,phase='ready',
        package_id='base',expires_at=expires_at)
    assert service.status()['rounds']=='ongoing'
    assert service.status()['done'] is False
    entered=threading.Event(); release=threading.Event(); finished=threading.Event()
    def ensure():
        entered.set()
        assert release.wait(5)
        service.co=object()
        finished.set()
    service.ensure=ensure
    try:
        reply=service.next_job('worker',opted_in=True)
        assert 'wait 1000' in reply and 'not started training' in reply
        assert entered.wait(1)
        # The preparation worker holds the coordinator lock. These responses
        # must still return without waiting for package hashing or compression.
        assert service.status()['phase']=='preparing'
        assert 'wait 1000' in service.next_job('second',opted_in=True)
        assert 'not recorded' in service.report_progress({},'second',b'')
    finally:
        release.set()
    assert finished.wait(1)
    with service.lock:
        assert not service.preparing and service.journal['phase']=='ready'


def test_redeploy_preserves_completed_history_but_rejects_active_or_changed_model():
    from scripts.webgpu_train.cloud_campaign import rebind_idle_journal
    old=dict(model_content_sha256='same',config=dict(campaign_id='old',package_id='base',
        inputs={'heldout':'fixed','judge-dependencies.json':'old-code'},opts='same-training'))
    new=copy.deepcopy(old)
    new['config'].update(campaign_id='new',package_id='repinned-base')
    new['config']['inputs']['judge-dependencies.json']='new-code'
    journal=dict(campaign_id='old',package_id='base',phase='ready',round=1,attempts=1,
        checkpoint=None,verification=None,receiver=None,history=[{'outcome':{'promoted':False}}],expires_at=123)
    migrated=rebind_idle_journal(journal,old,new)
    assert migrated['history']==journal['history'] and migrated['round']==1
    assert migrated['expires_at']==123 and migrated['package_id']=='repinned-base'
    assert journal['campaign_id']=='old'
    for field,value in [('receiver','unacknowledged'),('verification','pending'),('checkpoint','learned')]:
        changed=copy.deepcopy(journal); changed[field]=value
        with pytest.raises(ValueError): rebind_idle_journal(changed,old,new)
    changed=copy.deepcopy(new); changed['model_content_sha256']='different'
    with pytest.raises(ValueError): rebind_idle_journal(journal,old,changed)
    changed=copy.deepcopy(new); changed['config']['inputs']['heldout']='different'
    with pytest.raises(ValueError): rebind_idle_journal(journal,old,changed)


def test_runtime_upgrade_preserves_approved_checkpoint_and_rejects_substitution():
    from scripts.webgpu_train.cloud_campaign import rebind_completed_checkpoint
    def signed(body):
        body=copy.deepcopy(body);body.pop('package_id',None)
        return dict(body,package_id=P.digest(body))
    active=signed(dict(files={'weights':{'sha256':'learned'},'circuits':{'sha256':'fixed'}},
                       replay_pins={'browser':'old'},evaluation_pins={'judge':'old'}))
    rebound=signed(dict(active,replay_pins={'browser':'new'},evaluation_pins={'judge':'new'}))
    old=dict(model_content_sha256='same-base',replay_pins=active['replay_pins'],
             evaluation_pins=active['evaluation_pins'],config=dict(campaign_id='old',package_id='base',
             inputs={'heldout':'fixed','judge-dependencies.json':'old'},opts='same',examples_per_family=4))
    new=copy.deepcopy(old);new.update(replay_pins=rebound['replay_pins'],evaluation_pins=rebound['evaluation_pins'])
    new['config'].update(campaign_id='new',package_id='new-base')
    new['config']['inputs']['judge-dependencies.json']='new'
    journal=dict(campaign_id='old',package_id=active['package_id'],phase='ready',round=3,
                 checkpoint='a'*64,receiver=None,verification=None,history=[{'outcome':{'promoted':True}}])
    result=rebind_completed_checkpoint(journal,old,new,active,rebound,'b'*64)
    assert result['history']==journal['history'] and result['round']==3
    assert result['checkpoint']=='b'*64 and result['package_id']==rebound['package_id']
    assert journal['checkpoint']=='a'*64
    for field,value in [('receiver','pending'),('verification','pending'),('checkpoint',None),('phase','verifying')]:
        changed=copy.deepcopy(journal);changed[field]=value
        with pytest.raises(ValueError):rebind_completed_checkpoint(changed,old,new,active,rebound,'b'*64)
    for field in ('weights','circuits'):
        bad=copy.deepcopy(rebound);bad['files'][field]['sha256']='substituted';bad=signed(bad)
        with pytest.raises(ValueError):rebind_completed_checkpoint(journal,old,new,active,bad,'b'*64)
    bad=copy.deepcopy(new);bad['config']['examples_per_family']=16
    with pytest.raises(ValueError):rebind_completed_checkpoint(journal,old,bad,active,rebound,'b'*64)
    bad=copy.deepcopy(rebound);bad['evaluation_pins']={'judge':'unapproved'};bad=signed(bad)
    with pytest.raises(ValueError):rebind_completed_checkpoint(journal,old,new,active,bad,'b'*64)


def test_public_history_uses_verified_receipts_not_device_claims():
    _,_,result=receipt(); outcome=result['result']['outcome']
    outcome['evaluation'].update(macro_gain_passed=True,regressed_families=['language'],
        scores={'base':{'language':{'tokens':2,'loss_sum_q16':131072}},
                'candidate':{'language':{'tokens':2,'loss_sum_q16':262144}}})
    for i,shard in enumerate(outcome['shard_receipts']):
        shard.update(worker=str(i),replay_files={'weights':{'sha256':'exact'}})
    service=Service.__new__(Service)
    service.preparing=False; service.failed=False; service.co=None; service.lock=threading.RLock()
    service.journal=dict(verification=None,round=1,attempts=1,expires_at=time.time()+600,phase='ready',package_id='base',
        history=[dict(request_sha256='request',round=0,outcome=outcome,snapshot={'workers':{'0':{},'1':{}}})])
    status=service.status()
    assert status['workers']=={} and status['round']==1
    previous=status['round_history'][0]
    assert previous['verified'] and not previous['promoted'] and previous['macro_gain_passed']
    assert all(w['native_replay_verified'] and w['replay_file_count']==1 for w in previous['workers'].values())


def test_explicit_budget_migration_preserves_gate_and_refuses_other_changes():
    from scripts.webgpu_train.cloud_campaign import rebind_idle_journal
    old=dict(model_content_sha256='same',config=dict(campaign_id='old',package_id='base',
        inputs={'heldout':'fixed','judge-dependencies.json':'old-code'},opts='same-training'))
    new=copy.deepcopy(old);new['config'].update(campaign_id='new',package_id='repinned',examples_per_family=16)
    new['config']['inputs']['judge-dependencies.json']='new-code'
    journal=dict(campaign_id='old',package_id='base',phase='ready',round=2,
        checkpoint=None,verification=None,receiver=None,history=[{'outcome':{'promoted':False}}])
    with pytest.raises(ValueError):rebind_idle_journal(journal,old,new)
    result=rebind_idle_journal(journal,old,new,examples_per_family=16)
    assert result['round']==2 and result['history']==journal['history']
    for key in ['heldout','judge-config.json']:
        changed=copy.deepcopy(new);changed['config']['inputs'][key]='different'
        with pytest.raises(ValueError):rebind_idle_journal(journal,old,changed,examples_per_family=16)
    changed=copy.deepcopy(new);changed['config']['opts']='different-lr'
    with pytest.raises(ValueError):rebind_idle_journal(journal,old,changed,examples_per_family=16)
    with pytest.raises(ValueError):rebind_idle_journal(journal,old,new,examples_per_family=4)


def test_training_curriculum_migration_requires_exact_pin_and_preserves_gate():
    from scripts.webgpu_train.cloud_campaign import rebind_idle_journal
    old=dict(model_content_sha256='same',config=dict(campaign_id='old',package_id='base',
        inputs={'curriculum.json':'a'*64,'heldout':'fixed','judge-dependencies.json':'old-code'},opts='same'))
    new=copy.deepcopy(old);new['config'].update(campaign_id='new',package_id='repinned',examples_per_family=16)
    new['config']['inputs']['curriculum.json']='b'*64
    journal=dict(campaign_id='old',package_id='base',phase='ready',round=2,checkpoint=None,
        verification=None,receiver=None,history=[{'outcome':{'promoted':False}}])
    with pytest.raises(ValueError):rebind_idle_journal(journal,old,new,examples_per_family=16)
    for wrong in ['c'*64,'invalid',True]:
        with pytest.raises(ValueError):
            rebind_idle_journal(journal,old,new,examples_per_family=16,curriculum_sha256=wrong)
    migrated=rebind_idle_journal(journal,old,new,examples_per_family=16,curriculum_sha256='b'*64)
    assert migrated['history']==journal['history'] and migrated['round']==2
    assert migrated['deployments'][-1]['curriculum_sha256']=='a'*64
    changed=copy.deepcopy(new);changed['config']['inputs']['heldout']='different'
    with pytest.raises(ValueError):
        rebind_idle_journal(journal,old,changed,examples_per_family=16,curriculum_sha256='b'*64)
