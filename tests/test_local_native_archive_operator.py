"""Local observer fixtures only: no model, trainer or GPU is executed."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from crowd import agent_package as P

spec=importlib.util.spec_from_file_location('local_native_archive_operator',
    Path(__file__).resolve().parents[1]/'scripts/local_native_archive.py')
O=importlib.util.module_from_spec(spec);spec.loader.exec_module(O)


@pytest.fixture
def local_receipts(tmp_path):
    parent=tmp_path/'parent';run=tmp_path/'run';trainer=tmp_path/'trainer-not-executable.txt'
    trainer.write_text('fixture only; never executed\n')
    request=dict(parent=str(parent),run=str(run),candidate=str(run/'step_00032'),trainer=str(trainer),
        initial_binding_sha256='a'*64,trainer_sha256=P.J.file_sha(trainer),data_sha256='b'*64,
        replay_sha256='c'*64,sources_argument='sources=fixture-native:20,fixture-replay:80')
    command=['/usr/bin/time','-l',str(trainer),'train',str(run),'from='+str(parent),
        'from_opt=1','etrit=1','batch=4','seq=512','stop=128','ckpt_every=32','resume=0','resume_dir=1',
        request['sources_argument']]
    config=dict(command=command,source_binding_sha256='a'*64,data_manifest_sha256='b'*64,
        replay_manifest_sha256='c'*64,environment={'TERN_DEVICE':'gpu'},
        frozen_validation={'test_selection_forbidden':True})
    execution=dict(command=command,source_binding_sha256='a'*64,data_manifest_sha256='b'*64,
        returncode=0,stop_reason=None,training_started=True,full_model_GPU=True,quality_promoted=False)
    request['receipts']={}
    def write(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value)+'\n')
        request['receipts'][name]=dict(path=str(path),sha256=P.J.file_sha(path))
    write('config.json',config);write('native-execution.json',execution)
    completion=dict(native_execution_sha256=request['receipts']['native-execution.json']['sha256'],
        completed_updates=128,processed_tokens=262144,cfg_bytes_match_parent=True,quality_promoted=False,
        checkpoint_counters={'32':dict(active_base_counter=313733,E_U_counter=313733,E_SRM_counter=[0,0])})
    write('completion.json',completion)
    plan=dict(initial_binding_sha256='a'*64,parent_embedding_u_steps=313701,current_embedding_u_steps=313733,
        parent_base_rule_counters={'E':[0,0],'0.C':[0,313701]},current_base_rule_counters={'E':[0,0],'0.C':[0,313733]})
    observation=dict(session_steps_completed=32,native_run_completed_updates=128,
        trainer_sha256=request['trainer_sha256'],data_sha256='b'*64,
        config_sha256=request['receipts']['config.json']['sha256'],
        native_execution_sha256=request['receipts']['native-execution.json']['sha256'],
        source_parent=dict(kind='initial-native-binding',sha256='a'*64),
        evidence_files={n:dict(size=Path(e['path']).stat().st_size,sha256=e['sha256']) for n,e in request['receipts'].items()})
    return request,plan,observation


def test_local_observer_binds_saved_prefix_separately_from_completed_run(local_receipts):
    request,plan,observation=local_receipts
    assert O.verify_selected(plan,observation,request) is True
    assert observation['session_steps_completed']==32 and observation['native_run_completed_updates']==128


@pytest.mark.parametrize('fault',('receipt-bytes','trainer-bytes','candidate128','clock-reset','full-run-as-prefix','source-parent','evidence'))
def test_local_observer_rejects_disconnected_execution(local_receipts,fault):
    request,plan,observation=copy.deepcopy(local_receipts)
    if fault=='receipt-bytes':Path(request['receipts']['native-execution.json']['path']).write_text('{}')
    elif fault=='trainer-bytes':Path(request['trainer']).write_text('changed')
    elif fault=='candidate128':request['candidate']=str(Path(request['run'])/'step_00128')
    elif fault=='clock-reset':plan['current_base_rule_counters']['0.C'][1]=32
    elif fault=='full-run-as-prefix':observation['session_steps_completed']=128
    elif fault=='source-parent':observation['source_parent']['sha256']='f'*64
    else:observation['evidence_files'].pop('completion.json')
    with pytest.raises(ValueError):O.verify_selected(plan,observation,request)


@pytest.mark.parametrize('fault',('none','time','rss','free','observation'))
def test_guard_caps_and_observation_failure_terminate_only_owned_session(tmp_path,monkeypatch,fault):
    spec=importlib.util.spec_from_file_location('local_native_archive_guard',
        Path(__file__).resolve().parents[1]/'scripts/local_native_archive_guard.py')
    G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G)
    class Process:
        pid=4242;returncode=None;polls=0
        def poll(self):
            self.polls+=1
            if self.polls>=3 and self.returncode is None:self.returncode=0
            return self.returncode
        def wait(self,timeout):
            if self.returncode is None:self.returncode=0
            return self.returncode
        def kill(self):self.returncode=-9
    proc=Process();signals=[];tick=[0];observations=[0]
    def pressure():
        observations[0]+=1
        if fault=='observation' and observations[0]>1:raise RuntimeError('fixture observer failure')
        return 24 if fault=='free' and observations[0]>1 else 50
    def clock():tick[0]+=50 if fault=='time' else 1;return tick[0]
    def snapshot(group):
        assert group==proc.pid
        return {} if proc.returncode is not None else {proc.pid:dict(rss_kib=600000 if fault=='rss' else 1024,identity='fixture')}
    def kill_group(group,sig):
        assert group==proc.pid;signals.append(group);proc.returncode=-15
    monkeypatch.setattr(G,'free_percent',pressure);monkeypatch.setattr(G,'processes',snapshot)
    monkeypatch.setattr(G.time,'monotonic',clock);monkeypatch.setattr(G.time,'sleep',lambda _:None)
    monkeypatch.setattr(G.subprocess,'Popen',lambda *a,**kw:proc)
    monkeypatch.setattr(G.os,'killpg',kill_group)
    monkeypatch.setattr(G.os,'kill',lambda pid,sig:pytest.fail('no untracked individual process should be signalled'))
    monkeypatch.setattr(G.sys,'argv',['guard','preflight','request.json','a'*64,str(tmp_path/'out'),str(tmp_path/'guard'),
        '--lease','fixture-only; no real child'])
    if fault=='observation':
        with pytest.raises(RuntimeError,match='fixture observer failure'):G.main()
    else:assert G.main()==(0 if fault=='none' else 1)
    receipt=json.loads((tmp_path/'guard/execution.json').read_text())
    assert receipt['leftover_owned_pids']==[]
    assert receipt['stop_reason']=={'none':None,'time':'time_cap','rss':'group_rss_cap','free':'memory_floor',
        'observation':'guard_observation_or_execution_error'}[fault]
    assert bool(signals)==(fault!='none')
