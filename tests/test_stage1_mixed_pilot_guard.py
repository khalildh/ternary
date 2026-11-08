"""Small guard/process fixtures only: no compiler, model, Metal or GPU work."""
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def guard(monkeypatch):
    root=Path(__file__).resolve().parents[1];monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('mixed_guard_fixture',root/'scripts/run_stage1_mixed_pilot_guard.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_active_interpreter_and_inherited_gpu_disable_are_explicit(guard,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');monkeypatch.setenv('TERN_DEVICE','cpu')
    env,controlled=guard.environment('train',Path('/fixture'))
    assert env['TERN_NO_GPU']=='0' and env['TERN_DEVICE']=='gpu'
    assert controlled['TERN_GPU_LOG']==controlled['TERN_METAL_LOG']=='1'
    for stage in ['base','init','join','compile']:
        env,_=guard.environment(stage,Path('/fixture'))
        assert env['TERN_NO_GPU']=='1' and env['TERN_DEVICE']=='cpu'
    commands=guard.python_commands('pilot','job','repo','binary','pin')
    assert all(c[0]==sys.executable and 'uv' not in c for c in commands.values())


@pytest.mark.parametrize('fault',['none','immediate','rss','free','time','observer_timeout','stubborn'])
def test_monitor_failures_cleanup_and_empty_samples(guard,tmp_path,monkeypatch,fault):
    class Process:
        pid=4242;returncode=None;polls=0
        def poll(self):
            self.polls+=1
            if fault=='immediate' or fault=='none' and self.polls>=2:self.returncode=0
            return self.returncode
        def wait(self,timeout):
            assert timeout==2
            if fault=='stubborn' and self.returncode is None:raise subprocess.TimeoutExpired('fixture',timeout)
            if self.returncode is None:self.returncode=-15
            return self.returncode
    proc=Process();signals=[];observations=[0];free_calls=[0];tick=[0]
    def observe(group):
        assert group==4242;observations[0]+=1
        if fault=='observer_timeout' and observations[0]==1:raise subprocess.TimeoutExpired('ps fixture',2)
        return {} if proc.returncode is not None else {4242:dict(rss_kib=2048 if fault in ['rss','stubborn'] else 1,identity='created fixture')}
    def pressure():
        free_calls[0]+=1
        return 24 if fault=='free' and free_calls[0]>1 else 50
    def clock():tick[0]+=61 if fault=='time' else 1;return tick[0]
    def send(group,sig):
        assert group==4242;signals.append(sig)
        if sig==signal.SIGKILL or fault!='stubborn':proc.returncode=-int(sig)
    monkeypatch.setattr(guard,'free_percent',pressure);monkeypatch.setattr(guard,'processes',observe)
    monkeypatch.setattr(guard,'time',SimpleNamespace(monotonic=clock,sleep=lambda _:None))
    monkeypatch.setattr(guard.subprocess,'Popen',lambda *a,**k:proc);monkeypatch.setattr(guard.os,'killpg',send)
    monkeypatch.setattr(guard.os,'kill',lambda *a:pytest.fail('no surviving fixture PID expected'))
    result=guard.run_child(['fixture'],cwd=tmp_path,env={},log=tmp_path/'log',seconds=60,cap_kib=1024)
    assert result['leftover_owned_pids']==[] and result['cleanup_errors']==[]
    if fault in ['none','immediate']:
        assert result['code']==0 and result['stop'] is None and not signals
    else:assert result['stop'] is not None and signal.SIGTERM in signals
    if fault=='immediate':assert result['sample_count']==0 and result['min_free_percent']==50
    if fault=='observer_timeout':assert result['error']['type']=='TimeoutExpired'
    if fault=='stubborn':assert signals==[signal.SIGTERM,signal.SIGKILL]


def test_low_floor_before_launch_has_receipt_data_without_samples(guard,tmp_path,monkeypatch):
    monkeypatch.setattr(guard,'free_percent',lambda:24)
    monkeypatch.setattr(guard.subprocess,'Popen',lambda *a,**k:pytest.fail('must not start child'))
    r=guard.run_child(['fixture'],cwd=tmp_path,env={},log=tmp_path/'log',seconds=1,cap_kib=1)
    assert r['code'] is None and r['stop']=='memory_floor_before_launch' and r['sample_count']==0
    assert r['peak_group_rss_kib']==0 and r['min_free_percent']==24


def test_spawn_failure_keeps_empty_sample_error_receipt(guard,tmp_path,monkeypatch):
    monkeypatch.setattr(guard,'free_percent',lambda:50)
    def fail(*a,**k):raise OSError('synthetic spawn failure')
    monkeypatch.setattr(guard.subprocess,'Popen',fail)
    r=guard.run_child(['fixture'],cwd=tmp_path,env={},log=tmp_path/'log',seconds=1,cap_kib=1)
    assert r['code'] is None and r['sample_count']==0 and r['error']['type']=='OSError'
    assert r['stop']=='guard_observation_or_execution_error' and r['leftover_group_pids']==[]


@pytest.mark.parametrize('observer',['free_percent','processes'])
def test_shared_observer_subprocess_timeout_is_bounded(guard,monkeypatch,observer):
    def fail(*a,**k):
        assert k['timeout']==2
        raise subprocess.TimeoutExpired('observer fixture',2)
    monkeypatch.setattr(guard.subprocess,'run' if observer=='free_percent' else 'check_output',fail)
    with pytest.raises(subprocess.TimeoutExpired):
        guard.free_percent() if observer=='free_percent' else guard.processes(1)


def test_reused_pid_is_not_signalled_and_leftover_is_not_hidden(guard,monkeypatch):
    proc=SimpleNamespace(pid=42,poll=lambda:0)
    monkeypatch.setattr(guard,'processes',lambda _: {99:dict(identity='different start',rss_kib=1)})
    monkeypatch.setattr(guard.os,'kill',lambda *a:pytest.fail('must not kill reused PID'))
    tick=[0]
    def clock():tick[0]+=3;return tick[0]
    monkeypatch.setattr(guard,'time',SimpleNamespace(monotonic=clock,sleep=lambda _:None))
    left,errors=guard._cleanup(proc,{99:dict(identity='old start',rss_kib=1)})
    assert list(left)==[99] and not errors


@pytest.mark.parametrize('ready,kernel,fallback,confirmed',[(0,0,0,False),(1,0,0,False),(0,1,0,False),(1,1,0,True),(1,1,1,False)])
def test_metal_claim_requires_readiness_and_dispatch(guard,tmp_path,ready,kernel,fallback,confirmed):
    p=tmp_path/'synthetic_log';p.write_text(('tern: metal ready on fixture in 1.0 ms\n' if ready else '')+
        ('gpu: kernel fixture, 1 x 1 x 1 groups of 1 x 1 x 1, queued\n' if kernel else '')+
        ('gpu: no Metal device, using the CPU\n' if fallback else ''))
    assert guard.metal_evidence(p)['confirmed'] is confirmed


def test_real_tiny_cpu_child_cleanup(guard,tmp_path):
    env,_=guard.environment('base',tmp_path)
    r=guard.run_child([sys.executable,'-c','print("CPU-only guard fixture")'],cwd=tmp_path,env=env,
        log=tmp_path/'cpu.log',seconds=5,cap_kib=128*1024)
    assert r['code']==0 and r['stop'] is None and not r['leftover_owned_pids']
    assert not r['metal']['confirmed'] and r['python_executable']==sys.executable


@pytest.mark.parametrize('fault',['none','changed','extra'])
def test_existing_input_is_authenticated_without_rebuilding(guard,tmp_path,fault):
    view=tmp_path/'input';view.mkdir();(view/'state').write_bytes(b'original fixture')
    table=tmp_path/'inventory.json';table.write_text(json.dumps({'state':dict(size=16,sha256=guard.sha(view/'state'))}))
    pin=guard.sha(table)
    if fault=='changed':(view/'state').write_bytes(b'changed! fixture')
    if fault=='extra':(view/'extra').write_bytes(b'undeclared')
    if fault=='none':assert guard.authenticate_input(view,table,pin)['all_member_bytes_authenticated']
    else:
        with pytest.raises(AssertionError):guard.authenticate_input(view,table,pin)


def test_authentication_and_exec_remain_inside_monitored_cpu_child(guard,tmp_path):
    view=tmp_path/'input';view.mkdir();(view/'state').write_bytes(b'fixture')
    table=tmp_path/'inventory.json';table.write_text(json.dumps({'state':dict(size=7,sha256=guard.sha(view/'state'))}))
    receipt=tmp_path/'authenticated.json';env,_=guard.environment('base',tmp_path)
    command=[sys.executable,str(Path(guard.__file__).resolve()),'_authenticate_exec',str(view),str(table),guard.sha(table),
        str(receipt),sys.executable,'-c','print("CPU-only authenticated-exec fixture")']
    r=guard.run_child(command,cwd=tmp_path,env=env,log=tmp_path/'exec.log',seconds=5,cap_kib=128*1024)
    assert r['code']==0 and r['stop'] is None and not r['leftover_group_pids']
    assert json.loads(receipt.read_text())['all_member_bytes_authenticated']
    assert 'authenticated-exec fixture' in (tmp_path/'exec.log').read_text()
