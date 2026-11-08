"""Synthetic process tests only; no compiler, model or GPU is started."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize('fault',('none','rss','free','time','observation'))
def test_fixed_guard_caps_and_observation_failure_preserve_terminal_evidence(tmp_path,monkeypatch,fault):
    root=Path(__file__).resolve().parents[1];monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('qualification_guard_test',root/'scripts/native_qualification_guard.py')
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
        if fault=='observation' and observations[0]>1:raise RuntimeError('synthetic observation failure')
        return 24 if fault=='free' and observations[0]>1 else 50
    def clock():tick[0]+=46 if fault=='time' else 1;return tick[0]
    def snapshot(group):
        assert group==proc.pid
        return {} if proc.returncode is not None else {proc.pid:dict(rss_kib=524289 if fault=='rss' else 1024,identity='synthetic')}
    def terminate(group,sig):assert group==proc.pid;signals.append(group);proc.returncode=-15
    monkeypatch.setattr(G,'free_percent',pressure);monkeypatch.setattr(G,'processes',snapshot)
    monkeypatch.setattr(G.time,'monotonic',clock);monkeypatch.setattr(G.time,'sleep',lambda _:None)
    monkeypatch.setattr(G.subprocess,'Popen',lambda *a,**kw:proc)
    monkeypatch.setattr(G.os,'killpg',terminate)
    monkeypatch.setattr(G.os,'kill',lambda *a:pytest.fail('untracked process must not be signalled'))
    out=tmp_path/'guard'
    def run():return G.run(['synthetic-only'],out,seconds=45,rss_mib=512,
        environment={'TERN_NO_GPU':'1'},lease='fixture-only; no child actually started')
    if fault=='observation':
        with pytest.raises(RuntimeError,match='synthetic observation failure'):run()
    else:assert run()==(0 if fault=='none' else 1)
    receipt=json.loads((out/'execution.json').read_text())
    assert receipt['leftover_owned_pids']==[] and bool(signals)==(fault!='none')
    assert receipt['stop_reason']=={'none':None,'rss':'group_rss_cap','free':'memory_floor',
        'time':'time_cap','observation':'guard_observation_or_execution_error'}[fault]
