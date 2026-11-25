"""Mechanical runtime kernel checks; assembled native program proof is pending."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT


def test_component_guard_rejects_changed_staging_before_any_launch(tmp_path,monkeypatch):
    from scripts.research_actors import run_common_program_guard as guard

    (tmp_path/'staging.json').write_text('{}\n')
    monkeypatch.setattr(guard.supervisor,'run_child',lambda *a,**k:pytest.fail('must reject before resource probe or child launch'))
    with pytest.raises(ValueError,match='approved staging pin changed'):
        guard.run('gpu',tmp_path,'unused','unused','0'*64,['fs'])


def test_component_gpu_environment_explicitly_overrides_inherited_disable(monkeypatch):
    from scripts.research_actors import run_common_program_guard as guard

    monkeypatch.setenv('TERN_NO_GPU','1');monkeypatch.setenv('TERN_DEVICE','cpu')
    env,controlled=guard.environment('gpu')
    assert env['TERN_NO_GPU']=='0' and env['TERN_DEVICE']=='gpu'
    assert controlled['TERN_GPU_LOG']==controlled['TERN_METAL_LOG']=='1'
    assert controlled['TERN_THREADS']=='4' and controlled['TERN_GC_MAX_MB']=='256'
    env,_=guard.environment('stage')
    assert env['TERN_NO_GPU']=='1' and env['TERN_DEVICE']=='cpu'


def test_component_guard_preserves_strict_floor_failure_receipt(tmp_path,monkeypatch):
    import json
    from scripts.research_actors import run_common_program_guard as guard

    target=tmp_path/'fresh_stage'
    source=ROOT/'scripts/research_actors/stage_common_program.py'
    probe=ROOT/'examples/actor_common_program_probe.tern'
    monkeypatch.setattr(guard.supervisor,'free_percent',lambda:25)
    def child(*args,**kwargs):
        assert kwargs['seconds']==90 and kwargs['cap_kib']==3*1024**2
        assert not kwargs['require_metal']
        with pytest.raises(MemoryError,match='strict25%'):
            guard.supervisor.free_percent()
        return dict(code=None,stop='guard_observation_or_execution_error',seconds=.1,
                    min_free_percent=None,peak_group_rss_kib=0,leftover_group_pids=[],
                    error=dict(type='MemoryError'),metal=dict(confirmed=False))
    monkeypatch.setattr(guard.supervisor,'run_child',child)
    with pytest.raises(RuntimeError):
        guard.run('stage',target,guard.file_sha256(source),guard.file_sha256(probe),'-',[])
    receipt=json.loads((tmp_path/'fresh_stage.stage-guard.json').read_text())
    assert receipt['status']=='stopped' and receipt['min_free_percent']==25
    assert receipt['supervisor']['error']['type']=='MemoryError' and not receipt['leftovers_after_cleanup']


def test_preparer_rejects_a_stale_wire_map_before_packaging(tmp_path):
    from tfs.actor_common_program import _normalize

    source=tmp_path/'export.tern'
    source.write_text('import actor_common_bind as B\nB.export(B.ingress(2),args()[0])\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1'},
                        capture_output=True,text=True,timeout=10)
    assert proc.returncode==0,proc.stdout+proc.stderr
    with pytest.raises(ValueError,match='wire ABI'):
        _normalize(tmp_path,tmp_path/'wrong.npy',(24,6))
    assert not (tmp_path/'wrong.npy').exists()
    meta=_normalize(tmp_path,tmp_path/'native.npy',(23,6))
    assert (meta['inputs'],meta['outputs'])==(23,6)


def test_metadata_modes_and_one_shot_descriptor_latch_have_no_kernel_races(tmp_path):
    source=tmp_path/'kernels.tern'
    source.write_text('''import actor_common_program as P
let p=args()[0]
let parsed=zeros("int64",[108])
parsed[20]=3
for i in 0..48 { parsed[23+i]=100+i }
parsed[103]=0;parsed[104]=-1;parsed[105]=-1;parsed[107]=7
let descriptor=zeros("int64",[19])
descriptor[0]=1;descriptor[1]=1;descriptor[18]=2
let meta=zeros("int64",[56])
let command=zeros("int64",[9])
let ticket=zeros("int64",[33])
ticket[25]=1
let scope=tensor([1,1,0,2,7],"int64")
let pending=zeros("int64",[11])
let result=tensor([8,1,512,0,130],"int64")
for i in 0..5 { ticket[26+i]=result[i] }
gpu_batch_begin()
launch(P.metadata,1,parsed,descriptor,meta,96)
launch(P.mode,1,command,1,tensor([130],"int64"))
launch(P.latch,1,ticket,scope,pending)
gpu_batch_end()
ticket[25]=0
scope[0]=0
gpu_batch_begin()
launch(P.latch,1,ticket,scope,pending)
launch(P.clear_pending,1,tensor([0],"int64"),pending)
gpu_batch_end()
save_tensor(p+"/metadata.npy",meta)
save_tensor(p+"/command.npy",command)
save_tensor(p+"/pending.npy",pending)
gpu_batch_begin()
launch(P.clear_pending,1,tensor([2],"int64"),pending)
gpu_batch_end()
save_tensor(p+"/cleared.npy",pending)
''')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
                        capture_output=True,text=True,timeout=10)
    assert proc.returncode==0,proc.stdout+proc.stderr
    meta=np.load(tmp_path/'metadata.npy')
    assert meta[:5].tolist()==[0,-1,-1,7,3] and meta[53:].tolist()==[1,1,2]
    assert meta[5:53].tolist()==list(range(100,148))
    assert np.load(tmp_path/'command.npy').tolist()==[1,130]+[0]*7
    pending=np.load(tmp_path/'pending.npy')
    assert pending.tolist()==[1,8,1,512,0,130,1,1,0,2,7]
    cleared=pending.copy();cleared[0]=0
    np.testing.assert_array_equal(np.load(tmp_path/'cleared.npy'),cleared)
