"""CPU-only orchestration fixture: no native executable or model is launched."""
import json
from pathlib import Path
import sys
import numpy as np
from experiments.tryte_hnet import run_mixed_block as runner


def test_mixed_resume_accounting_and_incomplete_probe(tmp_path,monkeypatch):
    data=tmp_path/'data';data.mkdir();initial=tmp_path/'initial';initial.mkdir()
    offsets=np.array([i*9+j for i in range(40) for j in (0,5)]+[360])
    docs=np.array([[2*i,2*i+2,9*i,9*i+9] for i in range(40)])
    labels=np.tile([-1]*5+[97,98,99,100],40)
    for name,values in [('labels',labels),('byte_flags',np.tile([0]*5+[1]*4,40)),
                        ('legacy_offsets',offsets),('documents',docs)]:np.save(data/(name+'.npy'),values)
    np.save(initial/'unigram_counts.npy',np.ones(729,np.int64))
    plan=dict(input_sha256={},phase='mixed',replay_period=2,initial=str(initial),offset=640,updates=64,
        base=str(tmp_path/'base'),package=str(tmp_path/'package'),language=str(data),language_valid=str(data),
        mixed=str(data),mixed_valid=str(data),unigram_initial=str(initial/'unigram_counts.npy'),
        transition_gate=False,mode='learned',workflow_offset=34,workflow_budget=96)
    plan_path=tmp_path/'plan.json';plan_path.write_text(json.dumps(plan));out=tmp_path/'run'
    calls=[]
    def fake_native(command,directory,**kwargs):
        # Inspect intended argv only; do not create subprocesses or native state.
        binary=Path(command[2]).name;args=command[3:];destination=Path(args[2]);destination.mkdir()
        calls.append((binary,args,kwargs))
        if 'workflow' in binary:return 124  # incomplete generation must not be scored as a failure/success
        if 'adapt' in binary:
            count=int(args[4]);begin=int(args[8]);rows=np.zeros((count,19))
            for j in range(count):
                iteration=begin+j;replay=int(iteration%2==0);chosen=(iteration//2)%40
                rows[j,[0,1,2,3,4,7,8,9,16,17]]=[chosen,2*chosen,2*chosen+2,5,4,.01,2,4,iteration,replay]
            np.save(destination/'documents.npy',rows)
        else:
            rows=np.zeros((8,13))
            for j in range(8):rows[j,[0,1,2,3,4,5,7,8,9,10,11,12]]=[32+j,2*(32+j),2*(32+j)+2,5,4,8,.01,2,4,0,1,0]
            np.save(destination/'documents.npy',rows)
        return 0
    monkeypatch.setattr(runner,'run',fake_native)
    monkeypatch.setattr(runner,'workflow_metrics',lambda *a:(_ for _ in ()).throw(AssertionError('Incomplete probe must not be scored')))
    monkeypatch.setattr(sys,'argv',['run_mixed_block',str(plan_path),str(out),'--lease','cpu-fixture','--seconds','600'])
    runner.main()
    summary=json.loads((out/'summary.json').read_text())
    assert summary['next_iteration']==704 and summary['scheduled_windows']==summary['applied_updates']==64
    assert summary['source_counts']=={name:dict(scheduled_windows=32,applied_updates=32,supervised_bytes=128,supervised_symbols=128) for name in ('skills','language')}
    assert summary['workflow_before']['quality_score'] is None and summary['workflow_after']['quality_score'] is None
    assert summary['status']=='completed_requested_updates'
    assert np.load(out/'outer-00704/unigram_counts.npy').sum()==729+256
    assert np.load(out/'outer-00704/language_unigram_counts.npy').sum()==729+128
    np.testing.assert_array_equal(np.load(out/'training_rows.npy')[:,16],np.arange(640,704))
    assert all(item[2]['rss_mib']==4096 and item[2]['lease']=='cpu-fixture' for item in calls)
