"""Offline actual HTTP circuit/page replay; no network or provider admission claim."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import time
import numpy as np
from ternary.paths import ROOT
from tfs import fetch2
from tfs.fetch2_fuzz import run_call
from tfs.native import export_net,file_sha256
from tfs.native_cpu_stream import Stream


def verify(fixture,out,*,native_parity=False):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU proof requires TERN_NO_GPU=1')
    fixture,out=Path(fixture),Path(out);out.mkdir(parents=True,exist_ok=False)
    layout=fetch2.Layout(124,70,[('ok',1)])
    net=fetch2.Fetch2Net(fixture/'source',layout,186)
    payload=bytes(np.load(fixture/'payload.npy').astype(np.uint8))
    tokens,tapes,forced=run_call(layout,'http://fixture.test',[(list(payload),fetch2.EOF)],allow=net.allow)
    assert len(tapes)==1 and len(tapes[0][1])==len(payload)+1
    meta=export_net(net,out/'engine.npy',capacity=len(tokens),virtual_capacity=66)
    projected=np.load(fixture/'projected.npy');maps=np.load(fixture/'maps.npy')
    assert len(projected)==len(payload)+2
    expected=[-1 if t is None else t for t in forced]
    with_page=Stream(out/'engine.npy',meta['sha256'],net.nb,[],out/'cpu',len(tokens),virtual_pages=True,all_outputs=True)
    without=Stream(out/'engine.npy',meta['sha256'],net.nb,[],out/'cpu',len(tokens),virtual_pages=True)
    actual=[];absent=[];fields=[];started=time.monotonic()
    for position,token in enumerate(tokens):
        if position==tapes[0][0]:
            for row,values in enumerate(projected):
                for mapping in maps:
                    desc=mapping.copy();desc[1]=row;desc[4]=int(row==0)
                    with_page.page_commit(desc,values)
        actual.append(with_page.feed(token));fields.append(with_page.outputs());absent.append(without.feed(token))
    np.testing.assert_array_equal(actual,expected)
    assert tokens[-1]==layout.f.DONE
    assert not np.any(without.page_counts())
    assert actual[tapes[0][0]:]!=absent[tapes[0][0]:],'missing-page negative control must differ'
    np.save(out/'trace.npy',np.column_stack([tokens,expected,actual,absent]))
    if native_parity:
        commits=[];values=[]
        for row,projection in enumerate(projected):
            for mapping in maps:
                desc=mapping.copy();desc[1]=row;desc[4]=int(row==0)
                commits.append([tapes[0][0],*desc]);values.append(projection)
        np.save(out/'inputs.npy',np.array(tokens,np.int64)[:,None])
        np.save(out/'commits.npy',np.array(commits,np.int64));np.save(out/'values.npy',np.array(values,np.int64))
        run=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/native_page_history_probe.tern'),str(out/'engine.npy'),
            *[str(out/(name+'.npy')) for name in ('inputs','commits','values','native_outputs','native_counts')]],cwd=ROOT,
            env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')},capture_output=True,text=True,timeout=180)
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
        np.testing.assert_array_equal(fields,np.load(out/'native_outputs.npy'))
        np.testing.assert_array_equal(with_page.page_counts(),np.load(out/'native_counts.npy')[-1])
    report=dict(passed=True,network_executed=False,gpu_executed=False,model_executed=False,
        fixture=str(fixture),positions=len(tokens),injection_position=tapes[0][0],virtual_rows=len(projected),
        page_counts=with_page.page_counts().tolist(),forced_positions=sum(t>=0 for t in actual),
        external_token_artifact=True,private_missing_page_control_differs=True,native_cpu_interpreter_parity=native_parity,
        fixture_sha256={p:file_sha256(fixture/p) for p in ('engine.npy','projector.npy','maps.npy','projected.npy','payload.npy')},
        engine_sha256=meta['sha256'],trace_sha256=file_sha256(out/'trace.npy'),cpu_library_sha256=with_page.library_sha256,
        source_sha256={p:file_sha256(ROOT/p) for p in ('scripts/stage1_verify_cpu_http_pages.py','tfs/native_cpu_stream.py','space/web/tool_nets.c','tests/native_page_history_probe.tern')},
        seconds=time.monotonic()-started,
        scope='Exact normalized HTTP graph with actual compiled-projector K/V pages vs independent HTTP protocol; no Session2/router/Calls/provider ingress certification')
    with_page.close();without.close();(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fixture');p.add_argument('out');p.add_argument('--native-parity',action='store_true');a=p.parse_args()
    print(json.dumps(verify(a.fixture,a.out,native_parity=a.native_parity),indent=2))
