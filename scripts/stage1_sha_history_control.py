"""CPU controller/composition/accounting replay around the five-SHA graph proof."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from ternary.paths import ROOT
from tfs.actor_registry import catalog
from tfs.native import file_sha256
from tfs.native_history import validate_teacher_history
from tfs.native_trace import Description,Trace
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts


def verify(package,gold,out):
    assert os.environ.get('TERN_NO_GPU')=='1'
    package,gold,out=map(Path,(package,gold,out));assert not out.exists()
    m=json.loads((package/'session/manifest.json').read_text());proof=json.loads((gold/'report.json').read_text())
    assert proof['status']=='passed' and proof['session_manifest_sha256']==file_sha256(package/'session/manifest.json')
    for name in ('events','fields'):assert file_sha256(gold/(name+'.npy'))==proof[name+'_sha256']
    meta=json.loads((Path(m['source_checkpoint'])/'tools.json').read_text());lite=layouts(meta)
    d=Description(lite,catalog(),available=m['available'],blocked_ranges=m['additional_restricted_namespaces'],
                  fs_profile=package/'session/canonical_fs',max_calls=32,history=8192)
    trace=Trace(d,max_tokens=proof['positions']);trace.feed(0,channel='prompt')
    for call in proof['calls']:trace.put(lite.get('sha').lay.call(bytes.fromhex(call['payload_hex'])),trained=True)
    trace.finish();events=np.load(gold/'events.npy');np.testing.assert_array_equal(trace.ids,events[:,0])
    np.testing.assert_array_equal([r['role'] for r in trace.rows],events[:,1])
    counts=validate_teacher_history(trace,package/'session')
    parent=Path(json.loads((package/'history_extension.json').read_text())['parent_package'])
    try:validate_teacher_history(trace,parent/'session')
    except ValueError as error:parent_rejection=str(error)
    else:raise AssertionError('original1024 package unexpectedly accepted five-SHA history')
    v=Verifier(package/'session',file_sha256(package/'session/manifest.json'),calls=package/'calls',
               calls_identity=file_sha256(package/'calls/manifest.json'),max_work_bytes=128*1024**2)
    widths=np.array(m['core_widths']);offsets=np.r_[0,np.cumsum(widths)];sha=m['components'].index('sha');T=len(events);V=m['vocabulary'];C=len(widths)
    fields=np.zeros((T,int(sum(widths))),np.int64);actual_fields=np.load(gold/'fields.npy')
    for i,row in enumerate(trace.rows):
        if row['eligible'][sha]:fields[i,offsets[sha]:offsets[sha+1]]=actual_fields[i,:widths[sha]]
    targets=sorted(set(events[events[:,1]==0,0].tolist()));selected=[0,1,*range(V+2,V+2+C+1),*[2+t for t in targets]]
    composed=v.graph('composition.npy').evaluate(fields,output_indices=selected)
    expected=events[:,2];np.testing.assert_array_equal(composed[:,0],(expected>=0).astype(np.int64))
    np.testing.assert_array_equal(composed[expected>=0,1],expected[expected>=0])
    assert not np.any(composed[:,2+C+1:]),'MODEL SHA target denied'
    commit_inputs=[];commit_expected=[]
    for row,ctrl in zip(trace.rows,composed):
        commit_inputs.append([*row['before'],row['update'],row['selected'],*row['event'],ctrl[0],ctrl[2+C]])
        commit_expected.append([*row['after'],*row['event'],row['update']])
    committed=v.graph('commit.npy').evaluate(commit_inputs);np.testing.assert_array_equal(committed,commit_expected)
    frontend_cells=0
    for cap,rows in trace.front_rows.items():
        actual=v.graph(v.fronts[cap]).evaluate(rows);np.testing.assert_array_equal(actual,trace.front_expected[cap])
        frontend_cells+=actual.size
    accounting=v.verify_calls(trace)
    report=dict(status='passed',TERN_NO_GPU='1',native_metal_executed=False,model_executed=False,
        session_manifest_sha256=file_sha256(package/'session/manifest.json'),sha_gold_proof_sha256=file_sha256(gold/'report.json'),
        **counts,**accounting,composition_cells_checked=composed.size,commit_cells_checked=committed.size,frontend_cells_checked=frontend_cells,
        actual_calls=len(trace.calls),actual_positions=T,requested_model_tokens=int(sum(trace.mask)),original_package_rejection=parent_rejection,
        scope='Exact router includes all sibling observer clocks; actual SHA output fields drive unchanged composition/deny/commit/frontends/Calls. Passive observer numeric outputs are not separately replayed; their graph payloads are unchanged and cache layouts validated. No model accuracy claim.',
        source_sha256={p:file_sha256(ROOT/p) for p in ['scripts/stage1_sha_history_control.py','tfs/native_history.py','tfs/native_trace.py','tfs/native_trace_verify.py']})
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package');p.add_argument('gold');p.add_argument('output');a=p.parse_args();verify(a.package,a.gold,a.output)
