"""CPU exact-artifact verification of immutable reference workflow candidates.

Writes a separate evidence report; never edits candidate data or promotes model
accuracy. Source requests and supplied forced histories must both match the
independent protocol trace before the serialized package is checked.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from tfs.actor_registry import catalog
from tfs.native import file_sha256
from tfs.native_trace import Description,Trace
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts,verify_bundle


def trace_record(record,description):
    prompt=record['prompt'];teacher=record['teacher'];mask=record['teacher_mask']
    if not prompt or prompt[0]!=0 or len(teacher)!=len(mask) or not set(mask)<={0,1}:
        raise ValueError('candidate prompt/mask contract differs')
    trace=Trace(description,max_tokens=len(prompt)+len(teacher))
    trace.feed(0,channel='prompt')
    trace.put(prompt[1:],role=3,outer=0,channel='prompt')
    for token,trained in zip(teacher,mask):
        if not trained and trace.nxt is None:raise ValueError('zero-loss candidate token lacks forced provenance')
        channel='answer' if len(trace.calls)==len(record['native_program']) and trace.owner<0 and trace.nxt is None else 'invocation'
        trace.feed(token,role=0 if trained else 1,trained=bool(trained),channel=channel)
    trace.finish()
    if len(trace.calls)!=len(record['native_program']):raise ValueError('candidate call count differs')
    previous_digest=None
    for actual,expected in zip(trace.calls,record['native_program']):
        if (actual['capability'],actual['operation'],actual['status'])!=(expected['capability'],expected['operation'],1):
            raise ValueError('candidate logical call/result differs')
        if actual['arguments']!=expected['request_tokens']:raise ValueError('candidate arguments differ')
        forced=[r['token'] for r in trace.rows[actual['start']:actual['terminal']+1] if r['role']==1]
        if forced!=expected['forced_results']:raise ValueError('candidate independent forced result differs')
        tool=description.tools[actual['capability']]
        if tool.kind=='sha':
            lay=tool.lay;request=actual['arguments']
            if request[0]!=lay.CALL or request[-1]!=lay.GO:raise ValueError('SHA call envelope differs')
            payload=bytes(lay.byte(t) for t in request[1:-1])
            at=forced.index(lay.ANS)
            digest=bytes(lay.byte(t) for t in forced[at+1:at+33])
            if digest!=hashlib.sha256(payload).digest():raise ValueError('compiled SHA differs from hashlib')
            if record.get('family')=='sha_chain':
                wanted=previous_digest if previous_digest is not None else bytes.fromhex(record['arguments']['payload_hex'])
                if payload!=wanted:raise ValueError('SHA chain did not consume previous digest bytes')
            previous_digest=digest
    return trace


def verify(candidates,out,*,worker=0,workers=1,indices=None):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU proof requires TERN_NO_GPU=1')
    if not 0 <= worker < workers:raise ValueError('invalid verification worker partition')
    candidates,out=Path(candidates),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((candidates/'manifest.json').read_text());source=candidates/'cases.json'
    if file_sha256(source)!=meta['cases_sha256']:raise ValueError('candidate data identity differs')
    package=Path(meta['package']);sid=file_sha256(package/'session/manifest.json')
    manifest=verify_bundle(package/'session',sid)
    tools=Path(meta['checkpoint'])/'tools.json'
    if file_sha256(tools)!=manifest['source_tools_sha256']:raise ValueError('candidate tool vocabulary differs')
    description=Description(layouts(json.loads(tools.read_text())),catalog(),
        available=manifest['available'],blocked_ranges=np.load(package/'session/blocked_ranges.npy'),
        fs_profile=package/'session/canonical_fs',max_calls=int(np.load(package/'calls/config.npy')[2]),
        history=max(meta['component_capacities'].values()))
    verifier=Verifier(package/'session',sid,calls=package/'calls',
        calls_identity=file_sha256(package/'calls/manifest.json'),max_work_bytes=128*1024**2,
        cpu_stream_work=out/'cpu_stream',telemetry=lambda stage:print(stage,flush=True))
    report=dict(version=1,source=str(candidates),source_manifest_sha256=file_sha256(candidates/'manifest.json'),
        cases_sha256=file_sha256(source),session_manifest_sha256=sid,
        calls_manifest_sha256=file_sha256(package/'calls/manifest.json'),
        binding_manifest_sha256=file_sha256(package/'binding_v2/manifest.json'),
        backend='exact normalized artifact CPU NumPy/int64 and existing tool_nets.c; no native Metal launches',
        model_selected=False,gpu_executed=False,worker=worker,workers=workers,
        source_total_cases=meta['cases'],implementation_sha256=file_sha256(Path(__file__)),
        source_sha256={p:file_sha256(Path(__file__).resolve().parents[1]/p) for p in (
            'tfs/native_trace.py','tfs/native_trace_verify.py','tfs/native_history.py',
            'tfs/native_cpu_stream.py','tfs/native_verify.py','space/web/tool_nets.c','space/web/toolnets.py')},cases=[])
    records=json.loads(source.read_text())
    expected_indices=list(range(worker,len(records),workers)) if indices is None else list(indices)
    if len(set(expected_indices))!=len(expected_indices) or any(type(i) is not int or not 0<=i<len(records) for i in expected_indices):
        raise ValueError('explicit candidate indices must be distinct in-range integers')
    if not expected_indices:raise ValueError('empty verification partition')
    report['expected_indices']=expected_indices
    for index in expected_indices:
        record=records[index]
        print(index,record['family'],record['id'],flush=True);start=time.monotonic()
        try:
            trace=trace_record(record,description);result=verifier.verify(trace)
            result.update(id=record['id'],family=record['family'],passed=True)
        except Exception as exc:
            result=dict(id=record['id'],family=record['family'],passed=False,error=repr(exc))
        result['seconds']=time.monotonic()-start;result['source_index']=index;report['cases'].append(result)
        report['compiled_verified']=all(c['passed'] for c in report['cases']) and len(report['cases'])==len(expected_indices)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('family','passed','seconds','error') if k in result}),flush=True)
        # Large exact batch scratch is per history, never retained across cases.
        for graph in verifier.loaded.values():
            graph._values_work=graph._left_work=graph._gate_work=graph._causal=None
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidates');p.add_argument('out')
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--indices',help='JSON array of explicit source indices for a separate retry proof');args=p.parse_args()
    result=verify(args.candidates,args.out,worker=args.worker,workers=args.workers,
                  indices=json.loads(Path(args.indices).read_text()) if args.indices else None)
    raise SystemExit(0 if result['compiled_verified'] else 1)
