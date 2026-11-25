"""CPU-only actual-artifact five-SHA execution with independent hashlib oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from ternary.paths import ROOT
from tfs.native import file_sha256
from tfs.native_cpu_stream import Stream
from tfs.session2 import layouts,verify_bundle
from tfs.workflow_coverage import sha_history_requirement


def verify(package,out):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('requires TERN_NO_GPU=1')
    package,out=Path(package),Path(out)
    if out.exists():raise ValueError('fresh gold output required')
    out.mkdir(parents=True)
    m=verify_bundle(package/'session',file_sha256(package/'session/manifest.json'))
    meta=json.loads((Path(m['source_checkpoint'])/'tools.json').read_text());lay=layouts(meta).get('sha').lay
    # Five distinct bounded messages, 0..4 bytes: 4271 actual private positions.
    payloads=[b'',b'a',b'ab',b'abc',b'abcd'];positions=sha_history_requirement([len(x) for x in payloads])
    graph=package/'session/components/sha.npy';identity=m['artifacts']['components/sha.npy']
    runtime=Stream(graph,identity,m['code_bits'],[1],out/'cpu',positions)
    rows=[];fields=[];tokens=[];calls=[];started=time.monotonic()
    def feed(token,role):
        forced=runtime.feed(token);fields.append(runtime.outputs());tokens.append(token);rows.append([token,role,forced]);return forced
    assert feed(0,0)==-1
    for index,payload in enumerate(payloads):
        start=len(tokens);next_token=-1
        for token in lay.call(payload):
            assert next_token==-1;next_token=feed(token,0)
        emitted=[]
        while next_token>=0:
            emitted.append(next_token);next_token=feed(next_token,1)
        assert emitted[-1]==lay.DONE
        at=emitted.index(lay.ANS);actual=bytes(lay.byte(t) for t in emitted[at+1:at+33])
        assert actual==hashlib.sha256(payload).digest(),index
        assert len(emitted)==850
        calls.append(dict(index=index,payload_hex=payload.hex(),start=start,end=len(tokens),forced=len(emitted),digest=actual.hex()))
        print(f'CPU SHA {index+1}/5 passed; private_positions={len(tokens)}',flush=True)
    assert len(tokens)==positions and positions>1024
    np.save(out/'events.npy',np.array(rows,np.int64))
    np.save(out/'fields.npy',np.array(fields,np.int64))
    report=dict(status='passed',backend='existing CPU tool_nets.c over converted exact normalized SHA artifact',TERN_NO_GPU='1',
        native_metal_executed=False,model_executed=False,positions=positions,forced_positions=sum(x['forced'] for x in calls),
        allocated_cpu_positions=positions,artifact_capacity=int(np.load(graph,mmap_mode='r')[8]),
        calls=calls,seconds=time.monotonic()-started,session_manifest_sha256=file_sha256(package/'session/manifest.json'),
        sha_artifact_sha256=identity,events_sha256=file_sha256(out/'events.npy'),fields_sha256=file_sha256(out/'fields.npy'),cpu_library_sha256=runtime.library_sha256,
        scope='Five real compiled SHA graph calls and independent digest oracle; not full Session2/model-selected workflow replay. Native descriptor parity and observer capacity checked separately.',
        source_sha256={p:file_sha256(ROOT/p) for p in ['scripts/stage1_sha_history_gold.py','tfs/native_cpu_stream.py','space/web/tool_nets.c','space/web/toolnets.py']})
    runtime.close();(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package');p.add_argument('output');a=p.parse_args()
    print(json.dumps(verify(a.package,a.output),indent=2))
