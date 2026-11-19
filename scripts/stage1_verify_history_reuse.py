"""Compare reusable capacity preflight with pinned prior one-shot gold results."""
import argparse
import json
import os
from pathlib import Path
import time
from tfs.native import file_sha256
from tfs.native_history import TeacherHistoryValidator
from tfs.workflow_curriculum import context
from scripts.stage1_verify_workflow_candidates import trace_record


def verify(data,out):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU proof requires TERN_NO_GPU=1')
    data,out=Path(data),Path(out)
    if out.exists():raise ValueError('fresh evidence path required')
    meta=json.loads((data/'manifest.json').read_text());records=json.loads((data/'cases.json').read_text())
    assert file_sha256(data/'cases.json')==meta['cases_sha256']
    factory,_=context(meta['checkpoint'],meta['package'])
    bundle=Path(meta['package'])/'session';identity=file_sha256(bundle/'manifest.json')
    started=time.monotonic();validator=TeacherHistoryValidator(bundle,identity)
    initialization=time.monotonic()-started;started=time.monotonic()
    # Long SHA first, short cases afterward, repeated endpoints: private counts
    # must reset even when the previous case's observers consumed thousands.
    order=[len(records)-1,*range(len(records)),0];results=[]
    for index in order:
        trace=trace_record(records[index],factory.d);got=validator(trace)
        assert got==records[index]['private_history'],index
        results.append(dict(index=index,positions=len(trace.ids),passed=True))
        got['component_capacities']['sha']=-1 # returned metadata must not mutate validator
    report=dict(passed=True,cases=len(records),replays=len(order),results=results,
        source_cases_sha256=file_sha256(data/'cases.json'),session_manifest_sha256=identity,
        initialization_seconds=initialization,replay_seconds=time.monotonic()-started,
        source_sha256={name:file_sha256(Path(__file__).resolve().parents[1]/name) for name in
                       ('tfs/native_history.py','scripts/stage1_verify_history_reuse.py')},
        counters_reset=True,returned_metadata_private=True,gpu_executed=False,model_executed=False,
        scope='Exact reusable-router preflight equals prior one-shot pinned per-component/capacity results; not a second component-output proof')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data');p.add_argument('out');a=p.parse_args()
    print(json.dumps(verify(a.data,a.out),indent=2))
