"""Free compiled actor execution after internal transformer refinement loops."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from .thinking_actor import Thinking
from . import joint_actor_eval as E,region
from .actor_mid import Skill


def evaluate(checkpoint,out,count=64):
    checkpoint=Path(checkpoint);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    trained=json.loads((checkpoint.parent/'training.json').read_text())
    with np.load(checkpoint) as p:tr=Thinking(trained['seed'],batch=1,normalize=True,
        iterations=trained['iterations'],params={n:p[n] for n in p.files})
    before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    data=Path('build/actor-graph-curriculum-v2');meta=json.loads((data/'manifest.json').read_text())
    nets=region.Nets(data/'actors',94);nets.control.fast=nets.permission.fast=True;skill=Skill(data)
    summaries=[];rows=[];traces=[];original=tr.forward_call
    def traced(*args,**kw):
        f=original(*args,**kw)
        traces.append([hashlib.sha256(step['x'].tobytes()).hexdigest() for step in f.get('inner_tape',[f])])
        return f
    tr.forward_call=traced
    with sparse_integer_matmuls() as ops,(out/'episodes.jsonl').open('w') as stream:
        for interval in (1,2):
            for length,cases in meta['test_tasks'].items():
                start=time.perf_counter();group=[]
                for i,case in enumerate(cases[:count]):
                    traces.clear()
                    row=E.run(tr,nets,skill,case,923000+int(length)*1000+i,interval)
                    row.update(seed=trained['seed'],index=i,iterations=tr.iterations,
                               refinement_hashes=list(traces))
                    assert len(traces)==row['state_preservation_checks']
                    assert all(len(h)==tr.iterations for h in traces)
                    rows.append(row);group.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                summary=dict(iterations=tr.iterations,interval=interval,calls=int(length),examples=len(group),
                    complete=sum(r['complete_chain'] for r in group),
                    correct_requests=sum(r['correct_ordered_requests'] for r in group),
                    seconds=time.perf_counter()-start)
                summaries.append(summary);print(json.dumps(summary),flush=True)
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
        report=dict(summary=summaries,checkpoint_sha256=before,checkpoint_unchanged=True,
            integer_operations=dict(ops),state_preservation_checks=sum(r['state_preservation_checks'] for r in rows),
            block_iterations=sum(len(h) for r in rows for h in r['refinement_hashes']),
            cross_owner_visible_rows=sum(r['cross_owner_visible_rows'] for r in rows))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=64)
    a=p.parse_args();evaluate(a.checkpoint,a.out,a.count)
