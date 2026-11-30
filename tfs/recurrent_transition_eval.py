"""Evaluate learned internal halting without executing tentative requests."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from . import recurrent_actor_model as M, recurrent_actor_data as A
from . import joint_actor_block as J, joint_actor_eval as E, region
from .actor_mid import Skill


class Predictor:
    def __init__(self, depth=4, adaptive=True):
        self.depth=depth; self.adaptive=adaptive; self.trace=[]

    def __call__(self, model, memory, state, value, book, mode):
        attempts=[]
        for depth in (range(1,self.depth+1) if self.adaptive else (self.depth,)):
            f=model.forward_call(memory[None],state,np.array([value]),
                np.array([book]),np.array([mode]),depth=depth)
            logits=f['logits'].reshape(1,M.T,J.V)[0]
            ready=bool(logits[M.GATE,M.READY]>logits[M.GATE,M.THINK])
            attempts.append(dict(depth=depth,ready=ready,
                margin=int(logits[M.GATE,M.READY]-logits[M.GATE,M.THINK])))
            if ready or not self.adaptive:
                self.trace.append(dict(mode=mode,committed=True,attempts=attempts))
                return (int(logits[J.NAMES].argmax())-J.NODE,
                    logits[J.NAMES+1:J.T].argmax(-1),
                    f['x'].reshape(1,M.T,J.DIM)[:,J.NAMES].copy())
        self.trace.append(dict(mode=mode,committed=False,attempts=attempts))
        raise ValueError('learned gate did not commit within the internal depth budget')


def evaluate(checkpoint,out,count=16,depth=4,adaptive=True,references=1,history=True):
    checkpoint=Path(checkpoint);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    with np.load(checkpoint) as p:params={n:p[n] for n in p.files}
    model=M.RecurrentActor({},batch=1,params=params,history=history)
    data=Path('build/actor-graph-curriculum-v2')
    meta=json.loads((data/'manifest.json').read_text())
    nets=region.Nets(data/'actors',94);nets.control.fast=nets.permission.fast=True
    skill=Skill(data);summaries=[];checks=0;leaks=0;actual_blocks=0
    before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    def encoder(case,seed):
        memory,starts,_=A.encode(case,seed,references)
        return memory,starts
    with sparse_integer_matmuls() as ops,(out/'episodes.jsonl').open('w') as stream:
        for interval in (1,2):
            for length,cases in meta['test_tasks'].items():
                if int(length)*references+1>J.NAMES:continue
                rows=[];start=time.perf_counter()
                for i,case in enumerate(cases[:count]):
                    predictor=Predictor(depth,adaptive)
                    row=E.run(model,nets,skill,case,923000+int(length)*1000+i,
                        interval,predictor=predictor,encoder=encoder)
                    row.update(index=i,thinking=predictor.trace)
                    checks+=row['state_preservation_checks'];leaks+=row['cross_owner_visible_rows']
                    actual_blocks+=sum(a['depth']+2 for t in predictor.trace for a in t['attempts'])
                    rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                summary=dict(interval=interval,calls=int(length),examples=len(rows),
                    complete=sum(r['complete_chain'] for r in rows),
                    correct_requests=sum(r['correct_ordered_requests'] for r in rows),
                    seconds=time.perf_counter()-start)
                summaries.append(summary);print(json.dumps(summary),flush=True)
        report=dict(summary=summaries,checkpoint_sha256=before,depth=depth,
            adaptive=adaptive,references=references,history=history,
            state_preservation_checks=checks,cross_owner_visible_rows=leaks,
            executed_blocks_including_recomputed_prefixes=actual_blocks,
            integer_operations=dict(ops))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--count',type=int,default=16);p.add_argument('--depth',type=int,default=4)
    p.add_argument('--references',type=int,default=1)
    p.add_argument('--fixed',action='store_true');p.add_argument('--no-history',action='store_true')
    a=p.parse_args();evaluate(a.checkpoint,a.out,a.count,a.depth,not a.fixed,a.references,not a.no_history)
