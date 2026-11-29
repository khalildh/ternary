"""Same-checkpoint internal recurrence with periodic discrete prediction feedback."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from triadic.step_loops import GraphTrainer, integer_matmuls, structured_batch, state_hash, H


class HybridTrainer(GraphTrainer):
    """Inference-only discrete state projection INSIDE one recurrent forward.

    The readout is scored before projection. On a reset boundary, only the query
    row is replaced with E[argmax(logits)]; graph memory remains unchanged.
    This is an explicit integer argmax/embedding operation, not a new learned
    weight-only circuit, and no gradient through argmax is claimed.
    """
    reset_interval = 0

    def _ffn_forward(self,L,l,x):
        state = super()._ffn_forward(L,l,x)
        if self.reset_interval and (l+1)%self.reset_interval==0 and l+1<self.iterations:
            prediction = self.heads[-1]['logits'].argmax(-1)
            reset = H.embed(self.W8('E'),self.e('E'),prediction)
            state = np.where(self.query_mask,reset,state)
        return state

    def train_trace(self,*args,**kwargs):
        if self.reset_interval:raise ValueError('discrete reset is inference-only')
        return super().train_trace(*args,**kwargs)


def internal_predictions(tr,tok,targets,anchor,*,interval):
    old_k,old_trace,old_reset=tr.iterations,tr.trace,tr.reset_interval
    if interval<0 or len(targets)<1:raise ValueError('invalid interval/depth')
    try:
        tr.iterations=len(targets);tr.trace=False;tr.reset_interval=interval
        f=tr.forward_trace(tok,targets,anchor)
        return np.stack([h['logits'].reshape(tr.cfg.B,tr.cfg.T,tr.cfg.V)[:,-1].argmax(-1)
                         for h in f['heads']])
    finally:
        tr.iterations,tr.trace,tr.reset_interval=old_k,old_trace,old_reset


def hybrid_predictions(tr, tok, targets, anchor, *, interval):
    """Keep internal state within each chunk; reset only from its own prediction.

    interval=0 runs the whole trajectory internally. Residual scale remains the
    trained scale even for short final chunks. Labels are readouts only, never
    used to select a reset node. This is inference without parameter updates.
    """
    if interval < 0: raise ValueError('interval must be nonnegative')
    depth = len(targets)
    if depth < 1: raise ValueError('positive depth required')
    old_k, old_trace = tr.iterations, tr.trace
    current = tok.copy()
    predictions = []
    try:
        tr.trace = False
        for begin in range(0, depth, interval or depth):
            end = min(depth, begin + (interval or depth))
            tr.iterations = end-begin
            f = tr.forward_trace(current, targets[begin:end], anchor)
            for h in f['heads']:
                pred = h['logits'].reshape(tr.cfg.B,tr.cfg.T,tr.cfg.V)[:,-1].argmax(-1)
                predictions.append(pred)
            # The only information carried across chunks is the model's own node.
            current.reshape(tr.cfg.B,tr.cfg.T)[:,-1] = predictions[-1]
        return np.stack(predictions)
    finally:
        tr.iterations, tr.trace = old_k, old_trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--depth',type=int,default=50)
    p.add_argument('--batches',type=int,default=64)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--intervals',type=int,nargs='+',default=[0,1,2,4,8])
    p.add_argument('--execution',choices=['internal','chunked'],default='internal')
    p.add_argument('--pattern',choices=['block-trace','onehop-trace'],default='block-trace')
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    rng=np.random.default_rng(913572)
    batches=[structured_batch(rng,iterations=a.depth) for _ in range(a.batches)]
    h=hashlib.sha256()
    for x,y,z,g,s in batches:h.update(x.astype('<i8').tobytes())
    rows=[]
    with integer_matmuls():
        for path in sorted(a.checkpoints.glob(a.pattern+'-s*.npz')):
            with np.load(path) as f:params={n:f[n].copy() for n in f.files}
            seed=int(path.stem.rsplit('s',1)[1])
            if seed not in a.seeds:continue
            tr=HybridTrainer(seed,iterations=1 if a.pattern=='onehop-trace' else 4,params=params,trace=False)
            before=state_hash(tr)
            for interval in a.intervals:
                correct=np.zeros(a.depth,np.int64);whole=0;first_fail={}
                started=time.perf_counter()
                for x,y,z,g,s in batches:
                    fn=internal_predictions if a.execution=='internal' else hybrid_predictions
                    pred=fn(tr,x,y,z,interval=interval)
                    expected=y.reshape(a.depth,8,17)[:,:,-1]
                    right=pred==expected
                    correct+=right.sum(axis=1);whole+=int(right.all(axis=0).sum())
                    for j in range(8):
                        failures=np.flatnonzero(~right[:,j])
                        if len(failures):
                            key=str(int(failures[0])+1);first_fail[key]=first_fail.get(key,0)+1
                assert state_hash(tr)==before,'inference changed checkpoint'
                row=dict(seed=seed,reset_interval=interval,depth=a.depth,examples=8*a.batches,
                         final_correct=int(correct[-1]),all_steps_correct=whole,
                         per_step_correct=correct.tolist(),first_failure=first_fail,
                         alpha_q16=tr.alpha,seconds=time.perf_counter()-started,
                         checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k not in ('per_step_correct','first_failure')}),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(graph_nodes=16,graph_structure='single directed cycle',
        evaluation_seed=913572,input_sha256=h.hexdigest(),arithmetic='integer CPU',
        execution=a.execution,checkpoint_pattern=a.pattern,
        protocol='same checkpoints; fixed trained alpha; no retraining; predicted resets only',
        results=rows),indent=2)+'\n')


if __name__=='__main__':main()
