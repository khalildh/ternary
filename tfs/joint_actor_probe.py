"""Training-source development diagnostics for the single recurrent block."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from . import joint_actor_block as J


def probe(checkpoint,out,count=32,normalize=False):
    with np.load(checkpoint) as p:tr=J.Joint(batch=4,normalize=normalize,params={n:p[n] for n in p.files})
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    rng=np.random.default_rng(842040);correct=np.zeros((2,9),np.int64);total=correct.copy()
    frames={};examples=[];carry_norms=[[],[]];frame_types={}
    with sparse_integer_matmuls():
        for b in range(count):
            memory,state,values,books,modes,targets=J.batch(rng,cases,4)
            for r in range(2):
                carried=J.carry(state,normalize)
                carry_norms[r].extend(math.isqrt(sum(int(v)*int(v) for v in row)) for row in carried)
                f=tr.forward_call(memory,state,values[r],books,modes)
                got=f['logits'].reshape(4,J.T,J.V)[:,J.NAMES:].argmax(-1)
                want=targets[r,:,J.NAMES:];active=want>=0
                correct[r]+=((got==want)&active).sum(axis=0);total[r]+=active.sum(axis=0)
                for i in range(4):
                    if not active[i,1:].any():continue
                    key=f"{'child' if modes[i] else 'root'}_step{r+1}"
                    group=frames.setdefault(key,dict(examples=0,correct=0));group['examples']+=1
                    ok=bool(np.all((got[i,1:]==want[i,1:])|~active[i,1:]));group['correct']+=ok
                    kind=('child' if modes[i] else 'root_finish' if want[i,1]==J.D.PUBLISH else 'root_request')
                    subgroup=frame_types.setdefault(f'{kind}_step{r+1}',dict(examples=0,correct=0))
                    subgroup['examples']+=1;subgroup['correct']+=ok
                    if len(examples)<12 and not ok:
                        examples.append(dict(kind=key,expected=want[i].tolist(),predicted=got[i].tolist()))
                state=f['x'].reshape(4,J.T,J.DIM)[:,J.NAMES].copy()
    report=dict(slot_correct=correct.tolist(),slot_total=total.tolist(),frames=frames,failures=examples,
        frame_types=frame_types,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),normalize=normalize,
        carry_l2_q16=[dict(min=min(v),max=max(v),mean=sum(v)/len(v)) for v in carry_norms])
    Path(out).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--normalize',action='store_true')
    a=p.parse_args();probe(a.checkpoint,a.out,normalize=a.normalize)
