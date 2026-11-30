"""Teacher-external-input development probe for internal refinement."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from . import joint_actor_block as J
from .thinking_actor import Thinking


def probe(checkpoint,out,iterations,count=32):
    with np.load(checkpoint) as p:tr=Thinking(0,batch=4,normalize=True,iterations=iterations,
        params={n:p[n] for n in p.files})
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    rng=np.random.default_rng(842040);frames={};pc=[dict(correct=0,examples=0) for _ in range(2)]
    with sparse_integer_matmuls() as ops:
        for _ in range(count):
            memory,state,values,books,modes,targets=J.batch(rng,cases,4)
            for step in range(2):
                f=tr.forward_call(memory,state,values[step],books,modes)
                got=f['logits'].reshape(4,J.T,J.V)[:,J.NAMES:].argmax(-1)
                want=targets[step,:,J.NAMES:];active=want>=0
                pc[step]['examples']+=int(active[:,0].sum())
                pc[step]['correct']+=int(((got[:,0]==want[:,0])&active[:,0]).sum())
                for i in range(4):
                    if not active[i,1:].any():continue
                    kind='child' if modes[i] else 'root_finish' if want[i,1]==J.D.PUBLISH else 'root_request'
                    group=frames.setdefault(f'{kind}_step{step+1}',dict(correct=0,examples=0))
                    group['examples']+=1
                    group['correct']+=int(np.all((got[i,1:]==want[i,1:])|~active[i,1:]))
                state=f['x'].reshape(4,J.T,J.DIM)[:,J.NAMES].copy()
        result=dict(iterations=iterations,frames=frames,pc=pc,integer_operations=dict(ops),
            checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest())
    Path(out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--iterations',required=True,type=int)
    a=p.parse_args();probe(a.checkpoint,a.out,a.iterations)
