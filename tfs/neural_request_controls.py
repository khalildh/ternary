"""Causal instruction-memory edits, scored without executing side effects."""
import argparse
import json
from pathlib import Path
import numpy as np
from tern import intref_hybrid_decode as HD
from triadic.hybrid_step_loops import HybridTrainer
from triadic.sparse_integer import sparse_integer_matmuls
from . import neural_request_head as N, actor_mid_data as D
from .actor_graph_curriculum import OPS,leaf
from .latent_actor_chains import program


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='build/neural-payload-trained-s0/step_06000')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    cfg,par=HD.load_params(a.checkpoint);rows=[];opcodes=list(OPS.values())
    with sparse_integer_matmuls():
        for seed in range(3):
            with np.load(f'build/step-loops-128/block-s{seed}.npz') as f:
                tr=HybridTrainer(seed,names=128,batch=1,params={n:f[n] for n in f.files})
            rng=np.random.default_rng(815930)
            for i in range(32):
                case=cases[int(rng.integers(len(cases)))];p=program(case,815930+i)
                node=list(p['instructions'])[int(rng.integers(case['length']))]
                value=int(rng.integers(31));book=int(rng.integers(2))
                memory=N.payload_memory(p);op,right=p['instructions'][node]
                changed=opcodes[(opcodes.index(op)+1)%len(opcodes)];newright=(right+1)%31
                for name in ('baseline','selected_payload','irrelevant_payload','terminal_opcode'):
                    fields,anchor=memory;fields=fields.copy()
                    expected=[D.ASK,*leaf(value,op,right,2),D.GO]
                    if name=='selected_payload':
                        fields[:,node]=[changed,newright]
                        expected=[D.ASK,*leaf(value,changed,newright,2),D.GO]
                    elif name=='irrelevant_payload':fields[:,(node+1)%128]=[changed,newright]
                    elif name=='terminal_opcode':
                        fields[:,node]=[D.RET,0]
                        expected=[D.PUBLISH,D.encoded(value,book),D.RET]
                    got=N.payload_generate(cfg,par,tr,(fields,anchor),node,value,book)
                    rows.append(dict(seed=seed,index=i,intervention=name,node=node,
                        original_payload=[op,right],changed_payload=[changed,newright],
                        value=value,book=book,expected=expected,generated=got,correct=got==expected))
    report=dict(summary={name:dict(examples=sum(r['intervention']==name for r in rows),
        correct=sum(r['correct'] and r['intervention']==name for r in rows))
        for name in ('baseline','selected_payload','irrelevant_payload','terminal_opcode')},rows=rows)
    Path(a.out).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':main()
