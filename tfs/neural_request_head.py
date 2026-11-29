"""Learn to read an entire instruction table and emit actor protocol tokens.

Runtime receives no selected operation/right-argument lookup. Every unforced
root token comes from the neural decoder. Dataset labels are construction only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from tern import intref_hybrid as H, intref_hybrid_decode as HD
from triadic.looped_ffn import integer_init
from . import actor_mid_data as D
from .actor_graph_curriculum import leaf
from .latent_actor_chains import program
from triadic.query_loop import query_logits

NODE = 94
V = NODE + 128


def table(p, seed):
    rows = [(node, op, D.NUM + right) for node, (op, right) in p['instructions'].items()]
    rows.append((p['stop'], D.RET, D.PAD))
    order = np.random.default_rng(seed).permutation(len(rows))
    return [D.BOS, *[token for i in order for token in (NODE+rows[i][0], *rows[i][1:])]]


def context(memory, node, value, book):
    return [*memory, D.QEND, NODE+node, D.NUM+value, D.BOOK_A+book]


def payload_memory(p):
    """Encode ALL addresses once. Runtime selection happens in neural attention."""
    fields=np.full((2,128),D.UNKNOWN,np.int64)
    for node,(op,right) in p['instructions'].items():fields[:,node]=[op,right]
    fields[:,p['stop']]=[D.RET,0]
    anchor=np.zeros((129,256),np.int64)
    anchor[np.arange(128),np.arange(128)]=65536
    return fields,anchor


def read_payload(tr, memory, node):
    fields,anchor=memory
    # Two complete attention reads; no fields[:,node] or selected-row access.
    return [int(query_logits(tr,np.r_[field,node],anchor,depth=1)[0,0].argmax())
            for field in fields]


def payload_context(op, right, value, book):
    return [D.BOS,op,D.NUM+right,D.QEND,D.NUM+value,D.BOOK_A+book]


def decode(cfg, params, prefix, limit=16):
    decoder = HD.Decoder(cfg,params,tmax=96)
    logits = decoder.prefill(prefix)[0];output=[]
    for _ in range(limit):
        token=int(logits.argmax());output.append(token)
        if token in (D.GO,D.RET):break
        logits=decoder.step([token])[0]
    return output


def payload_generate(cfg, params, tr, memory, node, value, book, trace=None):
    op,right=read_payload(tr,memory,node)
    if trace is not None:trace.append([op,right])
    # Reject an invalid neural field, rather than clipping or correcting it.
    if not 0<=op<94 or not 0<=right<=30:return [V-1]
    return decode(cfg,params,payload_context(op,right,value,book))


def target(p, node, value, book):
    """Training/judging only. Never called by the runtime generator."""
    if node == p['stop']:
        return [D.PUBLISH, D.encoded(value, book), D.RET]
    op, right = p['instructions'][node]
    return [D.ASK, *leaf(value, op, right, 2), D.GO]


def build(source, out, *, count=32768, seed=91301):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cases = json.loads((source/'train.graphs.json').read_text())
    rng = np.random.default_rng(seed); buckets = {n:[] for n in (16,32,64)}
    coverage = Counter()
    for i in range(count):
        case = cases[int(rng.integers(len(cases)))]
        layout = int(rng.integers(1<<30)); p = program(case, layout)
        memory = table(p, layout ^ 713)
        node = p['stop'] if i % 4 == 0 else list(p['instructions'])[int(rng.integers(case['length']))]
        value = int(rng.integers(31)); book = int(rng.integers(2))
        prefix = context(memory, node, value, book); answer = target(p, node, value, book)
        text = prefix + answer
        size = next(n for n in buckets if len(text)-1 <= n)
        mask = [0]*len(prefix) + [1]*len(answer)
        padded = text + [D.PAD]*(size+1-len(text))
        mask += [0]*(size+1-len(mask))
        buckets[size].append((padded[:-1], [t if m else -1 for t,m in zip(padded[1:],mask[1:])]))
        coverage['terminal' if node==p['stop'] else str(p['instructions'][node][0])] += 1
    # Native driver cycles four buckets. The last repeats the longest class;
    # actual tensor length stays 64, not 128 padding.
    counts = {}
    for key in (16,32,64,128):
        group = buckets[min(key,64)]
        assert group
        tokens = np.repeat(np.array([r[0] for r in group],np.int64),2,axis=0)
        targets = np.repeat(np.array([r[1] for r in group],np.int64),2,axis=0)
        np.save(out/f'b{key}.tokens.npy', tokens); np.save(out/f'b{key}.targets.npy', targets)
        counts[key] = dict(examples=len(group), physical_length=tokens.shape[1])
    np.save(out/'cfg.npy', np.array([V,128,4,4,8,4,8,64],np.int64))
    (out/'manifest.json').write_text(json.dumps(dict(seed=seed,examples=count,buckets=counts,
        operation_coverage=dict(coverage),train_lengths=[1,2,3,4,6,8],
        argument_domain=[0,30],heldout_lengths=[5,7,12,16]),indent=2)+'\n')


def initialize(data, child, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    cfg = H.Cfg(*np.load(Path(data)/'cfg.npy').tolist())
    _, old = HD.load_params(child)
    par = integer_init(cfg,0)
    for name, value in old.items():
        if name in ('E','E.e'): par[name][:len(value)] = value
        else: par[name] = value.copy()
    for name, value in par.items(): np.save(out/(name+'.npy'),value)


def generate(cfg, params, memory, node, value, book, limit=16):
    """Standalone unmasked neural generation for request-head probes."""
    return decode(cfg,params,context(memory,node,value,book),limit)


def build_payload(out, count_per_op=4096):
    from .actor_graph_curriculum import OPS
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(91302);rows=[];targets=[]
    for op in [*OPS.values(),D.RET]:
        for _ in range(count_per_op):
            right=int(rng.integers(31));value=int(rng.integers(31));book=int(rng.integers(2))
            prefix=payload_context(op,right,value,book)
            answer=([D.PUBLISH,D.encoded(value,book),D.RET] if op==D.RET
                    else [D.ASK,*leaf(value,op,right,2),D.GO])
            text=prefix+answer;mask=[0]*len(prefix)+[1]*len(answer)
            text += [D.PAD]*(17-len(text));mask += [0]*(17-len(mask))
            rows.append(text[:-1]);targets.append([t if m else -1 for t,m in zip(text[1:],mask[1:])])
    rows=np.repeat(np.array(rows,np.int64),2,axis=0)
    targets=np.repeat(np.array(targets,np.int64),2,axis=0)
    for key in (16,32,64,128):
        np.save(out/f'b{key}.tokens.npy',rows);np.save(out/f'b{key}.targets.npy',targets)
    np.save(out/'cfg.npy',np.array([V,128,4,4,8,4,8,16],np.int64))
    (out/'manifest.json').write_text(json.dumps(dict(examples=len(rows)//2,per_operation=count_per_op,
        operators=list(OPS.values()),terminal=D.RET,seed=91302,physical_length=16,
        argument_domain=[0,30],architecture='neural attention retrieval + learned protocol decoder'),indent=2)+'\n')


def probe(source, checkpoint, out, count=128, payload_reader=False, checkpoints='build/step-loops-128'):
    """Fresh layouts/arguments on training-source programs, not held-out tuning."""
    from triadic.step_loops import integer_matmuls
    cases=json.loads((Path(source)/'train.graphs.json').read_text())
    cfg,params=HD.load_params(checkpoint);rng=np.random.default_rng(812730)
    if payload_reader:
        from triadic.hybrid_step_loops import HybridTrainer
        with np.load(Path(checkpoints)/'block-s0.npz') as f:
            tr=HybridTrainer(0,names=128,batch=1,params={n:f[n] for n in f.files})
    rows=[]
    with integer_matmuls():
        for i in range(count):
            case=cases[int(rng.integers(len(cases)))];layout=int(rng.integers(1<<30))
            p=program(case,layout);memory=table(p,layout^713)
            node=p['stop'] if i%4==0 else list(p['instructions'])[int(rng.integers(case['length']))]
            value=int(rng.integers(31));book=int(rng.integers(2))
            want=target(p,node,value,book)
            got=(payload_generate(cfg,params,tr,payload_memory(p),node,value,book) if payload_reader
                 else generate(cfg,params,memory,node,value,book))
            rows.append(dict(index=i,length=case['length'],terminal=node==p['stop'],
                expected=want,generated=got,correct=want==got,
                memory=memory,node=node,value=value,book=book))
    report=dict(examples=len(rows),correct=sum(r['correct'] for r in rows),
        terminal_correct=sum(r['correct'] for r in rows if r['terminal']),
        request_correct=sum(r['correct'] for r in rows if not r['terminal']),rows=rows)
    Path(out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


def retrieval_probe(source, checkpoints, out, seeds):
    from triadic.hybrid_step_loops import HybridTrainer
    from triadic.sparse_integer import sparse_integer_matmuls
    cases=json.loads((Path(source)/'train.graphs.json').read_text())[::43][:64]
    report=[]
    with sparse_integer_matmuls():
        for seed in seeds:
            with np.load(Path(checkpoints)/f'block-s{seed}.npz') as f:
                tr=HybridTrainer(seed,names=128,batch=1,params={n:f[n] for n in f.files})
            good=total=0;fail=[]
            for i,case in enumerate(cases):
                p=program(case,812733+i);memory=payload_memory(p)
                for node,want in [*p['instructions'].items(),(p['stop'],(D.RET,0))]:
                    got=read_payload(tr,memory,node);total+=1;good+=got==list(want)
                    if got!=list(want):fail.append([node,list(want),got])
            row=dict(seed=seed,correct=good,total=total,failures=fail);report.append(row)
            print(json.dumps(row),flush=True)
    Path(out).write_text(json.dumps(report,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','build-payload','init','evaluate','probe','retrieval-probe'])
    p.add_argument('--source',default='build/actor-graph-curriculum-v2')
    p.add_argument('--data',default='build/neural-request-data')
    p.add_argument('--child',default='build/actor-graph-shared-s0/step_06000')
    p.add_argument('--out',required=True)
    p.add_argument('--request',default='build/neural-request-trained-s0/step_06000')
    p.add_argument('--checkpoints',default='build/step-loops-128')
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--intervals',type=int,nargs='+',default=[1,2])
    p.add_argument('--payload-reader',action='store_true')
    a=p.parse_args()
    if a.action=='build':build(a.source,a.out)
    elif a.action=='build-payload':build_payload(a.out)
    elif a.action=='init':initialize(a.data,a.child,a.out)
    elif a.action=='probe':probe(a.source,a.request,a.out,a.count,a.payload_reader,a.checkpoints)
    elif a.action=='retrieval-probe':retrieval_probe(a.source,a.checkpoints,a.out,a.seeds)
    else:
        from .latent_actor_chains import evaluate
        a.data=a.source; a.exact_child=False
        evaluate(a)


if __name__=='__main__':main()
