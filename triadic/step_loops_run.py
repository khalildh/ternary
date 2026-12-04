"""One isolated CPU run of the graph-transition comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from triadic.step_loops import GraphTrainer, structured_batch, integer_matmuls, state_hash


VARIANTS = {
    'ffn-final': (4, False, False, 16),
    'ffn-trace': (4, False, True, 16),
    'block-final': (4, True, False, 16),
    'block-trace': (4, True, True, 16),
    'wide-ffn-trace': (4, False, True, 19),
    'onehop-trace': (1, True, True, 16),
}
DEPTHS = (1,2,4,8,12)


def signature(graph, start):
    return hashlib.sha256(np.append(graph,start).astype('<i8').tobytes()).hexdigest()


def evaluation_batches(count):
    rng=np.random.default_rng(712345)
    return [structured_batch(rng,iterations=12) for _ in range(count)]


def evaluate(tr, batches, *, hard_feedback=False, ablate=False):
    old_k,old_trace,old_ablate=tr.iterations,tr.trace,tr.disable_later_attention
    score={str(d):dict(correct=0,trajectory_correct=0,targets=0,loss_q16=0) for d in DEPTHS}
    try:
        tr.trace=False;tr.disable_later_attention=ablate
        if not hard_feedback:tr.iterations=12  # keep the trained residual scale unchanged
        for x,y,z,graph,start in batches:
            if hard_feedback:
                tr.iterations=1
                current=x.copy();heads=[]
                for r in range(12):
                    f=tr.forward_trace(current,y[r:r+1],z)
                    heads.append(f['heads'][0])
                    guess=f['logits'].reshape(tr.cfg.B,tr.cfg.T,-1)[:,-1].argmax(-1)
                    current.reshape(tr.cfg.B,tr.cfg.T)[:,-1]=guess
            else:
                heads=tr.forward_trace(x,y,z)['heads']
            all_right=np.ones(tr.cfg.B,dtype=bool)
            for r,h in enumerate(heads):
                pred=h['logits'].reshape(tr.cfg.B,tr.cfg.T,-1)[:,-1].argmax(-1)
                expected=y[r].reshape(tr.cfg.B,tr.cfg.T)[:,-1]
                right=pred==expected;all_right &= right
                if r+1 in DEPTHS:
                    q=score[str(r+1)]
                    q['correct']+=int(right.sum());q['trajectory_correct']+=int(all_right.sum())
                    q['targets']+=tr.cfg.B;q['loss_q16']+=int(h['loss'].sum())
        for q in score.values():
            q['accuracy']=q['correct']/q['targets']
            q['trajectory_accuracy']=q['trajectory_correct']/q['targets']
            q['nats']=q['loss_q16']/q['targets']/65536
        return score
    finally:
        tr.iterations,tr.trace,tr.disable_later_attention=old_k,old_trace,old_ablate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--eval-batches',type=int,default=64)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('output exists; retain earlier results')
    k,attn,trace,width=VARIANTS[a.variant]
    tr=GraphTrainer(a.seed,iterations=k,attention=attn,trace=trace,steps=a.steps,width=width)
    ev=evaluation_batches(a.eval_batches)
    test_ids={signature(g,s) for _,_,_,gs,ss in ev for g,s in zip(gs,ss)}
    eval_hash=hashlib.sha256(''.join(sorted(test_ids)).encode()).hexdigest()
    batch_hash=hashlib.sha256();seen=set();history=[]
    rng=np.random.default_rng(10000+a.seed)
    with integer_matmuls() as ops:
        initial=evaluate(tr,ev[:8],hard_feedback=k==1)
        begin=time.perf_counter()
        for step in range(a.steps):
            x,y,z,gs,ss=structured_batch(rng,iterations=k)
            batch_hash.update(x.astype('<i8').tobytes())
            for g,s in zip(gs,ss):
                ident=signature(g,s)
                assert ident not in test_ids,'training/evaluation overlap'
                seen.add(ident)
            info=tr.train_trace(x,y,z)
            if step==0 or (step+1)%100==0 or step+1==a.steps:
                row=dict(step=step+1,nats=info['loss']/info['targets']/65536,
                         seconds=time.perf_counter()-begin)
                history.append(row);print(json.dumps(row),flush=True)
        seconds=time.perf_counter()-begin
        final=evaluate(tr,ev,hard_feedback=k==1)
        ablated=evaluate(tr,ev,ablate=True) if attn and k>1 else None
        x,y,z,_,_=structured_batch(np.random.default_rng(123),iterations=k)
        timings=[]
        for _ in range(12):
            begin=time.perf_counter();tr.forward_trace(x,y,z);timings.append(time.perf_counter()-begin)
        counts=dict(ops)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out.with_suffix('.npz')
    np.savez(checkpoint,**tr.params())
    parameter_count=sum(v.P.size for v in tr.st.values())
    trainable=sum(v.P.size for n,v in tr.st.items() if tr.trains(n) and n!='0.qkv')+int(tr.key_mask.sum())
    d,t=tr.cfg.D,tr.cfg.T
    attn_passes=k if attn else 1
    # Dense affine and attention products only, excluding heads/norms/code formation.
    macs=attn_passes*(4*d*d+2*t*d)+k*d*(width*width+2*width)
    result=dict(variant=a.variant,seed=a.seed,steps=a.steps,iterations=k,repeat_attention=attn,
                trace_supervision=trace,width=width,dim=d,names=16,batch=8,initial=initial,final=final,
                later_attention_disabled=ablated,training_seconds=seconds,history=history,
                input_batch_sha256=batch_hash.hexdigest(),evaluation_sha256=eval_hash,
                distinct_training_examples=len(seen),evaluation_examples=len(test_ids),overlap=0,
                state_sha256=state_hash(tr),parameters=parameter_count,trainable_parameters=trainable,
                supervised_targets=a.steps*8*(k if trace else 1),input_token_positions=a.steps*tr.cfg.N,
                matrix_macs_per_token=macs,forward_batch_ms_median=float(np.median(timings[3:]))*1000,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),
                platform=platform.platform(),numpy=np.__version__,integer_matmul_calls=counts['matmuls'],
                arithmetic='integer CPU matrices, fixed-point activations/gradients/SRM; floats only in reports',
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(variant=a.variant,seed=a.seed,final=final,seconds=seconds)),flush=True)


if __name__=='__main__':main()
