"""Compare the compiled clock with the previous CPU loop, without training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
from tern import intref_hybrid_decode as HD
from . import actor_mid_data as D
from .actor_mid import Clock as Previous, Skill
from .actor_mid_eval import flat_teacher
from .region import Nets as Actors
from .compiled_clock import Clock, Nets, export
from .compiled_clock_checks import compare


def digest(clock):
    h=hashlib.sha256()
    for k in ('KT','KS','VT','VS','xlast','tlast'):
        h.update(getattr(clock.base,k).tobytes())
    return h.hexdigest()


def evaluate(checkpoint,data,out,nets_directory=None):
    if os.environ.get('TERN_DEVICE')!='cpu':raise ValueError('Set TERN_DEVICE=cpu')
    out.mkdir(parents=True,exist_ok=True)
    nets_directory=nets_directory or export(out/'nets')
    nets=Nets(nets_directory);cfg,params=HD.load_params(checkpoint)
    actors=Actors(data/'actors',D.V);skill=Skill(data)
    tasks=json.loads((data/'manifest.json').read_text())['test_tasks']
    def make(mode,compiled,override=None):
        if compiled:return Clock(cfg,params,actors,skill,nets,mode,override=override)
        return Previous(cfg,params,actors,skill,mode,capacity=nets.capacity,override=override)
    def pair(case,mode,override=None,fixed=False,reverse=False):
        machines=[make(mode,False,override),make(mode,True,override)];seconds=[0.,0.]
        for j in ([1,0] if reverse else [0,1]):
            start=time.perf_counter()
            if j:machines[j].run(D.prompt(case),nets.capacity,fixed_ticks=fixed)
            else:machines[j].run(D.prompt(case),nets.capacity)
            seconds[j]=time.perf_counter()-start
        compare(*machines)
        a,b=machines
        assert b.model_calls==len(a.tokens)
        return a,b,seconds
    summary={};pairs=0;traces={}
    with (out/'episodes.jsonl').open('w') as f:
        for family,cases in tasks.items():
            group={m:dict(total=0,correct=0,exact_execution=0,parity=0) for m in ('inline','token')}
            for index,case in enumerate(cases):
                for mode in group:
                    a,b,seconds=pair(case,mode,reverse=bool(index%2));pairs+=1
                    correct=a.public_answer()==D.teacher(case,mode)[3] and bool(a.state['halt'])
                    exact=a.tokens==flat_teacher(case,mode)
                    row=dict(family=family,index=index,case=case,mode=mode,parity=True,correct=correct,
                        exact_execution=exact,answer=a.public_answer(),positions=len(a.tokens),
                        physical_ticks=len(b.clock_records),model_calls=b.model_calls,
                        forbidden_attention_nonzero=b.forbidden_nonzero,seconds=seconds,
                        token_sha256=hashlib.sha256(np.asarray(a.tokens,'<i8').tobytes()).hexdigest(),
                        cache_and_residual_sha256=digest(b))
                    f.write(json.dumps(row)+'\n');f.flush()
                    for k,v in dict(total=1,correct=int(correct),exact_execution=int(exact),parity=1).items():group[mode][k]+=v
                    key=family+'_'+mode
                    if family in ('nested','chain') and key not in traces:
                        traces[key]=dict(case=case,clock=b.clock_records,events=b.events,records=b.records)
            summary[family]=group;print(f'{family}: {group}',flush=True)
    interventions=[]
    for case in tasks['chain'][:32]:
        _,a,b,book,c=case;changed=a+b+1
        for mode in ('inline','token'):
            old,new,_=pair(case,mode,override=lambda owner,value:changed if owner==1 else None)
            child2=[t for t,o in zip(new.tokens,new.owners) if o==2]
            follows=new.public_answer()==[D.encoded(changed+c,book)] and bool(new.state['halt'])
            operand=child2[:6]==D.leaf(changed,c,book)
            assert follows and operand
            interventions.append(dict(case=case,mode=mode,parity=True,follows=follows,operand=operand))
    disabled=[]
    for family in ('nested','chain'):
        for case in tasks[family][:32]:
            old,new,_=pair(case,'zero')
            disabled.append(dict(case=case,parity=True,correct=new.public_answer()==D.teacher(case,'inline')[3] and bool(new.state['halt'])))
    print('Counterfactual and disabled-port comparisons passed',flush=True)
    fixed=[]
    for family in ('leaf','nested','chain','deep'):
        if family not in tasks:continue
        for mode in ('inline','token'):
            a,b,seconds=pair(tasks[family][0],mode,fixed=True)
            before=(digest(b),b.state.copy(),b.logits.tobytes(),b.pending.tobytes(),b.tokens,b.model_calls)
            for _ in range(8):assert b.tick()['active']==0
            after=(digest(b),b.state.copy(),b.logits.tobytes(),b.pending.tobytes(),b.tokens,b.model_calls)
            assert before==after
            fixed.append(dict(family=family,mode=mode,positions=len(b.tokens),ticks=len(b.clock_records),timed_ticks=len(b.clock_records)-8,extra_idle_ticks=8,seconds=seconds,parity=True))
    print('Fixed-clock idle ticks preserve architectural state',flush=True)
    cases=tasks['nested'][:12]+tasks['chain'][:12]
    for mode in ('inline','token'):pair(cases[0],mode)
    rng=np.random.default_rng(6401);raw=[];load_before=os.getloadavg()
    for repeat in range(2):
        for i in rng.permutation(len(cases)):
            for mode in rng.permutation(['inline','token']):
                a,b,seconds=pair(cases[i],str(mode),reverse=bool(rng.integers(2)))
                raw.append(dict(repeat=repeat,case=int(i),mode=str(mode),previous_seconds=seconds[0],compiled_seconds=seconds[1],positions=len(a.tokens)))
        print(f'Timing repeat {repeat+1}/2 complete',flush=True)
    timing={}
    for mode in ('inline','token'):
        rows=[r for r in raw if r['mode']==mode]
        timing[mode]={name:dict(seconds=sum(r[name+'_seconds'] for r in rows),median_ms=float(np.median([r[name+'_seconds'] for r in rows])*1000)) for name in ('previous','compiled')}
        timing[mode]['compiled_over_previous']=timing[mode]['compiled']['seconds']/timing[mode]['previous']['seconds']
        timing[mode]['pairs']=len(rows)
    report=dict(device='cpu',gpu_used=False,training_updates=0,checkpoint=checkpoint.name,
        checkpoint_sha256=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(checkpoint.glob('*.npy')))).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
        capacity=nets.capacity,config=dict(vocabulary=cfg.V,width=cfg.D,layers=cfg.NL,heads=cfg.H),
        graph_stats=dict(decision=nets.decision.net.stats(),commit=nets.commit.net.stats()),
        heldout_pairs=pairs,summary=summary,interventions=interventions,disabled_port=disabled,fixed_ticks=fixed,
        timing=dict(summary=timing,raw=raw,load_before=load_before,load_after=os.getloadavg(),
            system=platform.platform(),thread_environment={k:os.environ.get(k) for k in ('TERN_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
            method='Warm paired free generation; randomized order seed6401; construction excluded; equal auditing; stop handshake enabled.'),
        limitations=['Bounded depth2 serial actor toy and one addition skill; unchanged trained checkpoint.',
            'Python/NumPy integer transformer and generic tick/gated-operator executor remain.',
            'Clock control is exported ReGLU weights, not a native end-to-end model kernel.',
            'Exact parity preserves existing model errors, including out-of-range actor failures.',
            'CPU reference timings with diagnostics, not GPU or production throughput.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'traces.json').write_text(json.dumps(traces,indent=2)+'\n')
    print(json.dumps(dict(pairs=pairs,timing=timing)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--nets',type=Path)
    a=p.parse_args();evaluate(a.checkpoint,a.data,a.out,a.nets)
