"""CPU equivalence and cost of a serialized recurrent actor/transformer graph."""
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
from .actor_mid import Skill
from .actor_mid_eval import flat_teacher
from .region import Nets as Actors
from .compiled_clock import Clock,Nets,export
from .recurrent_actor import compile_graph,export_phase,Run,compare
from .tensor_recurrence import Graph


def state_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode());h.update(str(value.shape).encode());h.update(value.dtype.str.encode());h.update(value.tobytes())
    return h.hexdigest()


def write_traces(path,traces):
    """Keep each observed phase/event/token on one line for reviewable evidence."""
    with Path(path).open('w') as f:
        for name,trace in traces.items():
            f.write(json.dumps(dict(trace=name,kind='case',case=trace['case']))+'\n')
            for kind in ('phases','events','records'):
                for row in trace[kind]:
                    f.write(json.dumps(dict(trace=name,kind=kind,value=row))+'\n')


def evaluate(checkpoint,data,out,clock_directory=None):
    if os.environ.get('TERN_DEVICE')!='cpu':raise ValueError('Set TERN_DEVICE=cpu')
    out.mkdir(parents=True,exist_ok=True)
    cfg,params=HD.load_params(checkpoint);actors=Actors(data/'actors',D.V);skill=Skill(data)
    clocks=Nets(clock_directory or export(out/'clock'))
    phase=export_phase(out/'phase',clocks.capacity)
    graphs={}
    for mode in ('inline','token','zero'):
        g=compile_graph(cfg,params,actors,skill,clocks,phase,mode);g.save(out/mode)
        graphs[mode]=Graph.load(out/mode)
    tasks=json.loads((data/'manifest.json').read_text())['test_tasks']
    def pair(case,mode,delta=0,trace=False,reverse=False):
        a=Clock(cfg,params,actors,skill,clocks,mode,registry=False,trace=trace,
                override=(lambda owner,value:value+delta if owner==1 else None) if delta else None)
        b=Run(graphs[mode],trace=trace);b.state['intervention_delta'][:]=delta
        machines=[a,b];seconds=[0.,0.]
        for j in ([1,0] if reverse else [0,1]):
            start=time.perf_counter();machines[j].run(D.prompt(case),clocks.capacity)
            seconds[j]=time.perf_counter()-start
        compare(a,b)
        return a,b,seconds
    summary={};pairs=0;traces={}
    with (out/'episodes.jsonl').open('w') as f:
        for family,cases in tasks.items():
            group={m:dict(total=0,correct=0,exact_execution=0,parity=0) for m in ('inline','token')}
            for index,case in enumerate(cases):
                for mode in group:
                    want_trace=index==0 and family in ('nested','chain')
                    a,b,seconds=pair(case,mode,trace=want_trace,reverse=bool(index%2));pairs+=1
                    correct=b.public_answer()==D.teacher(case,mode)[3] and bool(b.regs['halt'])
                    exact=b.tokens==flat_teacher(case,mode)
                    row=dict(family=family,index=index,case=case,mode=mode,parity=True,
                        correct=correct,exact_execution=exact,positions=b.at,microticks=b.ticks,
                        graph_node_evaluations=b.ticks*len(b.graph.nodes),answer=b.public_answer(),
                        forbidden_attention_nonzero=b.forbidden_nonzero,seconds=seconds,
                        token_sha256=hashlib.sha256(np.asarray(b.tokens,'<i8').tobytes()).hexdigest(),
                        recurrent_state_sha256=state_hash(b.state))
                    f.write(json.dumps(row)+'\n');f.flush()
                    for k,v in dict(total=1,correct=int(correct),exact_execution=int(exact),parity=1).items():group[mode][k]+=v
                    if want_trace:traces[family+'_'+mode]=dict(case=case,phases=b.phases,events=b.events,records=b.records)
                if (index+1)%24==0:print(f'{family}: {index+1}/{len(cases)} pairs per mode exact',flush=True)
            summary[family]=group;print(f'{family}: {group}',flush=True)
    interventions=[]
    for case in tasks['chain'][:32]:
        _,a,b,book,c=case
        for mode in ('inline','token'):
            old,new,_=pair(case,mode,delta=1)
            child=[t for t,o in zip(new.tokens,new.owners) if o==2]
            operand=child[:6]==D.leaf(a+b+1,c,book)
            follows=new.public_answer()==[D.encoded(a+b+1+c,book)] and bool(new.regs['halt'])
            assert operand and follows
            interventions.append(dict(case=case,mode=mode,parity=True,operand=operand,follows=follows))
    disabled=[]
    for family in ('nested','chain'):
        for case in tasks[family][:16]:
            old,new,_=pair(case,'zero')
            disabled.append(dict(case=case,parity=True,correct=new.public_answer()==D.teacher(case,'inline')[3] and bool(new.regs['halt'])))
    print('Intervention and disabled-skill comparisons passed',flush=True)
    # The runner is optional. This loop knows only a graph, tensors, and a
    # caller-supplied tick count, and does not inspect any graph outputs.
    fixed=[]
    for mode in ('inline','token'):
        old,r,_=pair(tasks['chain'][0],mode)
        g=graphs[mode];s=g.fresh();prompt=D.prompt(tasks['chain'][0])
        s['p'][:len(prompt)]=prompt;s['prompt_length'][:]=len(prompt);s['budget'][:]=clocks.capacity
        for _ in range(6*clocks.capacity+1):s,_=g(s)
        assert state_hash(s)==state_hash(r.state)
        before=state_hash(s)
        for _ in range(13):s,_=g(s)
        assert before==state_hash(s)
        fixed.append(dict(mode=mode,ticks=6*clocks.capacity+14,positions=r.at,exact_state=True))
    print('Raw fixed feedback loops match and remain frozen after halt',flush=True)
    cases=tasks['nested'][:6]+tasks['chain'][:6]
    for mode in ('inline','token'):pair(cases[0],mode)
    rng=np.random.default_rng(6411);raw=[];load_before=os.getloadavg()
    for repeat in range(2):
        for i in rng.permutation(len(cases)):
            for mode in rng.permutation(['inline','token']):
                a,b,seconds=pair(cases[i],str(mode),reverse=bool(rng.integers(2)))
                raw.append(dict(repeat=repeat,case=int(i),mode=str(mode),clock_seconds=seconds[0],
                    recurrent_seconds=seconds[1],positions=b.at,microticks=b.ticks))
        print(f'Timing repeat {repeat+1}/2 complete',flush=True)
    timing={}
    for mode in ('inline','token'):
        rows=[r for r in raw if r['mode']==mode]
        timing[mode]={name:dict(seconds=sum(r[name+'_seconds'] for r in rows),median_ms=float(np.median([r[name+'_seconds'] for r in rows])*1000)) for name in ('clock','recurrent')}
        timing[mode]['recurrent_over_clock']=timing[mode]['recurrent']['seconds']/timing[mode]['clock']['seconds']
        timing[mode]['pairs']=len(rows)
    report=dict(device='cpu',gpu_used=False,training_updates=0,checkpoint=checkpoint.name,
        checkpoint_sha256=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(checkpoint.glob('*.npy')))).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
        config=dict(vocabulary=cfg.V,width=cfg.D,layers=cfg.NL,heads=cfg.H),capacity=clocks.capacity,
        graph={mode:dict(nodes=len(g.nodes),state_tensors=len(g.initial),state_bytes=sum(v.nbytes for v in g.initial.values()),
            opcodes=sorted(set(n['op'] for n in g.nodes)),artifact_sha256=hashlib.sha256(b''.join((out/mode/f).read_bytes() for f in ('graph.json','constants.npz','initial.npz'))).hexdigest()) for mode,g in graphs.items()},
        heldout_pairs=pairs,summary=summary,interventions=interventions,disabled_port=disabled,fixed_ticks=fixed,
        timing=dict(summary=timing,raw=raw,load_before=load_before,load_after=os.getloadavg(),system=platform.platform(),
            threads={k:os.environ.get(k) for k in ('TERN_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
            method='Warm paired free generation; randomized order seed6411; construction excluded; registry audit disabled equally; stop handshake; 24 pairs per mode.'),
        limitations=['Bounded four-block d128 model, depth2 serial actors, one addition skill, 160-token cache.',
            'A compiled integer tensor graph with ReGLU controllers, not every arithmetic primitive lowered to scalar ReGLUs.',
            'Generic NumPy CPU tensor kernels still execute arithmetic; no native end-to-end kernel or GPU result.',
            'Every graph node executes every microtick, including unused arithmetic after halt.',
            'Exact parity preserves the existing out-of-range model failures.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    write_traces(out/'traces.jsonl',traces)
    print(json.dumps(dict(pairs=pairs,timing=timing)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--clock',type=Path)
    a=p.parse_args();evaluate(a.checkpoint,a.data,a.out,a.clock)
