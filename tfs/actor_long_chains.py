"""Frozen actor models on longer THEN chains; CPU integer, no training.

This extrapolates the two-call request grammar and context length as well as
call count. Scripted traces are a separate infrastructure control, never a
source of intermediate answers for free generation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tern import intref_hybrid_decode as HD
from triadic.step_loops import integer_matmuls
from . import actor_mid_data as D
from .actor_mid import Clock as ActorClock, Skill
from .region import Nets as Actors
from .compiled_clock import Clock, Nets, export
from .recurrent_actor import compile_graph, export_phase, Run, compare
from .tensor_recurrence import OPS


def prompt(case):
    a,terms,book=case
    out=[D.BOS,D.CHAIN,D.BOOK_A+book,D.NUM+a,D.PLUS,D.NUM+terms[0]]
    for term in terms[1:]:out.extend([D.THEN,D.NUM+term])
    return out+[D.QEND]


def requests(case):
    value,terms,book=case;out=[]
    for i,term in enumerate(terms):
        output_book=book if i==len(terms)-1 else 2
        out.append(D.leaf(value,term,output_book));value+=term
    return out


def canonical(case,mode):
    value,terms,book=case;out=prompt(case)
    for i,term in enumerate(terms):
        output_book=book if i==len(terms)-1 else 2
        child=('leaf',value,term,output_book)
        out.extend([D.ASK,*D.prompt(child),D.GO])
        out.extend(D.teacher(child,mode)[0])
        value+=term;out.extend([D.RESULT,D.encoded(value,output_book),D.DONE])
    return out+[D.PUBLISH,D.encoded(value,book),D.RET]


def cases(manifest,count=64,seed=62017):
    allowed={(c[1],c[2]) for c in manifest['train_cases'] if c[0]=='leaf'}
    # Reuse the established two-call held-out positive control.
    out={2:[[c[1],[c[2],c[4]],c[3]] for c in manifest['test_tasks']['chain'][:count]]}
    rng=np.random.default_rng(seed)
    for n in (4,8,16):
        group=[];seen=set()
        while len(group)<count:
            a=int(rng.integers(4));terms=rng.integers(0,3,n).tolist();book=int(rng.integers(2))
            key=(a,*terms,book)
            if key in seen or a+sum(terms)>15 or sum(t>0 for t in terms)<n//4:continue
            value=a
            if any((a+sum(terms[:i]),term) not in allowed for i,term in enumerate(terms)):continue
            seen.add(key);group.append([value,terms,book])
        out[n]=group
    return out


def checkpoint_hash(path):
    return hashlib.sha256(b''.join(p.name.encode()+p.read_bytes()
        for p in sorted(Path(path).glob('*.npy')))).hexdigest()


def outcome(clock,case,mode,error=None):
    a,terms,book=case;want=requests(case)
    actual=[[t for t,o in zip(clock.tokens,clock.owners) if o==owner][:6]
            for owner in range(1,clock.state['serial']+1)]
    matched=0
    for x,y in zip(actual,want):
        if x!=y:break
        matched+=1
    answer=clock.public_answer();expected=[D.encoded(a+sum(terms),book)]
    halted=bool(clock.state['halt']);events=clock.events
    sums=np.cumsum([a,*terms]).tolist()[1:]
    event_ok=len(events)==len(terms) and all(e['owner']==i+1 and e['result']==sums[i]
        for i,e in enumerate(events))
    return dict(case=case,requested_calls=len(terms),children=clock.state['serial'],
        valid_skill_events=len(events),correct_call_prefix=matched,
        correct_ordered_requests=actual==want,actual_requests=actual,events=events,
        answer=answer,expected=expected,answer_correct=answer==expected,
        halted=halted,complete_chain=actual==want and event_ok and answer==expected and halted and error is None,
        exact_execution=clock.tokens==canonical(case,mode),tokens=len(clock.tokens),
        token_sha256=hashlib.sha256(np.asarray(clock.tokens,dtype='<i8').tobytes()).hexdigest(),
        forbidden_attention=clock.forbidden_nonzero,error=error)


def evaluate(checkpoint,data,out,shared,count=64):
    checkpoint,data,out=Path(checkpoint),Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    before=checkpoint_hash(checkpoint)
    cfg,params=HD.load_params(checkpoint);actors=Actors(data/'actors',D.V);skill=Skill(data)
    if shared:
        for name,value in params.items():
            if name.split('.')[0].isdigit():assert np.array_equal(value,params['0.'+name.split('.',1)[1]])
    manifest=json.loads((data/'manifest.json').read_text());groups=cases(manifest,count)
    (out/'cases.json').write_text(json.dumps(groups,indent=2)+'\n')
    rows=[];controls=[];old=OPS['matmul']
    try:
        with integer_matmuls() as counts:
            OPS['matmul']=np.matmul
            with (out/'episodes.jsonl').open('w') as f:
                for length,group in groups.items():
                    for i,case in enumerate(group):
                        for mode in ('inline','token'):
                            clock=ActorClock(cfg,params,actors,skill,mode,capacity=512,registry=False)
                            error=None
                            try:clock.run(prompt(case),limit=512)
                            except ValueError as exc:error=str(exc)
                            row=dict(model='shared' if shared else 'control',mode=mode,index=i,
                                     **outcome(clock,case,mode,error))
                            assert row['forbidden_attention']==0
                            rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                    print(length,summarize([r for r in rows if r['requested_calls']==length]),flush=True)
            # Verify that larger tables/cache do not change ordinary two-call
            # execution. No positional scaling or new model parameters.
            for case in groups[2][:2]:
                for mode in ('inline','token'):
                    small=ActorClock(cfg,params,actors,skill,mode,capacity=192,registry=False)
                    large=ActorClock(cfg,params,actors,skill,mode,capacity=512,registry=False)
                    small.run(prompt(case),160);large.run(prompt(case),160)
                    assert small.tokens==large.tokens and small.records==large.records
            # Recompile only the capacity-specific clock/phase wiring. The
            # controller and learned parameters are unchanged.
            nets=Nets(export(out/'clock',capacity=512));phase=export_phase(out/'phase',512)
            for mode in ('inline','token'):
                graph=compile_graph(cfg,params,actors,skill,nets,phase,mode,
                                    shared_layer=0 if shared else None)
                for length,group in groups.items():
                    case=group[0]
                    reference=Clock(cfg,params,actors,skill,nets,mode,registry=False,trace=True)
                    compiled=Run(graph,trace=True)
                    reference.run(prompt(case),512);compiled.run(prompt(case),512);compare(reference,compiled)
                    controls.append(dict(kind='free_compiled_parity',calls=length,mode=mode,exact=True))
                # A supplied 16-call trace must execute end to end, proving no
                # controller, numeric skill or cache-capacity limit at 2 calls.
                case=groups[16][0];tape=canonical(case,mode)
                reference=Clock(cfg,params,actors,skill,nets,mode,registry=False,trace=True)
                compiled=Run(graph,trace=True)
                reference.run(tape,len(tape));compiled.run(tape,len(tape));compare(reference,compiled)
                assert compiled.regs['serial']==16 and compiled.regs['halt'] and len(compiled.events)==16
                assert compiled.public_answer()==[D.encoded(case[0]+sum(case[1]),case[2])]
                controls.append(dict(kind='supplied_trace_infrastructure',calls=16,mode=mode,
                    exact=True,tokens=len(tape),children=compiled.regs['serial']))
            result=dict(shared=shared,checkpoint_sha256=before,checkpoint_unchanged=before==checkpoint_hash(checkpoint),
                integer_matmuls=counts['matmuls'],capacity=512,seed=62017,summary={str(n):summarize(
                    [r for r in rows if r['requested_calls']==n]) for n in groups},controls=controls)
            assert result['checkpoint_unchanged']
    finally:OPS['matmul']=old
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result


def summarize(rows):
    return {mode:dict(total=len(rs),complete=sum(r['complete_chain'] for r in rs),
        exact=sum(r['exact_execution'] for r in rs),answer_correct=sum(r['answer_correct'] for r in rs),
        halted=sum(r['halted'] for r in rs),errors=sum(r['error'] is not None for r in rs),
        child_counts={str(n):sum(r['children']==n for r in rs) for n in sorted({r['children'] for r in rs})},
        prefix_histogram={str(n):sum(r['correct_call_prefix']==n for r in rs)
            for n in sorted({r['correct_call_prefix'] for r in rs})})
        for mode in ('inline','token') if (rs:=[r for r in rows if r['mode']==mode])}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True)
    p.add_argument('--out',required=True);p.add_argument('--shared',type=int,choices=[0,1],required=True)
    p.add_argument('--count',type=int,default=64);a=p.parse_args()
    if not 1<=a.count<=64:p.error('count must be in 1..64')
    evaluate(a.checkpoint,a.data,a.out,bool(a.shared),a.count)
