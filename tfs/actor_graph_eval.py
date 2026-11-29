"""Free mixed-skill actor chains and compiled recurrence parity, integer CPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from tern import intref_hybrid_decode as HD
from triadic.step_loops import integer_matmuls
from . import actor_mid_data as D
from .actor_graph_curriculum import V, prompt, requests, root_doc
from .actor_long_chains import checkpoint_hash, summarize
from .actor_mid import Clock as ActorClock, Skill
from .region import Nets as Actors
from .compiled_clock import Clock, Nets, export
from .recurrent_actor import compile_graph, export_phase, Run, compare
from .tensor_recurrence import OPS


def final_files(case):
    files={};value=case['start']
    for s in case['steps']:
        if s['skill']=='fs':
            if s['op']=='write':files[s['right']]=value
            elif s['op']=='delete':files.pop(value,None)
        value=s['value']
    return files


def outcome(clock,case,mode,error=None):
    want=requests(case)
    actual=[[t for t,o in zip(clock.tokens,clock.owners) if o==owner][:6]
            for owner in range(1,clock.state['serial']+1)]
    matched=0
    for x,y in zip(actual,want):
        if x!=y:break
        matched+=1
    answer=clock.public_answer();expected=[D.encoded(case['steps'][-1]['value'],case['book'])]
    halted=bool(clock.state['halt']);events=clock.events
    event_ok=len(events)==case['length'] and all(e['owner']==i+1 and e['result']==case['steps'][i]['value']
        for i,e in enumerate(events))
    state=dict(zip(clock.skill.state_names,map(int,clock.skill_state)))
    files={i:state[f'fs_data{i}'] for i in range(4) if state[f'fs_present{i}']}
    return dict(case=case,requested_calls=case['length'],children=clock.state['serial'],
        valid_skill_events=len(events),correct_call_prefix=matched,
        correct_ordered_requests=actual==want,actual_requests=actual,events=events,
        answer=answer,expected=expected,answer_correct=answer==expected,filesystem=files,
        expected_filesystem=final_files(case),filesystem_correct=files==final_files(case),
        halted=halted,complete_chain=actual==want and event_ok and answer==expected and halted
            and files==final_files(case) and error is None,
        exact_execution=clock.tokens==root_doc(case,mode,flat=True)[0],tokens=len(clock.tokens),
        forbidden_attention=clock.forbidden_nonzero,error=error)


def evaluate(checkpoint,data,out,shared,count=64,parity=True):
    checkpoint,data,out=Path(checkpoint),Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    before=checkpoint_hash(checkpoint)
    cfg,params=HD.load_params(checkpoint);actors=Actors(data/'actors',V);skill=Skill(data)
    if shared:
        for name,value in params.items():
            if name.split('.')[0].isdigit():assert np.array_equal(value,params['0.'+name.split('.',1)[1]])
    groups=json.loads((data/'manifest.json').read_text())['test_tasks']
    rows=[];controls=[];graph_sizes={};old=OPS['matmul']
    try:
        with integer_matmuls() as counts:
            OPS['matmul']=np.matmul
            with (out/'episodes.jsonl').open('w') as f:
                for length,group in groups.items():
                    for i,case in enumerate(group[:count]):
                        for mode in ('inline','token'):
                            clock=ActorClock(cfg,params,actors,skill,mode,capacity=512,registry=False)
                            error=None
                            try:clock.run(prompt(case),limit=512)
                            except ValueError as exc:error=str(exc)
                            row=dict(model='shared' if shared else 'control',mode=mode,index=i,
                                     **outcome(clock,case,mode,error))
                            assert row['forbidden_attention']==0
                            rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                    print(length,summarize([r for r in rows if r['requested_calls']==int(length)]),flush=True)
            if parity:
                nets=Nets(export(out/'clock',capacity=512,vocabulary=V));phase=export_phase(out/'phase',512,vocabulary=V)
                for mode in ('inline','token'):
                    graph=compile_graph(cfg,params,actors,skill,nets,phase,mode,toy_only=False,
                                        shared_layer=0 if shared else None)
                    graph_sizes[mode]=dict(constants_bytes=sum(a.nbytes for a in graph.constants.values()),
                        recurrent_state_bytes=sum(a.nbytes for a in graph.initial.values()))
                    for length,group in groups.items():
                        case=group[0]
                        reference=Clock(cfg,params,actors,skill,nets,mode,registry=False,trace=True)
                        compiled=Run(graph,trace=True)
                        reference.run(prompt(case),512);compiled.run(prompt(case),512);compare(reference,compiled)
                        controls.append(dict(kind='free_compiled_parity',calls=int(length),mode=mode,exact=True))
                    case=groups['16'][0];tape=root_doc(case,mode,flat=True)[0]
                    reference=Clock(cfg,params,actors,skill,nets,mode,registry=False,trace=True)
                    compiled=Run(graph,trace=True)
                    reference.run(tape,len(tape));compiled.run(tape,len(tape));compare(reference,compiled)
                    assert compiled.regs['serial']==16 and compiled.regs['halt'] and len(compiled.events)==16
                    assert compiled.public_answer()==[D.encoded(case['steps'][-1]['value'],case['book'])]
                    controls.append(dict(kind='supplied_trace_infrastructure',calls=16,mode=mode,exact=True,
                                         filesystem=final_files(case),tokens=len(tape)))
            result=dict(shared=shared,checkpoint_sha256=before,checkpoint_unchanged=before==checkpoint_hash(checkpoint),
                summary={str(n):summarize([r for r in rows if r['requested_calls']==int(n)]) for n in groups},
                controls=controls,graph_sizes=graph_sizes,integer_matmuls=counts['matmuls'],episodes=len(rows),
                independent_parameters=sum(v.size for n,v in params.items() if not n.endswith('.e') and
                    (not shared or not n.split('.')[0].isdigit() or n.startswith('0.'))))
    finally:OPS['matmul']=old
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result


def training_fit(checkpoint,data,out):
    """Fixed training-set probe, deliberately separate from held-out success."""
    import copy
    from tern import intref_hybrid as H
    data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg,params=HD.load_params(checkpoint);result={}
    with integer_matmuls():
        for size in (16,32,64,128):
            tokens=np.load(data/f'b{size}.tokens.npy',mmap_mode='r')
            targets=np.load(data/f'b{size}.targets.npy',mmap_mode='r')
            shifts=np.load(data/f'b{size}.shifts.npy',mmap_mode='r')
            pairs=np.random.default_rng(919+size).choice(len(tokens)//2,16,replace=False)
            ids=np.array([[2*i,2*i+1] for i in pairs]).reshape(-1)
            c=copy.copy(cfg);c.B=len(ids);c.T=size;c.N=c.B*c.T
            trainer=H.Trainer(c,params);tg=targets[ids].reshape(-1)
            f=trainer.forward(tokens[ids].reshape(-1),tg,latent={1:shifts[ids].reshape(-1,c.D)})
            loss=f['loss'].reshape(c.B,size);pred=f['logits'].argmax(-1).reshape(c.B,size)
            tgt=tg.reshape(c.B,size);keep=tgt>=0
            result[str(size)]={mode:dict(rows=16,loss=float(loss[j::2].sum())/65536/int(keep[j::2].sum()),
                correct=int(((pred[j::2]==tgt[j::2])&keep[j::2]).sum()),targets=int(keep[j::2].sum()),
                exact_rows=int(np.all((pred[j::2]==tgt[j::2])|~keep[j::2],axis=1).sum()))
                for j,mode in enumerate(('inline','token'))}
    (out/'training-fit.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True)
    p.add_argument('--out',required=True);p.add_argument('--shared',type=int,choices=[0,1],required=True)
    p.add_argument('--count',type=int,default=64);p.add_argument('--no-parity',action='store_true')
    p.add_argument('--fit-only',action='store_true');a=p.parse_args()
    if not 1<=a.count<=64:p.error('count must be 1..64')
    if a.fit_only:training_fit(a.checkpoint,a.data,a.out)
    else:evaluate(a.checkpoint,a.data,a.out,bool(a.shared),a.count,not a.no_parity)
