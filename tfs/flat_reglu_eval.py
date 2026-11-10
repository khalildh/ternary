"""CPU parity and cost of the flat recurrent ReGLU network.

--per-family selects an explicitly reported, evenly spaced held-out subset;
zero runs the entire existing held-out corpus. No new training is performed.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time
import numpy as np
from . import actor_mid_data as D
from .actor_mid_eval import flat_teacher
from .arithmetic_circuits import load
from .flat_reglu import Network
from .lower_reglu import lower
from .lower_arithmetic import compare_runs
from .reglu_cpu import kernel
from .tensor_recurrence import Graph
from .recurrent_actor import Run
from .recurrent_actor_eval import state_hash,write_traces

BASE={};FLAT={}


def initialize(base,nets):
    global BASE,FLAT
    BASE={m:Graph.load(Path(base)/m) for m in ('inline','token','zero')}
    FLAT={m:Network.load(Path(nets)/m) for m in BASE};kernel()


def pair(case,mode,delta=0,trace=False,reverse=False):
    a=Run(BASE[mode],trace=trace);b=Run(FLAT[mode],trace=trace);runs=[a,b];seconds=[0.,0.]
    for r in runs:r.state['intervention_delta'][:]=delta
    for j in ([1,0] if reverse else [0,1]):
        start=time.perf_counter();runs[j].run(D.prompt(case),BASE[mode].meta['capacity']);seconds[j]=time.perf_counter()-start
    compare_runs(a,b);return a,b,seconds


def episode(job):
    family,index,case,mode=job;trace=index==0 and family in ('nested','chain')
    a,b,seconds=pair(case,mode,trace=trace,reverse=bool(index%2))
    row=dict(family=family,index=index,case=case,mode=mode,parity=True,
        correct=b.public_answer()==D.teacher(case,mode)[3] and bool(b.regs['halt']),
        exact_execution=b.tokens==flat_teacher(case,mode),positions=b.at,microticks=b.ticks,
        answer=b.public_answer(),forbidden_attention_nonzero=b.forbidden_nonzero,
        diagnostic_seconds=seconds,recurrent_state_sha256=state_hash(b.state),
        token_sha256=hashlib.sha256(np.asarray(b.tokens,'<i8').tobytes()).hexdigest())
    detail=dict(case=case,phases=b.phases,events=b.events,records=b.records) if trace else None
    return row,detail


def digest(path,names):
    h=hashlib.sha256()
    for name in names:
        with (Path(path)/name).open('rb') as f:
            for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()


def evaluate(base,data,out,circuits,nets=None,workers=2,per_family=0):
    if os.environ.get('TERN_DEVICE')!='cpu':raise ValueError('CPU required')
    if not 1<=workers<=4 or per_family<0:raise ValueError('Invalid sample/workers')
    out.mkdir(parents=True,exist_ok=True)
    if nets is None:
        nets=out/'networks';division=load(circuits)['div63'].program
        for mode in ('inline','token','zero'):
            lower(Graph.load(base/mode),division,progress=True).save(nets/mode)
    kernel()
    manifest=json.loads((data/'manifest.json').read_text());tasks=manifest['test_tasks']
    indices={k:(np.linspace(0,len(v)-1,min(per_family,len(v)),dtype=int).tolist() if per_family else list(range(len(v)))) for k,v in tasks.items()}
    jobs=[(k,i,tasks[k][i],m) for k,ii in indices.items() for i in ii for m in ('inline','token')]
    summary={k:{m:dict(total=0,correct=0,exact_execution=0,parity=0) for m in ('inline','token')} for k in tasks}
    traces={};completed=0
    with mp.get_context('spawn').Pool(workers,initializer=initialize,initargs=(str(base),str(nets))) as pool:
        with (out/'episodes.jsonl').open('w') as f:
            for row,trace in pool.imap(episode,jobs,chunksize=1):
                completed+=1;f.write(json.dumps(row)+'\n');f.flush();group=summary[row['family']][row['mode']]
                for k,v in dict(total=1,correct=int(row['correct']),exact_execution=int(row['exact_execution']),parity=1).items():group[k]+=v
                if trace:traces[row['family']+'_'+row['mode']]=trace
                if completed%16==0 or completed==len(jobs):print(f'{completed}/{len(jobs)} held-out pairs exact; {row["family"]}',flush=True)
    initialize(base,nets);print('Corpus complete',json.dumps(summary),flush=True)
    interventions=[]
    for i,case in enumerate(tasks['chain'][:16]):
        _,a,b,book,c=case
        for mode in ('inline','token'):
            old,new,_=pair(case,mode,delta=1)
            child=[t for t,o in zip(new.tokens,new.owners) if o==2]
            operand=child[:6]==D.leaf(a+b+1,c,book)
            follows=new.public_answer()==[D.encoded(a+b+1+c,book)] and bool(new.regs['halt'])
            assert operand and follows
            interventions.append(dict(case=case,mode=mode,parity=True,operand=operand,follows=follows))
        if (i+1)%4==0:print(f'{len(interventions)}/32 interventions exact',flush=True)
    disabled=[]
    for family in ('nested','chain'):
        for case in tasks[family][:4]:
            _,new,_=pair(case,'zero')
            disabled.append(dict(case=case,parity=True,correct=new.public_answer()==D.teacher(case,'inline')[3] and bool(new.regs['halt'])))
    frozen=[]
    for mode in ('inline','token'):
        _,b,_=pair(tasks['chain'][0],mode);before=state_hash(b.state)
        for _ in range(17):b.tick()
        assert before==state_hash(b.state);frozen.append(dict(mode=mode,extra_ticks=17,unchanged=True))
    print('Controls complete; beginning isolated timing',flush=True)
    cases=tasks['nested'][:2]+tasks['chain'][:2]
    for mode in ('inline','token'):pair(cases[0],mode)
    rng=np.random.default_rng(9532);timings=[];load_before=os.getloadavg()
    for repeat in range(2):
        for i in rng.permutation(len(cases)):
            for mode in rng.permutation(['inline','token']):
                _,b,seconds=pair(cases[i],str(mode),reverse=bool(rng.integers(2)))
                timings.append(dict(repeat=repeat,case=int(i),mode=str(mode),reference_seconds=seconds[0],
                    compiled_seconds=seconds[1],positions=b.at,microticks=b.ticks))
        print(f'Timing repeat {repeat+1}/2 complete',flush=True)
    timing={}
    for mode in ('inline','token'):
        rows=[r for r in timings if r['mode']==mode]
        timing[mode]={name:dict(seconds=sum(r[name+'_seconds'] for r in rows),median_ms=float(np.median([r[name+'_seconds'] for r in rows])*1000)) for name in ('reference','compiled')}
        timing[mode]['compiled_over_reference']=timing[mode]['compiled']['seconds']/timing[mode]['reference']['seconds'];timing[mode]['pairs']=len(rows)
    source_report=json.loads((base/'report.json').read_text()) if (base/'report.json').exists() else {}
    report=dict(device='cpu',gpu_used=False,training_updates=0,heldout_pairs=completed,available_pairs=2*sum(map(len,tasks.values())),
        sampling=dict(per_family=per_family,indices=indices,method='Evenly spaced deterministic indices, including both family endpoints.'),
        checkpoint_sha256=source_report.get('checkpoint_sha256'),dataset_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
        graphs={m:dict(reference_sha256=digest(base/m,('graph.json','constants.npz','initial.npz')),
            compiled_sha256=digest(nets/m,('network.json','weights.npz','initial.npz')),
            scalar_wires=FLAT[m].meta['scalar_wires'],scalar_gates=FLAT[m].meta['scalar_gates'],nonzero_trits=FLAT[m].meta['nonzero_trits'],
            reference_tensor_nodes=len(BASE[m].nodes),runtime_opcodes=FLAT[m].meta['runtime_opcodes'],
            packed_state_bytes=sum(v.nbytes for v in FLAT[m].initial.values()),flat_state_bytes=len(FLAT[m].program['fw'])*8,
            weight_array_bytes=sum(v.nbytes for v in FLAT[m].program.values())) for m in BASE},
        summary=summary,interventions=interventions,disabled_port=disabled,frozen=frozen,
        timing=dict(summary=timing,raw=timings,load_before=load_before,load_after=os.getloadavg(),system=platform.platform(),
            threads={k:os.environ.get(k) for k in ('TERN_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
            method='Warm single-process paired free generation; randomized order seed9532; construction excluded; equal diagnostics; 8 pairs per mode; corpus pool closed.'),
        limitations=['Bounded d128/four-block, depth2 serial actors, one addition skill, 160-token cache.',
            'The reported run may be a held-out subset; selected indices and full available corpus size are explicit.',
            'Generic checked int64 sparse affine/ReGLU evaluation, fixed state feedback and storage remain physical execution.',
            'Shapes/static indices are wiring; cache cast distribution uses the compiled 0/1 phase/slot write enables.',
            'Signed-magnitude arithmetic excludes INT64_MIN; rounded-shift intermediates must fit int64, as in the source toy.',
            'No GPU or retraining; no production-model or full-skill-set claim.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');write_traces(out/'traces.jsonl',traces)
    print(json.dumps(dict(pairs=completed,timing=timing)),flush=True);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('base','data','out','circuits'):p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--nets',type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--per-family',type=int,default=0)
    a=p.parse_args();evaluate(a.base,a.data,a.out,a.circuits,a.nets,a.workers,a.per_family)
