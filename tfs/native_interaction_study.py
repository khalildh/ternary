"""CPU factorial and matched-run rescue study on the exported native agent."""
from array import array
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
from .exported_reglu import ExportedNetwork
from .native_value_intervention import InterventionProgram
from .native_agent_discovery import (case_key,write,flat_state,result,execute,decode)
from .native_agent_confirmation import header_query
from .native_agent_discovery_report import book_margin,prefix,question_numbers
from .reglu_export_runtime import Program,sha
from .recurrent_actor import Run
from . import actor_mid_data as D


class Trace:
    def __init__(self,path):
        self.path=Path(path);self.meta=json.loads((self.path/'trace.json').read_text());self.result=self.meta['result']
        self.case=self.result['case'];self.T=self.meta['ticks'];self.contexts=np.array(self.meta['contexts'],np.int64)
        self.states=np.load(self.path/'states.npy',mmap_mode='r');self.query=self.meta['query']


class Network(ExportedNetwork):
    def __init__(self,native,boundaries):
        super().__init__(native);self.program=InterventionProgram(native);self.program.components=[]
        self.boundaries=json.loads(Path(boundaries).read_text());self.capture_ticks=set();self.capture_ids=[]
        self.configure()

    def configure(self,exp=None,donor=None,capture=False,reference=None):
        self.exp=exp or {};self.reference=reference;self.tick=0;self.hash=hashlib.sha256();self.raw_checked=0
        self.counts=np.zeros((0,3),np.uint64);self.changed_by_tick=[];self.executed_tick_ids=[];self.captures={}

    def scalar(self,flat,key):return int(flat[self.layout[key]['start']])

    def set_query(self,q):
        self.query=q;self.capture_ticks=set(range(q['tick'],q['tick']+5));g=self.boundaries['groups'];ports=self.boundaries['ports']
        inputs={}
        for name,h,slot in [('book',0,q['book_slot']),('context',3,q['query_slot'])]:
            inputs[name]=dict(pw=[ports['pw'][h][slot]],probability=[ports['probs'][h][slot]],scale=[ports['VS'][slot][h]],value=ports['VT'][slot][h])
        ids={w for d in g.values() for w in d['wires']}
        ids.update(w for d in inputs.values() for a in d.values() for w in a)
        ids.update(ports.get('input_norm',[]))
        self.capture_ids=sorted(ids);self.capture_index={w:i for i,w in enumerate(self.capture_ids)};self.inputs=inputs
        assert len(ids)<=self.program.maximum

    def step(self,flat):
        self.last_context=tuple(self.scalar(flat,k) for k in ('phase','at','ctx_owner','ctx_address'))
        self.tick+=1;self.executed_tick_ids.append(self.tick);e=self.exp
        p=self.layout['logits'];self.last_logits=flat[p['start']:p['stop']].tolist()
        active=self.tick in e.get('ticks',[]) and self.last_context[0]==e.get('phase',1)
        patches=e.get('patches',[]) if active else []
        self.program.configure(patches);self.program.capture_wires=self.capture_ids if self.tick in self.capture_ticks else []
        data=array('q');data.frombytes(np.ascontiguousarray(flat,dtype=np.int64).tobytes())
        output=np.frombuffer(self.program.step(data),np.int64).copy()
        self.changed_by_tick.append(len(patches));self.hash.update(output.astype('<i8').tobytes())
        if self.reference:
            np.testing.assert_array_equal(output,np.frombuffer(self.reference.step(data),np.int64));self.raw_checked+=len(output)
        if self.tick in self.capture_ticks:
            vals=self.program.captured_values
            take=lambda ids:[int(vals[self.capture_index[w]]) for w in ids]
            self.captures[str(self.tick)]=dict(groups={k:take(d['wires']) for k,d in self.boundaries['groups'].items()},
                inputs={k:{n:take(ids) for n,ids in d.items()} for k,d in self.inputs.items()},
                probes={'input_norm':take(self.boundaries['ports'].get('input_norm',[]))},
                input_x=flat[self.layout['x']['start']:self.layout['x']['stop']].tolist(),
                phase=self.last_context[0],output_sha256=hashlib.sha256(output.astype('<i8').tobytes()).hexdigest())
        return output


def clean_row(row):
    row['value_replacements_by_executed_tick']=row.pop('changed_by_tick')
    for k in ('changed_branch_decisions','branch_profile'):row.pop(k,None)
    row['intervention_semantics']='Native completed-assignment value replacement; no boolean replay.'
    return row


def baseline(net,case,path,plain):
    path=Path(path)
    if (path/'trace.json').exists():
        t=Trace(path)
        if t.case!=case or t.meta['manifest_sha256']!=sha(net.program.directory/'manifest.json'):raise ValueError('trace identity')
        return t
    path.mkdir(parents=True,exist_ok=True);net.capture_ticks=set();net.configure(reference=plain);run=Run(net)
    prompt=D.prompt(case);run.state['p'][:len(prompt)]=prompt;run.state['prompt_length'][:]=len(prompt);run.state['budget'][:]=net.meta['capacity']
    states=[];contexts=[];steps=[];decisions=[];start=time.perf_counter()
    for _ in range(net.meta['capacity']*net.meta['ticks_per_token']+1):
        flat=flat_state(run);assert flat.min()>=-(1<<31) and flat.max()<(1<<31);states.append(flat.astype(np.int32))
        obs=run.tick();contexts.append(net.last_context);steps.append((len(run.records),len(run.events),len(decisions)))
        if obs['begin'][0]:decisions.append(dict(tick=run.ticks,at=int(run.state['ctx_address'][0]),owner=int(run.state['ctx_owner'][0]),token=int(run.state['ctx_token'][0]),forced=bool(run.state['ctx_forced'][0]),logits=net.last_logits))
        if obs['stopped'][0]:break
    row=clean_row(result(run,net,case,None,time.perf_counter()-start,decisions));assert row['halted'] and not row['fault']
    from types import SimpleNamespace
    q=header_query(SimpleNamespace(result=row,contexts=np.array(contexts)))
    if q is None or q['query_token']!=D.BOS:raise ValueError('requires root plain child header')
    np.save(path/'states.npy',np.asarray(states));meta=dict(result=row,contexts=contexts,steps=steps,ticks=run.ticks,query=q,manifest_sha256=sha(net.program.directory/'manifest.json'))
    write(path/'trace.json',meta);trace=Trace(path)
    net.set_query(q);net.configure()
    for i in range(q['tick']-1,q['tick']+4):
        net.tick=i;net.step(trace.states[i].astype(np.int64))
    write(path/'query_capture.json',net.captures)
    return trace


def run_job(job):
    net=WORKER;trace=Trace(job['trace']);net.set_query(trace.query)
    # Capture entire affected query cycle. A convergence shortcut must not skip
    # measured intermediates; ordinary pre-intervention prefix reuse is exact.
    row=clean_row(execute(net,trace,None,job['experiment'],convergence=False))
    row['captures']=net.captures;row['job']=job;row['query']=trace.query
    query_values=net.captures.get(str(trace.query['tick']),{}).get('groups',{})
    if query_values:
        maximum=max(abs(v) for v in query_values['attended']);m=query_values['qmax'][0]
        rounding_input=maximum*((127<<32)//max(1,m))+(1<<31)
        row['quant_rounding_domain']=dict(input_max=rounding_input,exclusive_bound=1<<40,valid=rounding_input<(1<<40))
    target=next((r for r in row['records'] if r['at']==trace.query['at']),None)
    row['target_header_token']=None if target is None else target['token']
    row['target_header_is_book']=bool(target and target['token'] in (D.BOOK_A,D.BOOK_B))
    at=trace.query['at'];row['book_margin']=book_margin(row,at);row['clean_book_margin']=book_margin(trace.result,at)
    row['prefix_aligned']=prefix(row,at)==prefix(trace.result,at)
    row['question_numbers_preserved']=question_numbers(row)==question_numbers(trace.result)
    row['skill_events_preserved']=row['skill_events']==trace.result['skill_events']
    write(job['out'],row)
    return dict(out=job['out'],margin=row['book_margin'],answer=row['answer'],error=row['error'],seconds=row['seconds'])


def init_worker(native,boundaries):
    global WORKER
    WORKER=Network(native,boundaries)


def run_jobs(jobs,native,boundaries,workers=4):
    for j in jobs:
        if Path(j['out']).exists() and json.loads(Path(j['out']).read_text())['job']!=j:raise ValueError('job identity')
    pending=[j for j in jobs if not Path(j['out']).exists()]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,initargs=(native,boundaries)) as pool:
        for f in as_completed([pool.submit(run_job,j) for j in pending]):print(json.dumps(f.result()),flush=True)


def job(trace,root,label,patches):
    return dict(trace=str(trace.path),out=str(Path(root)/case_key(trace.case)/(label+'.json')),
        experiment=dict(mode='native-value',phase=1,ticks=[trace.query['tick']],patches=sorted([int(w),int(v)] for w,v in patches),label=label))


def source_patches(trace,boundaries,condition):
    pw=boundaries['ports']['pw'];q=trace.query
    return ([(pw[0][q['book_slot']],0)] if 'B' in condition else [])+([(pw[3][q['query_slot']],0)] if 'C' in condition else [])


def factorial_jobs(root,cases):
    root=Path(root);b=json.loads((root/'boundaries.json').read_text());jobs=[]
    for case in cases:
        trace=Trace(root/'traces'/case_key(case))
        for cond in ('N','B','C','BC'):
            jobs.append(job(trace,root/'factorial',cond,source_patches(trace,b,cond)))
    return jobs


def matched_jobs(root,cases,candidates,conditions=('BC',),folder='rescue'):
    root=Path(root);b=json.loads((root/'boundaries.json').read_text());jobs=[]
    for case in cases:
        t=Trace(root/'traces'/case_key(case));k=case_key(case);tick=str(t.query['tick'])
        baseline_capture=json.loads((root/'factorial'/k/'N.json').read_text())['captures'][tick]['groups']
        for cond in conditions:
            changed=json.loads((root/'factorial'/k/(cond+'.json')).read_text())['captures'][tick]['groups']
            for candidate in candidates:
                wires=b['groups'][candidate]['wires']
                for direction in ('rescue','reproduce','sham'):
                    if direction=='sham' and cond!=conditions[0]:continue
                    source=baseline_capture if direction in ('rescue','sham') else changed
                    patches=source_patches(t,b,cond) if direction=='rescue' else []
                    patches+=list(zip(wires,source[candidate]))
                    jobs.append(job(t,root/folder,f'{cond}-{candidate}-{direction}',patches))
    return jobs


def prepare_one(args):
    root,case,plain=args;net=Network(str(Path(root)/'native'),str(Path(root)/'boundaries.json'))
    t=baseline(net,case,Path(root)/'traces'/case_key(case),Program(plain));return dict(case=case,correct=t.result['correct'],ticks=t.T,query=t.query)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['baselines','jobs','factorial','rescue'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',required=True,help='JSON list of cases')
    p.add_argument('--plain');p.add_argument('--jobs');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--candidates',default='qmax,qcodes,qscale,quant,projected,residual,norm,ffn_input,ffn_codes,block')
    p.add_argument('--conditions',default='BC');p.add_argument('--folder',default='rescue')
    a=p.parse_args();cases=json.loads(Path(a.cases).read_text())
    if a.action=='baselines':
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            for row in pool.map(prepare_one,[(str(a.root),c,a.plain) for c in cases]):print(json.dumps(row),flush=True)
        return
    jobs=json.loads(Path(a.jobs).read_text()) if a.action=='jobs' else factorial_jobs(a.root,cases) if a.action=='factorial' else matched_jobs(a.root,cases,a.candidates.split(','),a.conditions.split(','),a.folder)
    if a.action!='jobs':write(a.root/(a.folder+'-jobs.json' if a.action=='rescue' else 'factorial-jobs.json'),jobs)
    run_jobs(jobs,str(a.root/'native'),str(a.root/'boundaries.json'),a.workers)


if __name__=='__main__':main()
