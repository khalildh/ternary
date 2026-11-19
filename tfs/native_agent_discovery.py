"""Resumable, CPU-only whole-program predicate discovery on the native agent.

Source predicates are replayed, not numerical activations. Clean feedback states
may be cached to skip an unchanged prefix. Confirmation cases are fixed before
the screen; full native baselines check every output against the plain export.
"""
import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from . import actor_mid_data as D
from .exported_reglu import ExportedNetwork
from .native_agent_survey import SurveyProgram
from .native_agent_study import compare,token_name
from .recurrent_actor import Run
from .reglu_export_runtime import Program,sha


def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)


def case_key(case):return hashlib.sha256(json.dumps(list(case)).encode()).hexdigest()[:16]


def select_protocol():
    _,tasks=D.cases();seed='native-code-discovery-20261119'
    used=set();pairs={}
    for stage,families in [('screen',('delegate','chain')),
                           ('confirm',('leaf','delegate','nested','deep','chain','siblings'))]:
        for family in families:
            candidates=sorted(tasks[family],key=lambda c:hashlib.sha256((seed+stage+json.dumps(c)).encode()).digest())
            available=[c for c in candidates if tuple(c[1:3]) not in used]
            own=available[0]
            # Different book and first sum, disjoint ordered operand pairs.
            donor=next(c for c in available if c[3]!=own[3] and c[1]+c[2]!=own[1]+own[2] and c[1:3]!=own[1:3])
            used.update((tuple(own[1:3]),tuple(donor[1:3])))
            pairs[f'{stage}/{family}']=dict(own=list(own),donor=list(donor))
    return dict(format='native-code-discovery-protocol-v1',pairs=pairs,
        selection='SHA-256 ordering, seed '+seed+'; ordered first-operand pairs disjoint across screen/confirmation tasks and donors.',
        coverage='All source predicate components with at least one emitted statement, each crossed with all six phases. Empty provenance labels are excluded.',
        primary='Boolean-donor replay on each component/phase over a whole conversation. Identical donor predicates are exact no-ops by induction and are recorded without replay.',
        controls='Plain-export parity on every natural tick; self-donor replay of all components; stage-disjoint confirmation pairs. Prefix caching must match a full fresh rerun on a changed trajectory.',
        ranking='Completed answer changes first, then aligned root-answer margin loss >=0.25. Faults, lost donor alignment and truncated runs are reported separately, not counted as mechanisms.',
        localization='Up to six screen leads: test individual token positions, then bisect source-statement ranges at causal positions, with bounded budgets. Joint effects or exhausted budgets are retained, never called single-predicate mechanisms.',
        confirmation='Freeze a hypothesis and semantic timing rule from discovery before running the six confirmation pairs. Confirm scoped predictions, reject failures; no changing a hypothesis to fit confirmation outcomes.',
        novelty_exclusions=['Skill result after block 2 and sum/book separation through blocks 3/4.',
            'Block-2 operand value code and OOD aliasing into 0..15.',
            'Book at BOOK/+ in block-4 K/V, FFN4 code interaction.',
            'Returned-result relay through the root DONE block-2 value row.',
            'Compiled actor ownership/depth/copy/halting rules and the pilot result-projection dependence.'],
        limits='One trained toy/checkpoint; interventions can be off-distribution. New mechanisms are not guaranteed. Report nulls and known-mechanism rediscoveries honestly.')


class Network(ExportedNetwork):
    def __init__(self,directory):
        super().__init__(directory);self.program=SurveyProgram(directory)
        self.reference=None;self.exp={};self.donor=None;self.tick=0;self.capture=False
        self.raw_checked=0;self.hash=hashlib.sha256();self.counts=np.zeros((self.program.ng,3),np.uint64)
        self.last_context=None;self.last_logits=None;self.changed_by_tick=[];self.executed_tick_ids=[]

    def configure(self,exp=None,donor=None,capture=False,reference=None):
        self.exp=exp or {};self.donor=donor;self.capture=capture;self.reference=reference
        self.tick=0;self.raw_checked=0;self.hash=hashlib.sha256();self.counts[:]=0;self.changed_by_tick=[];self.executed_tick_ids=[]

    def scalar(self,flat,key):return int(flat[self.layout[key]['start']])

    def step(self,flat):
        context=tuple(self.scalar(flat,k) for k in ('phase','at','ctx_owner','ctx_address'))
        self.last_context=context;self.tick+=1;self.executed_tick_ids.append(self.tick);e=self.exp
        p=self.layout['logits'];self.last_logits=flat[p['start']:p['stop']].tolist()
        active=bool(e) and (e.get('phase') is None or context[0]==e['phase'])
        if e.get('ticks') is not None:active=active and self.tick in e['ticks']
        if e.get('role') is not None:
            role=e['role'];token=self.scalar(flat,'ctx_token');owner=self.scalar(flat,'ctx_owner')
            active=active and (role.get('owner') is None or (owner==0)==(role['owner']=='root'))
            active=active and (role.get('tokens') is None or token in role['tokens'])
        if active and e['mode']=='replay':
            i=self.tick-1
            if self.donor is None or i>=self.donor.T or context!=tuple(map(int,self.donor.contexts[i])):
                raise ValueError('donor execution context does not align')
            self.program.configure(e['components'],mode='replay',donor=self.donor.bits[i],window=e.get('window'),capture=self.capture)
        elif active:self.program.configure(e['components'],mode=e['mode'],window=e.get('window'),capture=self.capture)
        else:self.program.configure(capture=self.capture)
        # A bulk native-endian copy avoids a Python int conversion for each scalar.
        data=array('q');data.frombytes(np.ascontiguousarray(flat,dtype=np.int64).tobytes())
        try:output=self.program.step(data)
        finally:
            counts=np.frombuffer(self.program.counts,dtype=np.uint64).reshape(-1,3)
            self.counts+=counts;self.changed_by_tick.append(int(counts[:,2].sum()))
        result=np.frombuffer(output,dtype=np.int64).copy();self.hash.update(result.astype('<i8').tobytes())
        if self.reference:
            np.testing.assert_array_equal(result,np.frombuffer(self.reference.step(data),dtype=np.int64))
            self.raw_checked+=len(result)
        return result


def flat_state(run):return np.concatenate([np.asarray(v,np.int64).ravel() for v in run.state.values()])


def decode(net,flat):
    return {k:flat[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in net.layout.items()}


def result(run,net,case,error,seconds,decisions):
    answer=run.public_answer();halted=bool(run.regs['halt']);fault=int(run.state['fault'][0])
    actors=[dict(owner=o,transcript=[token_name(t) for t,w in zip(run.tokens,run.owners) if w==o],
                 published=[token_name(t) for t in run.public_answer(o)]) for o in sorted(set(run.owners))]
    return dict(case=list(case),experiment=net.exp or dict(mode='natural'),answer=[token_name(t) for t in answer],
        expected=[token_name(t) for t in D.teacher(case,'inline')[3]],
        correct=not error and halted and not fault and answer==D.teacher(case,'inline')[3],halted=halted,fault=fault,error=error,
        truncated=not error and not halted and not fault,ticks=run.ticks,executed_ticks=len(net.changed_by_tick),seconds=seconds,
        actors=actors,actor_count=len(actors),delegation_requests=run.tokens.count(D.ASK),skill_events=run.events,
        records=run.records,decision_logits=decisions,changed_branch_decisions=int(net.counts[:,2].sum()),
        changed_by_tick=net.changed_by_tick,branch_profile={c:dict(zip(('evaluations','positive','changed'),map(int,net.counts[i]))) for i,c in enumerate(net.program.components)},
        executed_tick_ids=net.executed_tick_ids,profile_scope='Directly executed ticks only; cached unchanged stretches are excluded.',
        raw_values_checked=net.raw_checked,raw_output_sha256=net.hash.hexdigest(),
        final_state_sha256=hashlib.sha256(b''.join(v.tobytes() for v in run.state.values())).hexdigest())


class Trace:
    def __init__(self,path):
        self.path=Path(path);self.meta=json.loads((self.path/'trace.json').read_text());self.T=self.meta['ticks']
        self.states=np.load(self.path/'states.npy',mmap_mode='r')
        self.bits=np.load(self.path/'predicates.npy',mmap_mode='r')
        self.contexts=np.array(self.meta['contexts'],np.int64)
        self.result=self.meta['result'];self.case=self.result['case']


def baseline(net,case,path,original):
    path=Path(path)
    if (path/'trace.json').exists():
        cached=Trace(path)
        if cached.case!=list(case) or cached.meta['manifest_sha256']!=sha(net.program.directory/'manifest.json'):
            raise ValueError('baseline cache identity')
        return cached
    path.mkdir(parents=True,exist_ok=True)
    net.configure(capture=True,reference=original);run=Run(net)
    prompt=D.prompt(case);run.state['p'][:len(prompt)]=prompt
    run.state['prompt_length'][:]=len(prompt);run.state['budget'][:]=net.meta['capacity']
    bound=net.meta['capacity']*net.meta['ticks_per_token']+1
    states=np.lib.format.open_memmap(path/'states.full.npy',mode='w+',dtype=np.int32,shape=(bound,net.program.nf))
    bits=np.lib.format.open_memmap(path/'predicates.full.npy',mode='w+',dtype=np.uint8,shape=(bound,net.program.capture_bytes))
    contexts=[];decisions=[];steps=[];start=time.perf_counter()
    for t in range(bound):
        flat=flat_state(run)
        if flat.min()<-(1<<31) or flat.max()>=(1<<31):raise ValueError('baseline state exceeds exact int32 cache')
        states[t]=flat
        obs=run.tick();contexts.append(net.last_context);bits[t]=np.frombuffer(net.program.decisions,np.uint8)
        steps.append((len(run.records),len(run.events),len(decisions)))
        if obs['begin'][0]:decisions.append(dict(tick=run.ticks,at=int(run.state['ctx_address'][0]),owner=int(run.state['ctx_owner'][0]),
            token=int(run.state['ctx_token'][0]),forced=bool(run.state['ctx_forced'][0]),logits=net.last_logits))
        if obs['stopped'][0]:break
    if not obs['stopped'][0]:raise ValueError('baseline did not stop')
    if run.state['fault'][0]:raise ValueError('baseline fault')
    record=result(run,net,case,None,time.perf_counter()-start,decisions)
    np.save(path/'states.npy',states[:run.ticks]);np.save(path/'predicates.npy',bits[:run.ticks])
    del states,bits
    (path/'states.full.npy').unlink();(path/'predicates.full.npy').unlink()
    write(path/'trace.json',dict(ticks=run.ticks,contexts=contexts,steps=steps,result=record,
        manifest_sha256=sha(net.program.directory/'manifest.json')))
    return Trace(path)


def execute(net,own,donor,experiment,reuse=True,convergence=True):
    if own.meta['manifest_sha256']!=sha(net.program.directory/'manifest.json'):raise ValueError('trace program identity')
    if donor and donor.meta['manifest_sha256']!=own.meta['manifest_sha256']:raise ValueError('donor identity')
    net.configure(experiment,donor=donor);run=Run(net);begin=0
    eligible=[i for i,c in enumerate(own.contexts) if (experiment.get('phase') is None or c[0]==experiment['phase'])
              and (experiment.get('ticks') is None or i+1 in experiment['ticks'])]
    if reuse and eligible:begin=eligible[0]
    run.state=decode(net,own.states[begin].astype(np.int64));run.ticks=begin;net.tick=begin
    decisions=copy.deepcopy([d for d in own.result['decision_logits'] if d['tick']<=begin])
    if begin:
        nr,ne,_=own.meta['steps'][begin-1]
        run.records=copy.deepcopy(own.result['records'][:nr]);run.events=copy.deepcopy(own.result['skill_events'][:ne])
    error=None;start=time.perf_counter();skipped=0
    try:
        while run.ticks<net.meta['capacity']*net.meta['ticks_per_token']+1:
            obs=run.tick()
            if obs['begin'][0]:decisions.append(dict(tick=run.ticks,at=int(run.state['ctx_address'][0]),owner=int(run.state['ctx_owner'][0]),
                token=int(run.state['ctx_token'][0]),forced=bool(run.state['ctx_forced'][0]),logits=net.last_logits))
            if obs['stopped'][0]:break
            t=run.ticks
            if convergence and t<own.T and np.array_equal(flat_state(run),own.states[t]):
                # Equal complete recurrent state implies equal execution until
                # the next scheduled intervention. Preserve all earlier records,
                # then append only the baseline observations from that interval.
                next_i=next((i for i in eligible if i>=t),own.T-1)
                next_i=min(next_i,own.T-1)
                if next_i>t:
                    nr,ne,_=own.meta['steps'][t-1];nr2,ne2,_=own.meta['steps'][next_i-1]
                    run.records.extend(copy.deepcopy(own.result['records'][nr:nr2]))
                    run.events.extend(copy.deepcopy(own.result['skill_events'][ne:ne2]))
                    decisions.extend(copy.deepcopy([d for d in own.result['decision_logits'] if t<d['tick']<=next_i]))
                    run.state=decode(net,own.states[next_i].astype(np.int64))
                    skipped+=next_i-t;run.ticks=next_i;net.tick=next_i
    except (ValueError,ArithmeticError) as exc:error=str(exc)
    row=result(run,net,own.case,error,time.perf_counter()-start,decisions)
    row.update(prefix_ticks_reused=begin,converged_ticks_reused=skipped,
               execution_engine='native-exact-convergence-v1',effect=compare(own.result,row))
    row['margin_effect']=margin_effect(own.result,row)
    return row


def margin_effect(clean,changed):
    roots=[r for r in clean['records'] if r['owner']==0]
    pubs=[i for i,r in enumerate(roots) if r['token']==D.PUBLISH]
    if not pubs:return None
    positions=[r for r in roots[pubs[-1]+1:] if r['token']!=D.RET]
    if not positions:return None
    by_at={d['at']:d for d in changed['decision_logits']};original={d['at']:d for d in clean['decision_logits']}
    losses=[]
    for r in positions:
        at=r['at'];token=r['token']
        if at not in by_at or at not in original:return None
        if by_at[at]['forced'] or original[at]['forced']:return None
        before=[(q['token'],q['owner'],q['state']) for q in clean['records'] if q['at']<at]
        after=[(q['token'],q['owner'],q['state']) for q in changed['records'] if q['at']<at]
        if before!=after:return None
        def margin(d):return d['logits'][token]-max(v for i,v in enumerate(d['logits']) if i!=token)
        a,b=margin(original[at]),margin(by_at[at]);losses.append(dict(at=at,clean=a,changed=b,relative_loss=(a-b)/max(1,abs(a))))
    return dict(tokens=losses,max_relative_loss=max(v['relative_loss'] for v in losses))


def live_units(own,donor,net):
    if own.T!=donor.T or not np.array_equal(own.contexts,donor.contexts):raise ValueError('clean donor schedules differ')
    tags=np.frombuffer(net.program.tags,np.uint8);counts=np.zeros((6,net.program.ng),np.int64)
    for i,context in enumerate(own.contexts):
        different=np.unpackbits(np.bitwise_xor(own.bits[i],donor.bits[i]),bitorder='little',count=len(tags)).astype(bool)
        counts[int(context[0])]+=np.bincount(tags[different],minlength=net.program.ng)[:net.program.ng]
    population=np.bincount(tags[tags!=255],minlength=net.program.ng)
    return [dict(component=c,phase=p,source_branches=int(population[g]),different_predicates=int(counts[p,g]))
            for g,c in enumerate(net.program.components) if population[g] for p in range(6)]


WORKER=None
def init_worker(exported):
    global WORKER
    try:os.nice(10)
    except OSError:pass
    WORKER=Network(exported)


def work(job):
    own=Trace(job['own']);donor=Trace(job['donor']) if job.get('donor') else None
    row=execute(WORKER,own,donor,job['experiment'],reuse=job.get('reuse',True),convergence=job.get('convergence',True))
    row['job']=job;write(job['out'],row)
    return dict(out=job['out'],correct=row['correct'],answer=row['answer'],error=row['error'],
                answer_changed=row['effect']['answer_changed'],margin=row['margin_effect'],seconds=row['seconds'])


def run_jobs(jobs,exported,workers=4):
    if not 1<=workers<=4:raise ValueError('workers must be in 1..4')
    for job in jobs:
        path=Path(job['out'])
        if path.exists() and json.loads(path.read_text()).get('job')!=job:raise ValueError('existing experiment identity')
    pending=[j for j in jobs if not Path(j['out']).exists()]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker,initargs=(str(exported),)) as pool:
        futures={pool.submit(work,j):j for j in pending}
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)


def prepare(exported,original,root,protocol):
    net=Network(exported);ref=Program(original)
    for stage,pair in protocol['pairs'].items():
        if not stage.startswith('screen/'):continue
        for case in pair.values():
            trace=baseline(net,case,root/'traces'/case_key(case),ref)
            print(json.dumps(dict(case=case,ticks=trace.T,correct=trace.result['correct'],baseline=True)),flush=True)
    jobs=[];units={}
    for stage,pair in protocol['pairs'].items():
        if not stage.startswith('screen/'):continue
        own_path=root/'traces'/case_key(pair['own']);donor_path=root/'traces'/case_key(pair['donor'])
        own,donor=Trace(own_path),Trace(donor_path);family=stage.split('/')[1]
        units[family]=live_units(own,donor,net)
        for unit in units[family]:
            if not unit['different_predicates']:continue
            component,phase=unit['component'],unit['phase']
            jobs.append(dict(own=str(own_path),donor=str(donor_path),experiment=dict(mode='replay',components=[component],phase=phase),
                             out=str(root/'screen'/family/f'{component}-{phase}.json')))
        jobs.append(dict(own=str(own_path),donor=str(own_path),experiment=dict(mode='replay',components=net.program.components),
                         out=str(root/'controls'/f'{family}-self-replay.json'),reuse=False))
    write(root/'units.json',units);write(root/'jobs.json',jobs)
    return jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['protocol','screen','jobs'])
    p.add_argument('--exported',type=Path);p.add_argument('--original',type=Path)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--jobs',type=Path)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    if a.action=='protocol':write(a.root/'protocol.json',select_protocol());return
    protocol=json.loads((a.root/'protocol.json').read_text())
    jobs=prepare(a.exported,a.original,a.root,protocol) if a.action=='screen' else json.loads(a.jobs.read_text())
    run_jobs(jobs,a.exported,a.workers)


if __name__=='__main__':main()
