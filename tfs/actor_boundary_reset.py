"""Matched discrete actor feedback with retained versus rebuilt parent KV state.

Experimental CPU cache adapter. Compiled circuits choose memo tokens, count
actual returns, and select retained rows. Host tensor code performs the replay;
this is not a new fully lowered recurrent-graph implementation.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from tern import intref_hybrid_decode as HD
from ternary.paths import ROOT
from triadic.step_loops import integer_matmuls
from . import actor_mid_data as D, region
from .actor_mid import Clock as ActorClock, Skill
from .actor_graph_curriculum import V, prompt, requests, leaf_doc, BUCKETS
from .actor_graph_eval import outcome
from .actor_long_chains import checkpoint_hash

FIELDS=('started','progress','pending','latest')


def export(directory):
    p=Path(directory);p.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_boundary_reset_net.tern'),str(p)],
                   check=True,capture_output=True,cwd=ROOT)
    return p


class Boundary:
    def __init__(self,path):
        self.net=region.NumericCircuit(path,2);self.net.fast=True
    def __call__(self,**features):
        return self.net(**{**dict.fromkeys(self.net.inputs,0),**features})


class Clock(ActorClock):
    def __init__(self,cfg,params,actors,skill,boundary,reset=False,replay_all=False,**kwargs):
        self.boundary=boundary;self.reset=reset;self.replay_all=replay_all
        self.memo=dict.fromkeys(FIELDS,0);self.task_end=0;self.active=0;self.resets=[]
        self.replay_tokens=0;self.params=params
        super().__init__(cfg,params,actors,skill,'token',**kwargs)
    def readout(self):
        forced=super().readout()
        r=self.boundary(**self.memo)
        if int(r['forced']):
            if forced is not None:raise ValueError('memo collides with actor/skill forcing')
            return int(r['literal'])
        return forced
    def view(self,start,count):
        if not self.active:return super().view(start,count)
        q=np.arange(start,start+count)[:,None];k=np.arange(start+count)[None,:]
        owners=np.asarray(self.owners)
        keep=self.boundary(query_owner=owners[q],key_owner=owners[k],query_at=q,key_at=k,
            task_end=self.task_end,latest=self.memo['latest'],active=1)['keep'].astype(bool)
        for i,at in enumerate(range(start,start+count)):
            if owners[at]==0:self.positions[at]=int(keep[i].sum())-1
        return np.asarray(self.positions[start:start+count]),keep
    def rebuild(self):
        at=len(self.tokens)-1;owners=np.asarray(self.owners)
        keep=self.boundary(query_owner=0,key_owner=owners,query_at=at,key_at=np.arange(at+1),
            task_end=self.task_end,latest=self.memo['latest'],active=int(self.reset))['keep'].astype(bool)
        indices=np.flatnonzero(keep);old=self.base
        fresh=HD.Decoder(old.cfg,self.params,tmax=old.tmax)
        # Replay numeric decoder rows only: never re-execute actor or tool ticks.
        logits=None
        for i in indices:logits=fresh.step([self.tokens[i]])[0]
        roots=np.flatnonzero(owners==0)
        for name in ('KT','KS','VT','VS'):
            target=getattr(old,name);target[:,roots]=0;target[:,indices]=getattr(fresh,name)[:,:len(indices)]
        for local,at in enumerate(indices):self.positions[at]=local
        old.xlast=fresh.xlast.copy();old.tlast=fresh.tlast.copy()
        self.logits=logits;self.replay_tokens+=len(indices)
        self.resets.append(dict(at=len(self.tokens)-1,completed=self.memo['progress'],retained=len(indices),
                               discarded=len(roots)-len(indices)))
    def append(self,token):
        before=self.state.copy();at=len(self.tokens)
        result=super().append(token)
        b=self.boundary(**self.memo,owner=before['owner'],mode=before['mode'],token=int(token),at=at,
                        enabled=int(self.reset or self.replay_all))
        self.memo={k:int(b['next_'+k]) for k in FIELDS}
        if self.memo['progress']>30:raise ValueError('bounded progress counter exhausted')
        if int(b['reset']):
            self.active=int(self.reset);self.rebuild();result=self.logits
        return result
    def run(self,request,limit=512):
        if self.tokens:raise ValueError('fresh clock required')
        self.task_end=len(request)
        return super().run(request,limit)


def memo(i):return [D.DEEP,D.NUM+i,D.QEND]


def documents(case,reset):
    """Same next-action targets; only retained conditioning history differs."""
    task=prompt(case);history=task+memo(0);latest=[];out=[]
    for i in range(case['length']+1):
        context=(task+latest+memo(i)) if reset else history
        target=([D.ASK,*requests(case)[i],D.GO] if i<case['length'] else
                [D.PUBLISH,D.encoded(case['steps'][-1]['value'],case['book']),D.RET])
        out.append((context+target,[0]*len(context)+[1]*len(target),{}))
        if i<case['length']:
            book=case['book'] if i==case['length']-1 else 2
            latest=[D.RESULT,D.encoded(case['steps'][i]['value'],book),D.DONE]
            history=history+target+latest+memo(i+1)
    return out


def scripted_trace(case):
    """Infrastructure-only trace; never supplied in free-running evaluation."""
    out=prompt(case)+memo(0);value=case['start']
    for i,step in enumerate(case['steps']):
        book=case['book'] if i==case['length']-1 else 2
        out += [D.ASK,*requests(case)[i],D.GO]
        out += leaf_doc(value,step['token'],step['right'],book,step['value'],'token')[0]
        out += [D.RESULT,D.encoded(step['value'],book),D.DONE]+memo(i+1)
        value=step['value']
    return out+[D.PUBLISH,D.encoded(value,case['book']),D.RET]


def build(source,directory):
    source,directory=Path(source),Path(directory);directory.mkdir(parents=True,exist_ok=False)
    cases=json.loads((source/'train.graphs.json').read_text());meta=json.loads((source/'manifest.json').read_text())
    groups={key:[] for key in BUCKETS}
    for case in cases:
        control=documents(case,False);reset=documents(case,True)
        for a,b in zip(control,reset):
            assert [x for x,k in zip(a[0],a[1]) if k]==[x for x,k in zip(b[0],b[1]) if k]
            key=next(k for k,physical in zip(BUCKETS,(16,32,64,256)) if len(a[0])-1<=physical)
            groups[key].append((a,b))
    stats={}
    for treatment in ('control','reset'):
        out=directory/treatment;out.mkdir()
        for name in ('actors','skill'):shutil.copytree(source/name,out/name)
        shutil.copyfile(source/'projection.npy',out/'projection.npy')
        stats[treatment]={}
        for key,group in groups.items():
            if key==16:
                assert not group
                for ext in ('tokens','targets','shifts'):shutil.copyfile(source/f'b16.{ext}.npy',out/f'b16.{ext}.npy')
                stats[treatment][str(key)]=dict(pairs=meta['buckets']['16']['pairs'],length=16)
                continue
            docs=[pair[int(treatment=='reset')] for pair in group]
            size=next(n for n in (16,32,64,128,256) if max(len(pair[0][0])-1 for pair in group)<=n)
            tokens=[];targets=[]
            for ts,mask,_ in docs:
                ts=ts+[D.PAD]*(size+1-len(ts));mask=mask+[0]*(size+1-len(mask))
                for _ in range(2):
                    tokens.append(ts[:-1]);targets.append([v if k else -1 for v,k in zip(ts[1:],mask[1:])])
            np.save(out/f'b{key}.tokens.npy',np.asarray(tokens,np.int64))
            np.save(out/f'b{key}.targets.npy',np.asarray(targets,np.int64))
            stats[treatment][str(key)]=dict(pairs=len(docs),length=size,supervised=int(np.count_nonzero(np.asarray(targets)>=0)))
        cfg=np.load(source/'cfg.npy').copy();cfg[7]=256;np.save(out/'cfg.npy',cfg)
        (out/'manifest.json').write_text(json.dumps({**meta,'boundary_reset':treatment,'boundary_buckets':stats[treatment]},indent=2)+'\n')
    (directory/'design.json').write_text(json.dumps(stats,indent=2)+'\n');export(directory/'boundary')
    print(json.dumps(stats,indent=2),flush=True)


def evaluate(checkpoint,data,boundary,out,reset,count=64):
    checkpoint,data,out=Path(checkpoint),Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg,params=HD.load_params(checkpoint);actors=region.Nets(data/'actors',V);skill=Skill(data);boundary=Boundary(boundary)
    groups=json.loads((data/'manifest.json').read_text())['test_tasks'];rows=[];before=checkpoint_hash(checkpoint)
    with integer_matmuls():
        with (out/'episodes.jsonl').open('w') as f:
            for length,cases in groups.items():
                for i,case in enumerate(cases[:count]):
                    c=Clock(cfg,params,actors,skill,boundary,reset=reset,capacity=512,registry=False)
                    error=None
                    try:c.run(prompt(case))
                    except ValueError as exc:error=str(exc)
                    row=dict(index=i,reset=reset,**outcome(c,case,'token',error))
                    row.pop('exact_execution') # Boundary memos intentionally change the trace format.
                    row.update(resets=c.resets,replayed_tokens=c.replay_tokens)
                    rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                rs=[r for r in rows if r['requested_calls']==int(length)]
                print(length,sum(r['complete_chain'] for r in rs),'/',len(rs),flush=True)
    report=dict(reset=reset,checkpoint_sha256=before,checkpoint_unchanged=before==checkpoint_hash(checkpoint),
        summary={length:dict(total=len(rs),complete=sum(r['complete_chain'] for r in rs),
          answer_correct=sum(r['answer_correct'] for r in rs),halted=sum(r['halted'] for r in rs),
          ordered_requests=sum(r['correct_ordered_requests'] for r in rs),
          call_counts={str(n):sum(r['children']==n for r in rs) for n in sorted({r['children'] for r in rs})})
          for length in groups if (rs:=[r for r in rows if r['requested_calls']==int(length)])})
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','evaluate']);p.add_argument('--data',required=True)
    p.add_argument('--out',required=True);p.add_argument('--checkpoint');p.add_argument('--boundary')
    p.add_argument('--reset',type=int,choices=[0,1],default=0);p.add_argument('--count',type=int,default=64);a=p.parse_args()
    if a.action=='build':build(a.data,a.out)
    else:evaluate(a.checkpoint,a.data,a.boundary,a.out,bool(a.reset),a.count)
