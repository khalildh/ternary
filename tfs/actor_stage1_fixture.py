"""OFFLINE supplied-action conformance fixture; never a serving scheduler.

The native executable consumes only the sealed tape. Actor IDs in that tape are
assertions against circuit selection, never a host routing/policy fallback.
"""
from pathlib import Path
import sys

import numpy as np

from ternary.paths import ROOT
from .actor_artifact import WireGraph
from .calc import Spec as Calculator

sys.path.insert(0,str(ROOT/'scripts'))
from stage1_fs_conformance import Reference as Filesystem

def fixture(directory,cfg,actor_lo,prompt,programs,calc_layout,fs_profile,*,max_calls=4,graphs=None):
    p=Path(directory);ns=cfg.size+7*cfg.actors;na=3+4*cfg.actors
    if graphs is None:
        graphs={name:WireGraph(p/(name+'_src')) for name in ('system','reply','bootstrap','gate','auth','lifecycle','mask')}
    state=np.zeros(ns,np.int64);auth=np.zeros(na,np.int64);seen=np.zeros(cfg.actors,np.int64)
    arena=np.zeros(cfg.actors*cfg.context,np.int64);table=np.load(p/'table.npy')
    positions=[0]*cfg.actors;valid=[0]*cfg.actors;records=[];tape=[];expected=[];annotations=[]
    progress=[0]*cfg.actors;steps=0
    tools=[dict(owner=-1,op=-1,ticket=-1,next=None,calc=Calculator(calc_layout),fs=Filesystem(fs_profile)) for _ in range(cfg.actors)]
    def calls():return len(records)
    def event(command,*,enable=1,refusal=0):
        nonlocal state
        row=graphs['system'].step(np.r_[state,command,enable,calls(),0,refusal]);state=row[:ns].copy()
        return row
    def authority(subject,event,token=0,role=4,owner=-1,force=0):
        nonlocal auth
        actor=int(subject[0]);row=graphs['auth'].step(np.r_[auth,event,actor,subject[1],token,role,subject[2],owner,force,
                                                          subject[7],subject[4],valid[actor],positions[actor]])
        auth=row[:na].copy();return row
    def copy(plan,offset):
        for space,source,dest,length in plan[offset:].reshape(-1,4):
            if not length:continue
            if space==0:payload=np.full(length,source,np.int64)
            elif space==1:payload=arena[source:source+length].copy()
            elif space==2:payload=table[source:source+length].copy()
            elif space==3:payload=prompt[source:source+length].copy()
            else:raise AssertionError('common result space is not enabled in this fixture')
            arena[dest:dest+length]=payload
    def retire():
        nonlocal seen
        out=graphs['lifecycle'].step(np.r_[seen,state]);seen=out[:cfg.actors]
        for j in range(int(out[cfg.actors])):
            actor,epoch=map(int,out[cfg.actors+1+2*j:cfg.actors+3+2*j]);subject=np.zeros(9,np.int64)
            subject[:2]=[actor,epoch];authority(subject,4)
            for record in records:
                if record[1:3]==[actor,epoch] and record[5]==1:record[5]=4
    def prepare():
        nonlocal state
        boot=graphs['bootstrap'].step(state);copy(boot,0)
        reply=graphs['reply'].step(state);copy(reply,ns+5);state=reply[:ns].copy()
        if state[5]:retire();return False
        actor=int(state[1]);assert 0<=actor<cfg.actors
        subject=graphs['gate'].step(np.r_[state,4]);authority(subject,3)
        start,end=map(int,(state[cfg.at(actor,9)],state[cfg.at(actor,3)]))
        assert positions[actor]==start
        for pos in range(start,end):
            token=int(arena[actor*cfg.context+pos]);positions[actor]+=1;valid[actor]=1;subject[7]=positions[actor]
            authority(subject,2,token)
            if pos==0:
                tools[actor]['calc'].feed(0);tools[actor]['fs'].feed(0,ticket=-1)
        if end>start:event([12,actor,0,end-start,0])
        return True
    event([0,0,0,len(prompt),0])
    init=graphs['auth'].step(np.zeros(na+12,np.int64));auth=init[:na]
    while prepare():
        assert steps<cfg.work+8,'offline supplied fixture exceeded work bound'
        actor=int(state[1]);t=tools[actor]
        role=int(t['next'] is not None)
        if role:token=int(t['next']);supplied=-1
        else:
            if progress[actor]>=len(programs[actor]):raise AssertionError(f'actor{actor} ready but supplied program exhausted')
            token=int(programs[actor][progress[actor]]);progress[actor]+=1;supplied=token
        subject=graphs['gate'].step(np.r_[state,role]);outer=int(subject[3]);owner=t['owner'];current_owner=owner
        request={tools[actor]['fs'].lay.WRITE:(0,0),tools[actor]['fs'].lay.READ:(0,1),
                 tools[actor]['fs'].lay.LIST:(0,2),tools[actor]['fs'].lay.DELETE:(0,3),calc_layout.CALC:(1,-1)}.get(token)
        accepted=False
        if role==0 and outer and owner<0 and request:
            if calls()<max_calls:
                current_owner,t['op']=request;t['owner']=current_owner;t['ticket']=calls()+1;accepted=True
                records.append([t['ticket'],actor,1,current_owner,t['op'],1])
        actor_enable=int(role==0 and current_owner<0)
        ar=authority(subject,1,token,role,current_owner,role)
        tape.append([actor,supplied]);label='supplied model action'
        if role:label='actual GPU-sampled compiled continuation'
        if ar[na]==1:
            event([18,actor,0,0,0]);kind=1;committed=0;error=0;label='teacher-authorized same-position latent action'
        else:
            row=event([16,-1,token,0,role],enable=actor_enable,refusal=int(ar[na+2]))
            committed=int(row[ns+10]);error=int(row[ns]);kind=0
            if committed:
                copy(row[ns+7:ns+11],0)
                positions[actor]+=1;valid[actor]=1;event([12,actor,0,1,0]);subject[7]=positions[actor]
                ar=authority(subject,2,token,role)
                if outer and (owner==0 or accepted and t['owner']==0):
                    fs=t['fs'];fs.feed(token,role,ticket=t['ticket']);t['next']=fs.next
                    if fs.mode==0:
                        records[t['ticket']-1][5]=fs.expected[-1][4]+1;t['owner']=-1;t['op']=-1;t['ticket']=-1
                elif outer and (owner==1 or accepted and t['owner']==1):
                    t['next']=t['calc'].feed(token)
                    if role==0 and token in calc_layout.ops:
                        t['op']=list(('add','sub','mul','div')).index(calc_layout.ops[token]);records[t['ticket']-1][4]=t['op']
                    if role==1 and t['next'] is None:
                        records[t['ticket']-1][5]=3 if token==calc_layout.ERR else 2
                        t['owner']=-1;t['op']=-1;t['ticket']=-1
        expected.append([actor,token,role,kind,int(state[2]),calls(),positions[actor],int(state[1]),int(state[5]),
                         int(ar[na+3]),int(ar[na+4]),int(ar[na+5]),error,committed])
        annotations.append(label);retire();steps+=1
    return dict(tape=np.array(tape,np.int64),expected=np.array(expected,np.int64),state=state,arena=arena,
                authority=auth,call_records=np.array(records,np.int64).reshape(-1,6),positions=np.array(positions,np.int64),
                annotations=annotations,program_progress=progress)
