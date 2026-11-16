"""Offline ABI2 source-isolated native trace oracle and training masks.

Semantic definitions supply independent expectations. They are never imported by
the production Tern runner. Serialized router/frontend/component/composition
verification is performed separately before a document may be published.
"""
from collections import Counter
import copy
import json
from pathlib import Path

import numpy as np

from . import jsonmask as JM
from .flow import readers
from .skill_control import local_config
from .skill_manifest import DECLARATIONS,digest
from scripts.stage1_fs_conformance import Reference as FsReference


class FsHistory(FsReference):
    def __init__(self,profile):
        super().__init__(profile)
        self.raw_position=0;self.inputs=[];self.next_tokens=[];self.positions=[]
        self.copy_flags=[];self.pending_copy=0;self.physical_permission=1
        self.span_inputs=[];self.span_expected=[];self.utf_inputs=[];self.utf_expected=[]
        self.utf_state=[0,128,191,0]

    def _utf(self,byte=0,present=0,final=0):
        need,low,high,error=self.utf_state
        self.utf_inputs.append([need,low,high,error,byte,present,final])
        accept=0
        if present:
            if need:
                if not low<=byte<=high:error=100
                need-=1;low,high=128,191
            elif byte<128:need=0;low,high=128,191
            elif 194<=byte<=223:need=1;low,high=128,191
            elif 224<=byte<=239:need=2;low=160 if byte==224 else 128;high=159 if byte==237 else 191
            elif 240<=byte<=244:need=3;low=144 if byte==240 else 128;high=143 if byte==244 else 191
            else:error=100
            accept=int(not error)
        if final and need:error=100
        self.utf_state=[need,low,high,error]
        self.utf_expected.append([need,low,high,error,accept])
        if error:raise ValueError('codec-invalid examples require separate evaluation-only reset witnesses')

    def feed(self,token,role=0,ticket=41):
        boundary=token==self.lay.END or (self.mode==1 and self.op==0 and token==self.lay.TEXT)
        self.physical_permission=1-self.pending_copy if role==1 else int(self.mode==0 or boundary)
        expand=role==0 and self.mode in (1,2) and not boundary
        offset,length=map(int,self.spans[token])
        valid=int(offset>=0 and length>0 and offset+length<=len(self.payload))
        if not valid:offset=length=0
        if expand and (not valid or self.field_bytes+length>(64 if self.mode==1 else self.meta['payload_bytes'])):
            raise ValueError('codec-invalid examples require separate evaluation-only reset witnesses')
        count=length if expand else 1
        if self.clock+count+3>1024:raise ValueError('canonical history has insufficient reset reserve')
        final=int(boundary and role==0 and self.mode in (1,2))
        next_bytes=0 if boundary or self.mode==0 else self.field_bytes+length if expand else self.field_bytes
        si=[self.op,self.mode,token,role,offset,length,valid,1024-self.clock,self.field_bytes,
            self.meta['payload_bytes'],1,self.physical_permission,0,0,0]
        desc=[count,int(expand),offset if expand else 0,0 if expand else self.physical_permission,0,next_bytes,final]
        # Setup, final UTF check, same selector again, then byte/raw replay.
        self.span_inputs.append(si.copy());self.span_expected.append(desc.copy())
        self._utf(final=final)
        self.span_inputs.append(si.copy());self.span_expected.append(desc.copy())
        if expand:
            for byte in self.payload[offset:offset+length]:self._utf(int(byte),1)
        else:self._utf()
        super().feed(token,role,ticket)
        post=[*si[:7],1024-self.clock,next_bytes,*si[9:13],1,0]
        self.span_inputs.append(post)
        self.span_expected.append([0,int(expand),offset if expand else 0,
                                   0 if expand else self.physical_permission,0,next_bytes,0])

    def reset(self):
        self.physical_permission=1
        super().reset()

    def physical(self,token):
        super().physical(token)
        self.inputs.append([int(token),self.physical_permission])
        self.next_tokens.append(self.next);self.positions.append(self.raw_position)
        self.pending_copy=int(self.spec.last is not None and self.spec.last[0]=='data' and
                              self.next is not None and not self.lay.is_special(self.next))
        self.copy_flags.append(self.pending_copy)


class Description:
    """Reusable bounded layouts/configs; no language-model or feature matrices."""
    def __init__(self,toolset,catalog,*,available,blocked_ranges,fs_profile,max_calls=4,history=1024):
        self.ts,self.catalog=toolset,catalog
        if digest({key:value for key,value in catalog.items() if key!='sha256'})!=catalog['sha256']:
            raise ValueError('native trace registry catalogue hash differs')
        self.available=list(map(int,available));self.max_calls=max_calls;self.history=history
        self.fs_profile=Path(fs_profile);self.names=[tool.kind for tool in toolset.tools]
        self.caps=[catalog['component_capability'][name] for name in self.names]
        self.V=toolset.V;self.nb=toolset.nb
        self.mask=(toolset.M<0).astype(np.int64)
        for lo,hi in blocked_ranges:self.mask[lo:hi]=1
        self.tools={};self.config={};self.components={};self.opens={}
        for component,tool in enumerate(toolset.tools):
            cap=self.caps[component]
            if not self.available[cap]:continue
            name=catalog['capability_order'][cap]
            if tool.kind.endswith('_mask') or tool.kind.endswith('_copy'):continue
            self.tools[cap]=tool;self.components[cap]=component
            if name=='fs':
                cfg=dict(kind='fs',capability_id=cap,mode=1,close=tool.lay.END,
                         opens=[(token,op) for op,token in enumerate((tool.lay.WRITE,tool.lay.READ,tool.lay.LIST,tool.lay.DELETE))],
                         operators=[],errors=[tool.lay.ERR],lo=tool.lo,size=tool.S)
            else:cfg=local_config(tool,cap,DECLARATIONS[name]['operations'])
            self.config[cap]=cfg
            for token,op in cfg['opens']:
                if token in self.opens:raise ValueError('ambiguous native dataset opener')
                self.opens[token]=(cap,op)
        if 0 not in self.tools:raise ValueError('native trace requires its canonical FS profile')
        fs=json.loads((self.fs_profile/'manifest.json').read_text())
        if (fs['version'],fs['path_bytes'],fs['vocabulary'],fs['token_lo'],fs['capability_id'])!=(
                2,64,self.V,self.tools[0].lo,0):
            raise ValueError('native trace canonical filesystem profile differs')


class Trace:
    def __init__(self,description,*,max_tokens=1536):
        self.d=description;self.limit=max_tokens
        self.fs=FsHistory(description.fs_profile)
        self.specs={cap:(JM.Spec(tool.lay) if tool.kind=='json' else tool.spec())
                    for cap,tool in description.tools.items() if tool.kind!='fs'}
        self.inputs={cap:[] for cap in description.tools};self.nexts={cap:[] for cap in description.tools}
        self.positions={cap:[] for cap in description.tools};self.json_masks=[]
        self.owner=-1;self.mode=0;self.op=-1;self.ticket=-1;self.nxt=None
        self.resolved_operation=-1
        self.pending_copy={cap:0 for cap in description.tools}
        self.calls=[];self.ids=[];self.mask=[];self.channels=[];self.rows=[]
        self.forced_by=Counter();self.booted=False;self.allowed_json=None
        self.front_rows={cap:[] for cap in description.tools}
        self.front_expected={cap:[] for cap in description.tools}

    def _history(self,cap,token,position,permission=1):
        if len(self.inputs[cap])>=self.d.history:raise ValueError('native trace private history exhausted')
        value=self.specs[cap].feed(int(token))
        self.inputs[cap].append([int(token),int(permission)]);self.positions[cap].append(position)
        if self.d.tools[cap].kind=='json':
            self.allowed_json=value
            self.json_masks.append(None if value is None else set(value))
            value=None
        self.nexts[cap].append(value)
        return value

    def target_denied(self,token):
        deny=int(self.d.mask[token])
        if self.owner>=0 and self.d.tools[self.owner].kind=='json' and self.allowed_json is not None:
            lay=self.d.tools[self.owner].lay
            deny=max(0,deny-int(token in lay.reserved())+int(lay.cls(token) not in self.allowed_json))
        return deny

    def _copy(self,cap,token):
        kind=self.d.tools[cap].kind
        if kind=='fs':return int(token<self.fs.meta['token_lo'])
        if kind=='echo':
            lay=self.d.tools[cap].lay
            return int(token not in (lay.END,lay.NONE))
        return 0

    def feed(self,token,*,role=0,outer=1,trained=False,channel='invocation'):
        token=int(token)
        if not 0<=token<self.d.V:raise ValueError('native trace token outside real vocabulary')
        if len(self.ids)>=self.limit:raise ValueError('native document exceeds bounded token budget')
        if self.nxt is not None and outer and (role!=1 or token!=self.nxt):
            raise ValueError('model action attempted while a compiled native result is pending')
        if trained and (role!=0 or not outer or self.nxt is not None or self.target_denied(token)):
            raise ValueError('supervised MODEL target is unreachable under the current native mask/source')
        position=len(self.ids)
        history_left=np.full(len(self.d.available),self.d.history,np.int64)
        for cap in self.d.tools:
            history_left[cap]-=len(self.fs.inputs) if cap==0 else len(self.inputs[cap])
        before=(self.owner,self.mode,self.op,self.ticket,self.nxt)
        current_copy=self.pending_copy[self.owner] if self.owner>=0 and role==1 else 0
        state=[self.owner,self.mode,self.ticket,self.owner if self.nxt is not None else -1,
               self.d.components[self.owner] if self.nxt is not None else -1]
        event=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
        active=-1;request=-1;hint=-1;accepted=False;terminal=False;status=0;error=0
        clocks=np.zeros(len(self.d.names),np.int64)
        fronts=np.zeros(len(self.d.available),np.int64)
        boot=token==0 and role==0 and outer and not self.booted
        if boot:
            self.booted=True;self.fs.raw_position=position;self.fs.feed(0)
            for cap in self.specs:self._history(cap,0,position)
            for cap in self.d.tools:fronts[cap]=1;clocks[self.d.components[cap]]=1
        elif not self.booted:raise ValueError('one MODEL BOS bootstrap is required before opaque prompt replay')
        if outer and role==0 and self.owner<0 and token in self.d.opens:
            if len(self.calls)>=self.d.max_calls:
                raise ValueError('denied budget inputs are conformance-only, not supervised policy examples')
            request,hint=self.d.opens[token];active=request;accepted=True
            self.owner=request;self.op=hint;self.ticket=len(self.calls)+1;self.mode=self.d.config[request]['mode']
            self.calls.append(dict(capability=request,operation=hint,ticket=self.ticket,status=0,
                                   start=position,arguments=[]))
            event[:3]=[request,hint,self.ticket]
        elif outer and self.owner>=0 and role in (0,1):active=self.owner
        if active>=0:
            fronts[active]=1;component=self.d.components[active];clocks[component]=1
            cfg=self.d.config[active];kind=self.d.tools[active].kind
            if role==0:self.calls[self.ticket-1]['arguments'].append(token)
            if kind=='fs':
                self.fs.raw_position=position;self.fs.feed(token,role,self.ticket)
                self.nxt=self.fs.next;self.mode=self.fs.mode
                if len(self.fs.inputs)>self.d.history:raise ValueError('canonical byte history exceeds context budget')
                if self.mode==0:
                    status,error=map(int,self.fs.expected[-1][4:6]);terminal=True
            else:
                if role==0 and before[1] in (1,4) and token in dict(cfg['opens']):
                    raise ValueError('nested own opener is an adversarial case, not a policy target')
                copied=current_copy
                self.nxt=self._history(active,token,position,1-copied)
                if role==0:
                    for marker,operation in cfg['operators']:
                        if before[1]==1 and token==marker:
                            self.op=operation
                            if self.calls[self.ticket-1]['operation']<0:self.calls[self.ticket-1]['operation']=operation
                    if before[1]==1 and token==cfg['close']:self.mode=3
                if kind=='json' and role==0 and before[1]==4 and token==cfg['close']:
                    terminal=True;status=1
                elif role==1 and self.nxt is None:
                    terminal=True;status=2 if token in cfg['errors'] else 1;error=int(status==2)
                elif self.mode==3 and self.nxt is None:
                    raise ValueError('native initial result missing; no grounded visible response')
            self.pending_copy[active]=(self.fs.pending_copy if kind=='fs' else
                                       int(self.nxt is not None and self._copy(active,self.nxt)))
            # Passive readers see the declared ARGS close and forced return,
            # not literal fields or arbitrary model prose. Their outputs cannot
            # acquire ownership or become another call.
            boundary=(role==0 and before[1]==1 and token==cfg['close'])
            if role==1 or boundary:
                for other,tool in self.d.tools.items():
                    if other!=active and readers(kind,tool.kind):
                        self._history(other,token,position)
                        clocks[self.d.components[other]]=1
            if terminal:
                event[3:6]=[active,status,error]
                self.calls[self.ticket-1].update(status=status,terminal=position,error=error)
                self.owner=-1;self.mode=0;self.op=-1;self.ticket=-1;self.nxt=None
        if self.owner>=0:event[6:9]=[self.owner,self.mode,self.ticket];event[11]=0
        if self.nxt is not None:event[9:11]=[self.owner,self.d.components[self.owner]]
        if role==1:
            if before[0]<0:raise ValueError('forced source lacks a live native owner')
            self.forced_by[self.d.tools[before[0]].kind]+=1
            trained=False;channel='forced'
        # All sibling mask/copy graphs share their capability's private clock.
        # Their outputs remain independently gated by eligibility below.
        clocks=np.array([clocks[self.d.components[cap]] if cap in self.d.components else 0
                         for cap in self.d.caps],np.int64)
        current=before[0] if before[0]>=0 else active
        actor=int(role==0 and before[0]<0 and before[4] is None and
                  (not outer or (token not in self.d.opens and not self.d.ts.M[token])))
        update=int(bool(outer and role in (0,1)))
        selected=active
        eligible=np.array([int(cap==selected and self.d.available[cap]) for cap in self.d.caps],np.int64)
        after=[self.owner,self.mode,self.ticket,self.owner if self.nxt is not None else -1,
               self.d.components[self.owner] if self.nxt is not None else -1]
        if active>=0:self.resolved_operation=self.op
        self.ids.append(token);self.mask.append(int(trained));self.channels.append(channel)
        row=dict(token=token,role=role,outer=outer,before=state,after=after,event=event,
                 current_owner=current,current_actor_enable=actor,selected=selected,update=update,
                 request=request,op_hint=hint,fronts=fronts,clocks=clocks,eligible=eligible,
                 history_left=history_left,
                 resolved_operation=self.resolved_operation,
                 current_copy=current_copy,
                 expected_next=self.nxt,model_target=bool(trained),channel=channel)
        self.rows.append(row)
        enabled_caps=list(self.d.tools) if boot else [active] if active>=0 else []
        for cap in enabled_caps:self._frontend(cap,before,event,row,boot=boot,accepted=accepted)
        return row

    def _frontend(self,cap,before,event,row,*,boot,accepted):
        cfg=self.d.config[cap];token=row['token'];role=row['role'];selected=row['selected']==cap
        old_op,old_mode,old_ticket=(-1,0,-1) if boot else (before[2],before[1],before[3])
        grant=int(accepted and selected);grant_ticket=event[2] if grant else -1
        copied=row['current_copy'] if selected else 0
        force=int(row['expected_next'] is not None)
        winner=self.d.components[row['after'][0]] if force else -1
        if cfg['kind']=='fs':winner=self.d.components[cap]
        input=[old_op,old_mode,old_ticket,token,role,grant,grant_ticket,force,winner,copied,0]
        request=int(old_mode==0 and role==0 and token in dict(cfg['opens']))
        hint=dict(cfg['opens']).get(token,-1) if request else -1
        actor=int(role==0 and old_mode==0 and not request)
        permission=1-copied
        if cfg['kind']=='fs' and old_mode==2 and role==0 and token!=cfg['close']:permission=0
        next_op,next_mode,next_ticket=(-1,0,-1) if boot or row['after'][0]!=cap else (self.op,self.mode,self.ticket)
        chosen_event=event if selected else [-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
        expected=[request,hint,1,permission,actor,next_op,next_mode,next_ticket,*chosen_event,cap if selected else -1]
        self.front_rows[cap].append(input);self.front_expected[cap].append(expected)

    def drain(self):
        while self.nxt is not None:self.feed(self.nxt,role=1,trained=False,channel='forced')

    def put(self,tokens,*,trained=False,role=0,outer=1,channel='invocation'):
        for token in tokens:
            self.drain();self.feed(token,role=role,outer=outer,trained=trained,channel=channel)
        self.drain()

    def finish(self):
        if self.owner>=0 or self.nxt is not None:raise ValueError('native document leaves an incomplete call/region')
        if any(not call['status'] for call in self.calls):raise ValueError('native document has an unclosed ticket')
        return dict(tokens=len(self.ids),supervised_tokens=sum(self.mask),
                    supervised_invocation_tokens=sum(m for m,c in zip(self.mask,self.channels) if c=='invocation'),
                    supervised_answer_tokens=sum(m for m,c in zip(self.mask,self.channels) if c=='answer'),
                    forced_tokens=sum(self.forced_by.values()),forced_by=dict(self.forced_by),calls=copy.deepcopy(self.calls))
