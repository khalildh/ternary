"""Mechanical offline copies through actual compiled fixture provider graphs."""
import json
from pathlib import Path

import numpy as np

from tfs.actor_external import INTENT as I,RESULT as R,manifest
from tfs.native import file_sha256
from tfs.native_verify import Circuit


class Physical:
    def __init__(self,package,session):
        self.root=Path(package)/'physical';self.session=session
        meta=json.loads((self.root/'manifest.json').read_text())
        if meta['calls_sha256']!=file_sha256(Path(package)/'calls/manifest.json'):
            raise ValueError('physical context must share the exact logical ledger')
        self.graphs={name:Circuit(self.root/f'{name}.npy',expected_sha256=meta['artifacts'][f'{name}.npy'])
                     for name in ('context','validator','system','target','finish')}
        cfg=np.load(self.root/'config.npy')
        _,self.actors,_,_,self.slots,self.tx,self.rx,self.n,self.pn,self.ns,self.ls=map(int,cfg)
        self.tail=self.n+35+self.actors+self.slots
        self.state=np.zeros(self.n,np.int64);self.core=np.zeros(self.ns,np.int64)
        self.nonce=[11,22,33,4294967295];self.tick=1;self.events=[]
        self.core_event([0,0,0,1,0]);self.core_event([2,0,0,1,0])
        self.step(0)

    def core_event(self,command):
        out=self.graphs['system'].evaluate([np.r_[self.core,command,[1,self.session.ledger[1],1,0]]])[0]
        self.core=out[:self.ns].copy()

    def step(self,event,*,intent=None,result=None,scope=None,count=None):
        if intent is None:intent=np.r_[1,np.zeros(31,np.int64)]
        if result is None:result=np.r_[1,np.zeros(23,np.int64)]
        if scope is None:scope=np.zeros(6,np.int64)
        if count is None:count=int(intent[13] if event==1 else result[11])
        fields=np.r_[intent,result,self.tick,[self.tx*self.actors,self.rx*self.actors,0,0,0,0,0,0]]
        verdict=self.graphs['validator'].evaluate([fields])[0]
        x=np.r_[self.state,fields,verdict[:2],event,scope,count,self.core,self.session.ledger]
        out=self.graphs['context'].evaluate([x])[0]
        self.state=out[:self.n].copy()
        y=dict(intent=out[self.n:self.n+32],accepted=int(out[self.n+32]),
               copy=out[self.tail:self.tail+3],view=out[self.tail+3:self.tail+34],close=out[self.tail+34:])
        self.events.append(dict(event=event,accepted=y['accepted'],copy=y['copy'].tolist(),
                               scope=list(map(int,scope)),tick=self.tick,logical_calls=int(self.session.ledger[1])))
        return y

    def exchange(self,capture,request,payload):
        actor=self.session.actor
        target=self.graphs['target'].evaluate([[capture[4],capture[6],capture[7],capture[5],capture[3],*capture[-4:]]])[0]
        if target[0]!=1:raise ValueError('DNS-selected endpoint is outside pinned fixture')
        protected=None
        for service in (0,1):
            intent=np.zeros(32,np.int64)
            values=dict(version=1,valid=1,request_id=1,actor_id=actor,actor_epoch=self.session.epoch,
                capability=7,operation=0,ticket=int(capture[5]),service_id=service,
                peer_descriptor=int(target[1]),target_descriptor=int(target[2]),
                payload_space=0,payload_byte_offset=actor*self.tx,payload_byte_length=len(request) if service==0 else 0,
                source_role=5,source_owner=actor,reply_space=1,reply_byte_limit=512,wait_mode=1,
                deadline_tick=self.tick+10,transport_byte_budget=800,wire_protocol_version=1)
            values.update({f'run_nonce{i}':v for i,v in enumerate(self.nonce)})
            for key,value in values.items():intent[I[key]]=value
            admitted=self.step(1,intent=intent)['intent']
            if admitted[1]!=1:raise ValueError('actual RunContext rejected fixture request')
            scope=admitted[[3,4,7,5,6,2]]
            exported=self.step(7,scope=scope)['intent']
            np.testing.assert_array_equal(exported,admitted)
            body=b'' if service==0 else payload
            result=np.zeros(24,np.int64)
            for key in manifest()['correlation']:result[R[key]]=admitted[I[key]]
            for key,value in dict(version=1,valid=1,transport_status=1,payload_space=1,
                payload_byte_offset=actor*self.rx,payload_byte_length=len(body),received_tick=self.tick,
                io_descriptor=int(target[2]),flags=0).items():result[R[key]]=value
            receipt=self.step(2,result=result)
            if receipt['accepted']!=1:raise ValueError('actual protected ingress rejected fixture result')
            np.testing.assert_array_equal(receipt['copy'],[1,actor*self.rx,len(body)])
            view=self.step(6,scope=scope)['view']
            np.testing.assert_array_equal(view[:7],np.r_[1,scope])
            np.testing.assert_array_equal(view[7:],result)
            # Only the protected VIEW exposes bytes to the tape projector.
            if service==1:protected=bytes(body)
            self.step(5,scope=scope)
            if self.step(6,scope=scope)['view'][0]!=0:raise ValueError('physical result replayed after ACK')
            self.tick+=1
        return protected

    def finish(self,capture,token,role):
        scope=[capture[6],capture[7],capture[5],7,0]
        row=np.r_[self.core,self.session.ledger,self.state[:self.pn],scope,
                  token,role,self.session.state[0],self.session.force,self.session.event]
        command=self.graphs['finish'].evaluate([row])[0]
        if command[0]!=1:raise ValueError('compiled terminal/ledger guard refused actor wake')
        self.core_event(command[1:])
        if self.core[8+21*self.session.actor]!=0:raise ValueError('compiled actor failed to leave TOOLWAIT')
