"""Offline exact-artifact fixture executor, not a production tool backend.

All admission, routing, masks, force selection, ownership and completion use
the serialized circuits. Python only copies their declared buffers. Dynamic
control permission zero is rejected by this narrow fixed-input proof runner.
"""
import json
from pathlib import Path

import numpy as np

from tfs.native import file_sha256
from tfs.native_cpu_stream import Stream
from tfs.native_verify import Circuit
from tfs.session2 import verify_bundle

EMPTY=np.array([-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1],np.int64)


class Session:
    def __init__(self,package,work,actor=0,epoch=1):
        self.package=Path(package);self.root=self.package/'session';self.work=Path(work)
        self.meta=verify_bundle(self.root,file_sha256(self.root/'manifest.json'))
        if not self.meta.get('provider_fixture') or self.meta['provider_fixture']['available_for_serving']:
            raise ValueError('requires explicitly unadvertised fixture package')
        self.N=len(self.meta['available']);self.C=len(self.meta['components']);self.V=self.meta['vocabulary']
        self.nb=self.meta['code_bits'];self.actor=actor;self.epoch=epoch
        self.caps=np.load(self.root/'component_caps.npy')
        self.widths=np.load(self.root/'core_widths.npy');self.offsets=np.cumsum([0,*self.widths])
        self.files=(self.root/'component_files.txt').read_text().split()
        self.front_files=(self.root/'controller_files.txt').read_text().split()
        self.router=self.graph('router/route.npy');self.commit=self.graph('commit.npy')
        self.composition=self.graph('composition.npy')
        self.fronts={cap:self.graph(self.front_files[cap]) for cap,on in enumerate(self.meta['available']) if on}
        self.front_inputs={cap:np.array([-1,0,-1,0,0,0,-1,0,0,0,0],np.int64) for cap in self.fronts}
        self.streams={};self.fields=np.zeros(sum(self.widths),np.int64)
        self.state=np.array([-1,0,-1,-1,-1],np.int64);self.routes=np.ones(self.C,np.int64)
        self.force=0;self.next=-1;self.event=EMPTY.copy();self.trace=[]
        self.control_indices=[0,1,*range(2+self.V,3+self.V+self.C)]
        self.callmeta=json.loads((self.package/'calls/manifest.json').read_text())
        if self.callmeta['session2_manifest_sha256']!=file_sha256(self.root/'manifest.json'):
            raise ValueError('call profile differs')
        self.callgraphs={name:Circuit(self.package/'calls'/f'{name}.npy',
            expected_sha256=self.callmeta['artifacts'][f'{name}.npy']) for name in ('ledger','binding','grant')}
        self.L=3+6*self.callmeta['max_calls'];self.ledger=np.zeros(self.L,np.int64)
        self.call_input=np.zeros(self.L+2*self.N+19,np.int64)
        self.calls(phase=0,role=0,outer=1)

    def graph(self,relative):
        return Circuit(self.root/relative,expected_sha256=self.meta['artifacts'][relative])

    def calls(self,phase,role=None,outer=None,requests=None,hints=None,resolved=-1,owner=-1):
        n,N=self.L,self.N;x=self.call_input;x[:n]=self.ledger
        if requests is not None:x[n:n+N]=requests;x[n+N:n+2*N]=hints
        at=n+2*N
        if role is not None:x[at:at+4]=role,outer,self.actor,self.epoch
        x[at+4]=phase
        if phase in (2,3):x[at+5:at+17]=self.event;x[at+17:at+19]=resolved,owner
        bound=self.callgraphs['binding'].evaluate([x])[0]
        y=self.callgraphs['ledger'].evaluate([bound[:n+10]])[0]
        self.ledger=y[:n].copy()
        return self.callgraphs['grant'].evaluate([[bound[n+10],y[n],y[n+1]]])[0]

    def stream(self,index):
        if index not in self.streams:
            path=self.root/self.files[index];a=np.load(path,mmap_mode='r')
            if int(a[17])!=2:raise ValueError('fixture proof supports fixed permission1 only')
            self.streams[index]=Stream(path,self.meta['artifacts'][self.files[index]],self.nb,[1],
                self.work,int(a[8]),all_outputs=True,virtual_pages=True)
        return self.streams[index]

    def allowed(self,token):
        return self.composition.evaluate([self.fields],output_indices=[2+int(token)])[0,0]==0

    def feed(self,token,role=0,outer=1):
        token,role,outer=map(int,(token,role,outer))
        if role==1 and (not self.force or token!=self.next):raise ValueError('forced source differs from actual composition')
        if role==0 and (self.force or not self.allowed(token)):raise ValueError('MODEL proposal denied by actual composition')
        left=np.full(self.N,2147483647,np.int64)
        for i,path in enumerate(self.files):
            a=np.load(self.root/path,mmap_mode='r');position=self.streams[i].position if i in self.streams else 0
            left[self.caps[i]]=min(left[self.caps[i]],int(a[8])-position)
        x=np.r_[self.state,[token,role,outer],np.zeros(self.N,np.int64),np.full(self.N,-1,np.int64),left,self.routes]
        preview=self.router.evaluate([x])[0]
        grants=self.calls(1,role,outer,preview[:self.N],preview[self.N:2*self.N])
        x[8:8+2*self.N]=grants
        route=self.router.evaluate([x])[0]
        active=route[2*self.N+4:3*self.N+4]
        clocks=route[3*self.N+4:3*self.N+4+self.C]
        eligible=route[3*self.N+4+self.C:3*self.N+4+2*self.C]
        permissions={}
        for cap,graph in self.fronts.items():
            inp=self.front_inputs[cap]
            inp[3:8]=token,role,grants[cap],grants[self.N+cap],0
            inp[10]=route[3*self.N+4+2*self.C+cap]
            permissions[cap]=graph.evaluate([inp])[0] if active[cap] else np.zeros(21,np.int64)
        fields=np.zeros_like(self.fields)
        for i,clock in enumerate(clocks):
            cap=int(self.caps[i]);enabled=clock
            if active[cap]:enabled*=permissions[cap][2]
            if enabled:
                permission=permissions[cap][3] if active[cap] else 1
                if permission!=1:raise ValueError('fixed-input proof cannot execute suppressed control features')
                stream=self.stream(i);stream.feed(token)
                if eligible[i]:fields[self.offsets[i]:self.offsets[i+1]]=stream.outputs()[:self.widths[i]]
        ctrl=self.composition.evaluate([fields],output_indices=self.control_indices)[0]
        events={}
        for cap,graph in self.fronts.items():
            if not active[cap]:continue
            inp=self.front_inputs[cap];inp[7:9]=ctrl[0],ctrl[-1]
            out=graph.evaluate([inp])[0]
            inp[:3]=out[5:8];inp[9]=0
            events[cap]=out[8:20]
        selected=int(route[2*self.N+1]);event=events.get(selected,EMPTY)
        committed=self.commit.evaluate([np.r_[self.state,route[2*self.N+3],selected,event,ctrl[0],ctrl[-1]]])[0]
        self.state=committed[:5].copy();self.event=committed[5:17].copy()
        if committed[17]:
            self.force=int(ctrl[0]);self.next=int(ctrl[1]);self.routes=ctrl[2:2+self.C].copy();self.fields=fields
        resolved=int(self.front_inputs[selected][0]) if selected in self.front_inputs else -1
        self.calls(2,resolved=resolved,owner=int(self.state[0]));self.calls(3,resolved=resolved,owner=int(self.state[0]))
        self.trace.append(dict(token=token,role=role,outer=outer,owner=int(route[2*self.N]),
            event=self.event.tolist(),state=self.state.tolist(),force=self.force,next=self.next,
            calls=int(self.ledger[1]),clocks=clocks.tolist(),eligible=eligible.tolist()))
        return self.next if self.force else None

    def close(self):
        for stream in self.streams.values():stream.close()
