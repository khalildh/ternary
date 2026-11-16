"""Offline streaming verifier for fixed-input normalized forcing artifacts.

Reuses the existing CPU tool_nets.c evaluator. This is not a runtime adapter:
only explicit private token histories with constant permission inputs are accepted.
Native cache descriptors are validated separately by native_history.
"""
import ctypes
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from ternary.paths import ROOT
from .native import file_sha256
from .native_verify import Circuit
from .native_history import validate_cache


def normalized_net(path,identity,code_bits,fixed_inputs):
    from .net import Head
    c=Circuit(path,expected_sha256=identity,code_bits=code_bits,max_work_bytes=128*1024**2);a=c.a
    validate_cache(a)
    if a[26]!=1 or a[25] or a[24]!=1 or len(c.input_w)!=1+len(fixed_inputs):
        raise ValueError('CPU stream requires device-token and fixed permission inputs with algorithmic positions')
    if a[28] and np.any(a[a[28]:a[28]+a[3]]):raise ValueError('virtual pages require a different verifier')
    operations=a[a[10]:a[10]+6*a[4]].reshape(-1,6)
    sparse=[]
    for pointer,count in ((2,3),(4,5)):
        triples=[]
        for i,row in enumerate(operations):
            triples.extend((i,int(w),int(v)) for w,v in a[row[pointer]:row[pointer]+2*row[count]].reshape(-1,2))
        t=np.array(triples,np.int64).reshape(-1,3);sparse.append(tuple(t[:,j] for j in range(3)))
    read_wires=set(sparse[0][1])|set(sparse[1][1])
    for h in c.heads:read_wires.update(h.q[1]);read_wires.update(h.k[1]);read_wires.update(h.v)
    if c.input_w[0] in read_wires:raise ValueError('raw token input wire requires dynamic-input evaluator')
    # Use compact code-column encoding only after checking every serialized row.
    names=[];ids=np.arange(len(c.ftable),dtype=np.int64)
    for i in range(len(c.fw)):
        name=f'feature{i}'
        if i<code_bits and np.array_equal(c.ftable[:,i],2*((ids>>i)&1)-1):name=f'code{i}'
        names.append(name)
    labels=['pos','bos','a','b','c','aa','bb','cc','ss'];pnames=[]
    specs=a[a[15]:a[15]+2*a[6]].reshape(-1,2)
    for kind,offset in specs:
        if kind<2:
            if offset:raise ValueError('unsupported shifted scalar position')
            pnames.append(labels[kind])
        else:pnames.append(('pm'+str(-offset) if offset<0 else 'p'+str(offset))+'_'+labels[kind])
    heads=[Head(h.name,h.depth,h.q,h.k,h.v,h.o,None) for h in c.heads]
    for old,new in zip(c.heads,heads):assert old.hd==new.hd
    net=SimpleNamespace(lo=0,S=len(c.ftable),n=c.n,nb=code_bits,V=len(c.ftable),depth=c.depth,
        TREAL=c.TREAL,fnames=names,ftable=c.ftable,fw=c.fw,pnames=pnames,pw=c.pw,
        cw=np.r_[c.cw,c.input_w[1:]],cv=np.r_[c.cv,np.array(fixed_inputs,np.int64)],
        op_w=operations[:,1],op_d=operations[:,0],op_l=sparse[0],op_g=sparse[1],heads=heads,
        fire_w=c.fire_w,notfire_w=c.notfire_w,out_w=c.out_w)
    return net


class Stream:
    def __init__(self,path,identity,code_bits,fixed_inputs,work,positions,*,all_outputs=False):
        if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU verifier requires TERN_NO_GPU=1')
        from space.web import toolnets
        work=Path(work);work.mkdir(parents=True,exist_ok=True)
        net=normalized_net(path,identity,code_bits,fixed_inputs)
        if not 0<positions<=net.TREAL:raise ValueError('requested history exceeds artifact capacity')
        self.readout_all=all_outputs;self.code_bits=code_bits
        if all_outputs:
            artifact=np.load(path,mmap_mode='r')
            net.out_w=artifact[artifact[18]:artifact[18]+artifact[19]]
            if len(net.out_w)>32:raise ValueError('CPU readout exceeds existing C channel bound')
            net.nb=len(net.out_w)
        library=work/'tool_nets_cpu.dylib'
        if not library.exists():subprocess.run(['cc','-O3','-shared','-fPIC',str(ROOT/'space/web/tool_nets.c'),'-o',str(library)],check=True,capture_output=True)
        ts=SimpleNamespace(V=net.V,v0=net.V,nb=net.nb,M=np.zeros(net.V,np.int64))
        self.blob=ctypes.create_string_buffer(toolnets.blob(ts,[SimpleNamespace(net=net)]))
        self.lib=ctypes.CDLL(str(library.resolve()));self.position=0;self.capacity=positions;self.nb=net.nb
        for name,args,restype in [('tn_context_create',[ctypes.c_void_p,ctypes.c_int64],ctypes.c_void_p),
            ('tn_context_select',[ctypes.c_void_p],None),('tn_context_destroy',[ctypes.c_void_p],None),
            ('tn_feed',[ctypes.c_int64,ctypes.c_int64],ctypes.c_int),('tn_err',[],ctypes.c_int),
            ('tn_forced',[],ctypes.c_int64),('tn_out',[ctypes.c_int,ctypes.c_int],ctypes.c_int64)]:
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=restype
        self.context=self.lib.tn_context_create(self.blob,positions)
        if not self.context:raise RuntimeError('CPU context allocation failed')
        self.library_sha256=file_sha256(library)

    def feed(self,token):
        if self.position>=self.capacity:raise ValueError('CPU private capacity exhausted')
        self.lib.tn_context_select(self.context)
        if self.lib.tn_feed(int(token),self.position) or self.lib.tn_err():raise RuntimeError(f'CPU graph failed at {self.position}')
        self.position+=1
        if self.readout_all:
            fields=self.outputs()
            return sum((int(v)>0)<<b for b,v in enumerate(fields[:self.code_bits])) if fields[self.code_bits] else -1
        return int(self.lib.tn_forced())

    def outputs(self):
        self.lib.tn_context_select(self.context)
        fields=[int(self.lib.tn_out(0,2+b)) for b in range(self.nb)]
        return fields if self.readout_all else fields+[int(self.lib.tn_out(0,0)),int(self.lib.tn_out(0,1))]

    def close(self):
        if getattr(self,'context',None):self.lib.tn_context_destroy(self.context);self.context=None

    def __del__(self):self.close()
