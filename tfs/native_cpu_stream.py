"""Offline streaming verifier for fixed-input normalized forcing artifacts.

Reuses the existing CPU tool_nets.c evaluator. This is not a runtime adapter:
only explicit private token histories with constant permission inputs are accepted.
Native cache descriptors are validated separately by native_history.
"""
import ctypes
import os
import operator
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from ternary.paths import ROOT
from .native import file_sha256
from .native_verify import Circuit
from .native_history import validate_cache


def normalized_net(path,identity,code_bits,fixed_inputs,*,virtual_pages=False):
    from .net import Head
    c=Circuit(path,expected_sha256=identity,code_bits=code_bits,max_work_bytes=128*1024**2);a=c.a
    validate_cache(a)
    token_inputs=int(a[24]>0)
    if a[26]!=1 or a[25] or a[24] not in (0,1) or len(c.input_w)!=token_inputs+len(fixed_inputs):
        raise ValueError('CPU stream requires external/device token and fixed inputs with algorithmic positions')
    if a[28] and np.any(a[a[28]:a[28]+a[3]]) and not virtual_pages:
        raise ValueError('virtual pages require explicit virtual_pages=True')
    operations=a[a[10]:a[10]+6*a[4]].reshape(-1,6)
    sparse=[]
    for pointer,count in ((2,3),(4,5)):
        triples=[]
        for i,row in enumerate(operations):
            triples.extend((i,int(w),int(v)) for w,v in a[row[pointer]:row[pointer]+2*row[count]].reshape(-1,2))
        t=np.array(triples,np.int64).reshape(-1,3);sparse.append(tuple(t[:,j] for j in range(3)))
    read_wires=set(sparse[0][1])|set(sparse[1][1])
    for h in c.heads:read_wires.update(h.q[1]);read_wires.update(h.k[1]);read_wires.update(h.v)
    if token_inputs and c.input_w[0] in read_wires:raise ValueError('raw token input wire requires dynamic-input evaluator')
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
    for i,(old,new) in enumerate(zip(c.heads,heads)):
        if a[28] and a[a[28]+i]:
            # Native pages contain the full padded key width, including zero
            # query coordinates omitted from the legacy compact C storage.
            new.nq=old.hd;new.hd=old.hd;new.scale=old.scale
        else:assert old.hd==new.hd
    net=SimpleNamespace(lo=0,S=len(c.ftable),n=c.n,nb=code_bits,V=len(c.ftable),depth=c.depth,
        TREAL=c.TREAL,fnames=names,ftable=c.ftable,fw=c.fw,pnames=pnames,pw=c.pw,
        cw=np.r_[c.cw,c.input_w[token_inputs:]],cv=np.r_[c.cv,np.array(fixed_inputs,np.int64)],
        op_w=operations[:,1],op_d=operations[:,0],op_l=sparse[0],op_g=sparse[1],heads=heads,
        fire_w=c.fire_w,notfire_w=c.notfire_w,out_w=c.out_w)
    return net


class PreparedStream:
    """Prepare one pinned graph once, then allocate independent CPU histories.

    Graph buffers and library code are read-only by contract. Keep this object
    scoped to an immutable package. C contexts must be used serially: selecting
    the active context and evaluating it is not a thread-safe operation.
    """
    def __init__(self,path,identity,code_bits,fixed_inputs,work,*,all_outputs=False,virtual_pages=False):
        if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU verifier requires TERN_NO_GPU=1')
        from space.web import toolnets
        work=Path(work);work.mkdir(parents=True,exist_ok=True)
        net=normalized_net(path,identity,code_bits,fixed_inputs,virtual_pages=virtual_pages)
        self.readout_all=all_outputs;self.code_bits=code_bits
        artifact=np.load(path,mmap_mode='r')
        self.output_wires=np.array(artifact[artifact[18]:artifact[18]+artifact[19]],dtype=np.int64)
        source=ROOT/'space/web/tool_nets.c'
        library=work/('tool_nets_cpu_'+file_sha256(source)[:16]+'.dylib')
        if not library.exists():subprocess.run(['cc','-O3','-shared','-fPIC',str(source),'-o',str(library)],check=True,capture_output=True)
        ts=SimpleNamespace(V=net.V,v0=net.V,nb=net.nb,M=np.zeros(net.V,np.int64))
        self.wide_features=bool(net.ftable.min(initial=0)<-127 or net.ftable.max(initial=0)>127)
        self.blob=ctypes.create_string_buffer(toolnets.blob(ts,[SimpleNamespace(net=net)],wide_features=self.wide_features))
        self.lib=ctypes.CDLL(str(library.resolve()));self.artifact_capacity=net.TREAL;self.nb=net.nb
        for name,args,restype in [('tn_context_create',[ctypes.c_void_p,ctypes.c_int64],ctypes.c_void_p),
            ('tn_context_select',[ctypes.c_void_p],None),('tn_context_destroy',[ctypes.c_void_p],None),
            ('tn_feed',[ctypes.c_int64,ctypes.c_int64],ctypes.c_int),('tn_err',[],ctypes.c_int),
            ('tn_forced',[],ctypes.c_int64),('tn_out',[ctypes.c_int,ctypes.c_int],ctypes.c_int64),
            ('tn_page_reserve',[ctypes.c_int,ctypes.c_int,ctypes.c_int64],ctypes.c_int),
            ('tn_page_commit',[ctypes.c_int,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64),ctypes.c_int64],ctypes.c_int),
            ('tn_page_count',[ctypes.c_int,ctypes.c_int],ctypes.c_int64),
            ('tn_read_outputs',[ctypes.c_int,ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.POINTER(ctypes.c_int64)],ctypes.c_int)]:
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=restype
        self.library_sha256=file_sha256(library)
        self.page_capacities=(artifact[artifact[28]:artifact[28]+artifact[3]].copy()
                              if artifact[28] else np.zeros(artifact[3],np.int64))
        # toolnets.blob sorts heads stably by depth, while native descriptors
        # use original artifact order. Never silently install into a sibling.
        order=sorted(range(len(net.heads)),key=lambda h:net.heads[h].depth)
        self.page_head_map=np.argsort(order).astype(np.int64)
        self.virtual_pages=virtual_pages
        self.identity=identity;self.fixed_inputs=tuple(fixed_inputs)
        for values in (self.output_wires,self.page_capacities,self.page_head_map):values.setflags(write=False)

    def new_context(self,positions):
        """Fresh private state; no transition, page, K/V, or output reuse."""
        stream=Stream.__new__(Stream)
        stream._initialize(self,positions)
        return stream


class Stream:
    def __init__(self,path,identity,code_bits,fixed_inputs,work,positions,*,all_outputs=False,virtual_pages=False):
        prepared=PreparedStream(path,identity,code_bits,fixed_inputs,work,
                                all_outputs=all_outputs,virtual_pages=virtual_pages)
        self._initialize(prepared,positions)

    def _initialize(self,prepared,positions):
        if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU verifier requires TERN_NO_GPU=1')
        positions=operator.index(positions)
        if not 0<positions<=prepared.artifact_capacity:raise ValueError('requested history exceeds artifact capacity')
        self.prepared=prepared # retain immutable blob/library while any context lives
        for name in ('blob','lib','nb','code_bits','readout_all','output_wires','wide_features',
                     'library_sha256','page_capacities','page_head_map','virtual_pages'):
            setattr(self,name,getattr(prepared,name))
        self.position=0;self.capacity=positions
        self.output_values=np.empty(len(self.output_wires),np.int64)
        self.context=self.lib.tn_context_create(self.blob,positions)
        if not self.context:raise RuntimeError('CPU context allocation failed')
        self.lib.tn_context_select(self.context)
        for head,capacity in enumerate(self.page_capacities):
            if capacity and self.lib.tn_page_reserve(0,int(self.page_head_map[head]),int(capacity)):
                self.close();raise ValueError('CPU virtual-page capacity setup failed')

    def page_commit(self,desc,projected):
        if not self.virtual_pages:raise ValueError('page commit requires explicit virtual_pages=True')
        desc=np.asarray(desc);projected=np.asarray(projected)
        if desc.shape!=(5,) or desc.dtype!=np.int64 or projected.ndim!=1 or projected.dtype!=np.int64:
            raise ValueError('page descriptor/projected values require int64 vectors and five descriptor cells')
        head=int(desc[0])
        if not 0<=head<len(self.page_head_map):raise ValueError('page head outside artifact')
        mapped=np.array(desc,copy=True);mapped[0]=self.page_head_map[head]
        projected=np.ascontiguousarray(projected)
        self.lib.tn_context_select(self.context)
        if self.lib.tn_page_commit(0,mapped.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                                  projected.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),len(projected)):
            raise ValueError('page descriptor violates capacity/offset/clear/contiguous-slot contract')

    def page_counts(self):
        self.lib.tn_context_select(self.context)
        return np.array([self.lib.tn_page_count(0,int(h)) for h in self.page_head_map],np.int64)

    def feed(self,token):
        if self.position>=self.capacity:raise ValueError('CPU private capacity exhausted')
        self.lib.tn_context_select(self.context)
        if self.lib.tn_feed(int(token),self.position) or self.lib.tn_err():raise RuntimeError(f'CPU graph failed at {self.position}')
        self.position+=1
        return int(self.lib.tn_forced())

    def outputs(self):
        self.lib.tn_context_select(self.context)
        if self.readout_all:
            if self.lib.tn_read_outputs(0,self.output_wires.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                len(self.output_wires),self.output_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))):
                raise ValueError('normalized output map contains an invalid wire')
            return self.output_values.tolist()
        return [int(self.lib.tn_out(0,2+b)) for b in range(self.nb)]+[int(self.lib.tn_out(0,0)),int(self.lib.tn_out(0,1))]

    def close(self):
        if getattr(self,'context',None):self.lib.tn_context_destroy(self.context);self.context=None

    def __del__(self):self.close()
