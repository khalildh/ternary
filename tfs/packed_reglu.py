"""Packed recurrent ReGLU executor: keeps uint32 wiring, sign bits and sparse constants.

The .npz ZIP layer is decoded once. Gate execution never expands the packed
weights, indices, or initial activation template to the old int64 program.
"""
import ctypes
import functools
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
import math
import tempfile
from ternary.paths import ROOT
import subprocess
import sys
import numpy as np

INDEX_KEYS=('fw','ow','lp','li','gp','gi','yw')
U32=ctypes.POINTER(ctypes.c_uint32)
U8=ctypes.POINTER(ctypes.c_uint8)
I64=ctypes.POINTER(ctypes.c_int64)


@functools.lru_cache(maxsize=1)
def kernel():
    src=Path(__file__).with_name('packed_reglu_cpu.c')
    tag=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    directory=ROOT/'build/packed_reglu_cpu';directory.mkdir(parents=True,exist_ok=True)
    lib=directory/(tag+'.so')
    if not lib.exists():
        fd,name=tempfile.mkstemp(suffix='.so',dir=directory);os.close(fd);tmp=Path(name)
        try:
            subprocess.run(['clang','-O3','-std=c11','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(src),'-o',str(tmp)],check=True)
            tmp.replace(lib)
        finally:tmp.unlink(missing_ok=True)
    fn=ctypes.CDLL(str(lib)).packed_reglu
    fn.argtypes=[ctypes.c_int64]*5+[U32,I64,U32,U32,U32,U32,U8,U32,U32,U8,U32,I64,I64]
    fn.restype=ctypes.c_int
    return fn


def validate(p):
    required=set(INDEX_KEYS)|{'lc_sign','gc_sign','lc_length','gc_length','constant_index','constant_value','wire_count','state_index','state_value','metadata'}
    if set(p)!=required:raise ValueError('Packed array set')
    u32=set(INDEX_KEYS)|{'lc_length','gc_length','constant_index','wire_count','state_index'}
    for k,a in p.items():
        dt='uint32' if k in u32 else 'int64' if k in ('constant_value','state_value') else 'uint8'
        if a.ndim!=1 or a.dtype!=np.dtype(dt):raise ValueError('Packed array dtype/shape: '+k)
    if len(p['wire_count'])!=1 or not p['wire_count'][0]:raise ValueError('Wire count')
    nw=int(p['wire_count'][0]);n=len(p['ow'])
    for k in ('fw','ow','li','gi','yw','constant_index'):
        if np.any(p[k]>=nw):raise ValueError('Wire bounds: '+k)
    if np.any(p['ow'][1:]<=p['ow'][:-1]):raise ValueError('Non-SSA outputs')
    if len(p['constant_index'])!=len(p['constant_value']):raise ValueError('Constants')
    if np.any(p['constant_index'][1:]<=p['constant_index'][:-1]):raise ValueError('Duplicate/unsorted constants')
    if len(p['state_index'])!=len(p['state_value']) or np.any(p['state_index']>=len(p['fw'])):raise ValueError('Initial state')
    if np.any(p['state_index'][1:]<=p['state_index'][:-1]):raise ValueError('Duplicate/unsorted initial state')
    if len(np.unique(p['fw']))!=len(p['fw']):raise ValueError('Duplicate input wires')
    for side in ('l','g'):
        ptr,idx,bits=p[side+'p'],p[side+'i'],p[side+'c_sign'];count=p[side+'c_length']
        if len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(idx) or np.any(ptr[1:]<ptr[:-1]):raise ValueError('Sparse offsets')
        if len(count)!=1 or count[0]!=len(idx) or len(bits)!=(len(idx)+7)//8:raise ValueError('Sign bit count')
        if len(idx)%8 and int(bits[-1]) & ~((1<<(len(idx)%8))-1):raise ValueError('Nonzero sign padding')
        for start in range(0,n,65536):
            stop=min(n,start+65536)
            ow=np.repeat(p['ow'][start:stop],np.diff(ptr[start:stop+1]))
            if np.any(idx[ptr[start]:ptr[stop]]>=ow):raise ValueError('Noncausal weights')


def validate_layout(d,nf,ny):
    layouts=[];cursor=0
    for name,end in (('layout',nf),('observers',ny)):
        ports=d.get(name)
        if not isinstance(ports,dict):raise ValueError('Port layout')
        for k,v in ports.items():
            if not isinstance(k,str) or not isinstance(v,dict):raise ValueError('Port entry')
            if type(v.get('start')) is not int or type(v.get('stop')) is not int:raise ValueError('Port offsets')
        ordered=dict(sorted(ports.items(),key=lambda kv:kv[1]['start']))
        for v in ordered.values():
            shape=v.get('shape');dtype=v.get('dtype')
            if not isinstance(shape,list) or any(type(x) is not int or x<0 for x in shape):raise ValueError('Port shape')
            if dtype not in ('int8','int32','int64','bool'):raise ValueError('Port dtype')
            if v['start']!=cursor or v['stop']!=cursor+math.prod(shape) or v['stop']>end:raise ValueError('Port span')
            cursor=v['stop']
        if cursor!=end:raise ValueError('Incomplete port layout')
        layouts.append(ordered)
    return tuple(layouts)


class PackedNetwork:
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        return cls(arrays)

    def __init__(self,p):
        p={k:np.ascontiguousarray(v) for k,v in p.items()};validate(p)
        d=json.loads(p['metadata'].tobytes())
        if d.get('format')!='packed-recurrent-reglu-v1':raise ValueError('Format')
        self.layout,self.observer_layout=validate_layout(d,len(p['fw']),len(p['yw']))
        if not isinstance(d.get('meta'),dict):raise ValueError('Metadata')
        self.meta=d['meta']
        for a in p.values():a.flags.writeable=False
        self.packed=MappingProxyType(p)
        flat=np.zeros(len(p['fw']),np.int64);flat[p['state_index']]=p['state_value']
        self.initial={}
        for k,v in self.layout.items():
            values=flat[v['start']:v['stop']];dt=np.dtype(v['dtype'])
            lo,hi=(0,1) if dt.kind=='b' else (np.iinfo(dt).min,np.iinfo(dt).max)
            if np.any(values<lo) or np.any(values>hi):raise ValueError('Initial state outside port dtype')
            self.initial[k]=values.astype(dt).reshape(v['shape'])
        keys=('constant_index','constant_value','fw','ow','lp','li','lc_sign','gp','gi','gc_sign','yw')
        types=(U32,I64,U32,U32,U32,U32,U8,U32,U32,U8,U32)
        self.ptrs=[p[k].ctypes.data_as(t) for k,t in zip(keys,types)]

    def fresh(self):return {k:v.copy() for k,v in self.initial.items()}

    def step(self,flat):
        flat=np.ascontiguousarray(flat,dtype=np.int64);p=self.packed
        if flat.shape!=(len(p['fw']),):raise ValueError('State ABI shape')
        out=np.empty(len(p['yw']),np.int64)
        status=kernel()(int(p['wire_count'][0]),len(flat),len(p['ow']),len(out),len(p['constant_index']),
            *self.ptrs,flat.ctypes.data_as(I64),out.ctypes.data_as(I64))
        if status:raise ArithmeticError(f'Packed ReGLU overflow/allocation error {status}')
        return out

    def __call__(self,state):
        flat=np.concatenate([np.asarray(state[k],np.int64).ravel() for k in self.initial]) if self.initial else np.empty(0,np.int64)
        output=self.step(flat)
        def unpack(layout):return {k:output[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in layout.items()}
        return unpack(self.layout),unpack(self.observer_layout)


def pack(network):
    """Encode an existing scalar graph losslessly; zero edges remain omitted."""
    p=network.program;out={};limit=np.iinfo(np.uint32).max
    if not 0<len(p['initial'])<=limit:raise ValueError('Wire count exceeds uint32 format')
    for key in INDEX_KEYS:
        a=p[key]
        if len(a)>limit or np.any(a<0) or np.any(a>limit):raise ValueError('uint32 bound: '+key)
        out[key]=a.astype(np.uint32)
    for key in ('lc','gc'):
        a=p[key]
        if len(a)>limit or not np.all((a==1)|(a==-1)):raise ValueError('Ternary coefficients required')
        out[key+'_sign']=np.packbits(a<0,bitorder='little')
        out[key+'_length']=np.array([len(a)],np.uint32)
    nz=np.flatnonzero(p['initial']);out['constant_index']=nz.astype(np.uint32)
    out['constant_value']=p['initial'][nz];out['wire_count']=np.array([len(p['initial'])],np.uint32)
    # State ports are the feedback prefix, in feature order. Refuse to silently
    # reorder an incompatible source ABI when packing a generic graph.
    order=list(dict(sorted(network.layout.items(),key=lambda kv:kv[1]['start'])))
    if order!=list(network.initial):raise ValueError('Source state/feedback order differs')
    state=np.concatenate([v.astype(np.int64).ravel() for v in network.initial.values()]) if network.initial else np.empty(0,np.int64)
    if len(state)!=len(p['fw']):raise ValueError('Source state/feature size differs')
    nz=np.flatnonzero(state);out['state_index']=nz.astype(np.uint32);out['state_value']=state[nz]
    metadata=dict(format='packed-recurrent-reglu-v1',layout=network.layout,observers=network.observer_layout,meta=network.meta)
    out['metadata']=np.frombuffer(json.dumps(metadata).encode(),np.uint8)
    return out


def unpack(network):
    """Explicit reference/debug conversion; never called by packed inference."""
    from .flat_reglu import Network
    data=network.packed;p={k:data[k].astype(np.int64) for k in INDEX_KEYS}
    for key in ('lc','gc'):
        signs=np.unpackbits(data[key+'_sign'],bitorder='little',count=int(data[key+'_length'][0]))
        p[key]=1-2*signs.astype(np.int64)
    p['initial']=np.zeros(int(data['wire_count'][0]),np.int64)
    p['initial'][data['constant_index']]=data['constant_value']
    return Network(p,network.fresh(),network.layout,network.observer_layout,network.meta)


def save(network,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:np.savez_compressed(f,**network.packed)


def program_digest(network):
    h=hashlib.sha256()
    for k,a in sorted(network.program.items()):
        h.update(json.dumps([k,a.dtype.str,list(a.shape)]).encode()+b'\n')
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ('pack','unpack'):
        q=sub.add_parser(action);q.add_argument('source',type=Path);q.add_argument('destination',type=Path)
    q=sub.add_parser('run');q.add_argument('weights',type=Path)
    q.add_argument('--case',default='["chain",2,3,0,4]');q.add_argument('--delta',type=int,default=0)
    a=p.parse_args()
    if a.action=='pack':
        from .flat_reglu import Network
        source=Network.load(a.source);packed=PackedNetwork(pack(source));restored=unpack(packed)
        if program_digest(source)!=program_digest(restored):raise AssertionError('Lossless packing failed')
        save(packed,a.destination)
        print(json.dumps(dict(path=str(a.destination),bytes=a.destination.stat().st_size,program_sha256=program_digest(source))))
    elif a.action=='unpack':unpack(PackedNetwork.load(a.source)).save(a.destination)
    else:
        from .recurrent_actor import Run
        from .actor_mid_data import prompt
        run=Run(PackedNetwork.load(a.weights));run.state['intervention_delta'][:]=a.delta
        run.run(prompt(json.loads(a.case)),run.graph.meta['capacity'])
        print(json.dumps(dict(answer_token_ids=run.public_answer(),tokens=run.tokens,microticks=run.ticks,halt=bool(run.regs['halt']))))
