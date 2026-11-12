"""A single sparse scalar ReGLU program: no tensor or semantic opcodes.

The runtime ABI packs/unpacks named state only. All value-dependent routing and
numerical work is in the exported sparse weights and fixed wire addresses.
"""
import ctypes
import json
from pathlib import Path
import numpy as np
from .reglu_cpu import kernel


class Builder:
    def __init__(self):
        self.size=0;self.capacity=1024
        self.values=np.zeros(self.capacity,np.int64);self.known=np.zeros(self.capacity,bool)
        self.constants={};self.parts=[]
        self.zero=self.const(0);self.one=self.const(1)

    def allocate(self,n):
        start=self.size;self.size+=n
        if self.size>self.capacity:
            self.capacity=max(self.size,2*self.capacity)
            self.values=np.pad(self.values,(0,self.capacity-len(self.values)))
            self.known=np.pad(self.known,(0,self.capacity-len(self.known)))
        return np.arange(start,self.size,dtype=np.int64)

    def const(self,value):
        value=np.asarray(value,np.int64);unique,inverse=np.unique(value,return_inverse=True)
        ids=[]
        for v in unique:
            v=int(v)
            if v not in self.constants:
                w=int(self.allocate(1)[0]);self.constants[v]=w;self.values[w]=v;self.known[w]=True
            ids.append(self.constants[v])
        return np.asarray(ids,np.int64)[inverse].reshape(value.shape)

    def literal(self,x):
        if not np.all(self.known[x]):raise ValueError('Compile-time constant required')
        return self.values[x]

    def gate(self,left,lc,right,rc):
        """Batch of scalar affine(left) * ReLU(affine(right)). Trit coefficients."""
        left=np.asarray(left,np.int64);right=np.asarray(right,np.int64)
        n=len(left);lc=np.broadcast_to(lc,left.shape);rc=np.broadcast_to(rc,right.shape)
        if not n:return np.empty(0,np.int64)
        kl=np.all(self.known[left],axis=1);kg=np.all(self.known[right],axis=1)
        lv=np.zeros(n,np.int64);gv=np.zeros(n,np.int64)
        for mask,ids,coeff,dest in ((kl,left,lc,lv),(kg,right,rc,gv)):
            if np.any(mask):
                # Exact compile-time integers; reject out-of-domain constants.
                vals=(self.values[ids[mask]].astype(object)*coeff[mask]).sum(axis=1)
                if any(not -(1<<63)<=v<1<<63 for v in vals):raise OverflowError('Constant affine overflow')
                dest[mask]=vals
        out=np.empty(n,np.int64);done=(kl&(lv==0))|(kg&(gv<=0))
        out[done]=self.zero
        both=kl&kg&~done
        if np.any(both):
            vals=lv[both].astype(object)*np.maximum(gv[both],0)
            if any(not -(1<<63)<=v<1<<63 for v in vals):raise OverflowError('Constant ReGLU overflow')
            out[both]=self.const(np.asarray(vals,np.int64));done|=both
        if left.shape[1]==1:
            alias=kg&(gv==1)&(lc[:,0]==1)&~done
            out[alias]=left[alias,0];done|=alias
        live=~done
        if np.any(live):
            ids=self.allocate(int(live.sum()));out[live]=ids
            self.parts.append((ids,left[live].copy(),lc[live].copy(),right[live].copy(),rc[live].copy()))
        return out

    def affine(self,*terms):
        arrays=np.broadcast_arrays(*(x for x,c in terms));shape=arrays[0].shape
        x=np.stack(arrays,axis=-1).reshape(-1,len(arrays))
        # Identical scalar forms share a wire, including repeated phase weights.
        unique,inverse=np.unique(x,axis=0,return_inverse=True)
        y=self.gate(unique,np.array([c for x,c in terms]),np.full((len(unique),1),self.one),1)
        return y[inverse].reshape(shape)

    def add(self,a,b):
        a,b=np.broadcast_arrays(a,b);out=self.affine((a,1),(b,1))
        out=np.where(self.known[a]&(self.values[a]==0),b,out)
        return np.where(self.known[b]&(self.values[b]==0),a,out)
    def sub(self,a,b):
        a,b=np.broadcast_arrays(a,b);out=self.affine((a,1),(b,-1))
        out=np.where(a==b,self.zero,out)
        return np.where(self.known[b]&(self.values[b]==0),a,out)
    def neg(self,a):return self.affine((a,-1))
    def relu(self,a):
        a=np.asarray(a);u,inv=np.unique(a,return_inverse=True)
        y=self.gate(np.full((len(u),1),self.one),1,u[:,None],1)
        return y[inv].reshape(a.shape)
    def mul(self,a,b):
        a,b=np.broadcast_arrays(a,b);shape=a.shape
        pairs,inv=np.unique(np.stack([a.ravel(),b.ravel()],axis=1),axis=0,return_inverse=True)
        aa,bb=pairs[:,0:1],pairs[:,1:2]
        p=self.gate(aa,1,bb,1);n=self.gate(aa,1,bb,-1)
        return self.sub(p,n)[inv].reshape(shape)
    def maximum(self,a,b):return self.add(b,self.relu(self.sub(a,b)))
    def absolute(self,a):return self.add(self.relu(a),self.relu(self.neg(a)))
    def positive(self,a):return self.sub(self.relu(a),self.relu(self.sub(a,self.one)))
    def sign(self,a):return self.sub(self.positive(a),self.positive(self.neg(a)))
    def select(self,c,a,b):return self.add(b,self.mul(c,self.sub(a,b)))
    def clip(self,a,limit):
        return self.add(self.sub(self.relu(self.add(a,self.const(limit))),self.relu(self.sub(a,self.const(limit)))),self.const(-limit))

    def reduce_sum(self,a,axis,keepdims=False):
        a=np.asarray(a);axis=axis%a.ndim;z=np.moveaxis(a,axis,-1);shape=z.shape[:-1]
        rows=z.reshape(-1,z.shape[-1]);y=self.gate(rows,1,np.full((len(rows),1),self.one),1).reshape(shape)
        return np.expand_dims(y,axis) if keepdims else y
    def reduce_max(self,a,axis,keepdims=False):
        axis=axis%a.ndim;z=np.moveaxis(a,axis,-1)
        while z.shape[-1]>1:
            n=z.shape[-1]//2;v=self.maximum(z[...,:2*n:2],z[...,1:2*n:2])
            z=np.concatenate([v,z[...,-1:]],axis=-1) if z.shape[-1]%2 else v
        y=z[...,0];return np.expand_dims(y,axis) if keepdims else y
    def matmul(self,a,b):
        av=a.ndim==1;bv=b.ndim==1
        if av:a=a[None,:]
        if bv:b=b[:,None]
        product=self.mul(a[..., :, :,None],b[...,None,:,:])
        out=self.reduce_sum(product,-2)
        if av:out=np.squeeze(out,-2)
        if bv:out=np.squeeze(out,-1)
        return out

    def unsigned_down(self,a,shift):
        """Magnitude quotient/remainder by a power of two, via fixed gates."""
        rem=a;q=np.broadcast_to(self.zero,a.shape)
        for bit in range(62,shift-1,-1):
            p=self.const(1<<bit)
            take=self.sub(self.one,self.positive(self.sub(p,rem)))
            rem=self.sub(rem,self.mul(take,p))
            q=self.add(q,self.mul(take,self.const(1<<(bit-shift))))
        return q,rem
    def shift(self,a,shift,rounded=False):
        if not 0<=shift<=62:raise ValueError('shift outside 0..62')
        if not shift:return a
        if rounded:a=self.add(a,self.const(1<<(shift-1)))
        q,r=self.unsigned_down(self.absolute(a),shift)
        negative=self.positive(self.neg(a))
        return self.sub(self.mul(self.sign(a),q),self.mul(negative,self.positive(r)))
    def cast(self,a,dtype):
        dt=np.dtype(dtype)
        if dt==np.dtype(bool):return self.positive(self.absolute(a))
        if dt==np.dtype('int64'):return a
        if dt.kind!='i' or dt.itemsize not in (1,4):raise ValueError('Unsupported cast')
        bits=8*dt.itemsize;_,r=self.unsigned_down(self.absolute(a),bits)
        r=self.mul(self.sign(a),r);half=1<<(bits-1)
        high=self.positive(self.sub(r,self.const(half-1)))
        low=self.positive(self.sub(self.const(-half),r))
        return self.add(self.sub(r,self.mul(high,self.const(1<<bits))),self.mul(low,self.const(1<<bits)))

    def circuit(self,program,features):
        initial,fw,ow,lp,li,lc,gp,gi,gc,yw=program
        features=np.broadcast_arrays(*features);shape=features[0].shape;n=features[0].size
        wires=np.broadcast_to(self.const(initial)[:,None],(len(initial),n)).copy()
        for i,w in enumerate(fw):wires[w]=features[i].ravel()
        for i,w in enumerate(ow):
            l=slice(lp[i],lp[i+1]);g=slice(gp[i],gp[i+1])
            wires[w]=self.gate(wires[li[l]].T,lc[l],wires[gi[g]].T,gc[g])
        return tuple(wires[w].reshape(shape) for w in yw)

    def finish(self,inputs,outputs):
        # Static sparse forms are flattened; there are no callable subnetworks.
        needed=np.zeros(self.size,bool);needed[np.asarray(outputs,np.int64)]=True
        needed[np.asarray(inputs,np.int64)]=True
        parts=[]
        for o,l,c,g,d in reversed(self.parts):
            live=needed[o]
            if np.any(live):
                o,l,c,g,d=o[live],l[live],c[live],g[live],d[live]
                needed[l]=True;needed[g]=True;parts.append((o,l,c,g,d))
        retained=np.flatnonzero(needed);remap=np.empty(self.size,np.int64)
        self.retained=retained  # builder wire of each final wire: provenance only (tfs/reglu_lens.py)
        remap[retained]=np.arange(len(retained))
        ow=[];li=[];lc=[];gi=[];gc=[];nl=[];ng=[]
        for o,l,c,g,d in reversed(parts):
            o,l,g=remap[o],remap[l],remap[g]
            ow.append(o);li.append(l.ravel());lc.append(c.ravel());gi.append(g.ravel());gc.append(d.ravel())
            nl.append(np.full(len(o),l.shape[1],np.int64));ng.append(np.full(len(o),g.shape[1],np.int64))
        cat=lambda xs:np.concatenate(xs) if xs else np.empty(0,np.int64)
        return dict(initial=self.values[retained].copy(),fw=remap[np.asarray(inputs,np.int64)],ow=cat(ow),
            lp=np.r_[0,np.cumsum(cat(nl))],li=cat(li),lc=cat(lc),gp=np.r_[0,np.cumsum(cat(ng))],gi=cat(gi),gc=cat(gc),
            yw=remap[np.asarray(outputs,np.int64)])


class Network:
    ORDER=('initial','fw','ow','lp','li','lc','gp','gi','gc','yw')
    def __init__(self,program,initial,layout,observers,meta):
        self.validate(program)
        self.program=program;self.initial=initial;self.layout=layout;self.observer_layout=observers;self.meta=meta
        self._arrays=[np.ascontiguousarray(program[k],dtype=np.int64) for k in self.ORDER]
        self._ptrs=[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) for a in self._arrays]
    @staticmethod
    def validate(p):
        if set(p)!=set(Network.ORDER):raise ValueError('Invalid ReGLU arrays')
        if any(v.ndim!=1 or v.dtype!=np.dtype('int64') for v in p.values()):raise ValueError('Expected int64 vectors')
        nw=len(p['initial']);n=len(p['ow'])
        for key in ('fw','ow','li','gi','yw'):
            if np.any(p[key]<0) or np.any(p[key]>=nw):raise ValueError('Wire outside activation bank')
        if np.any(np.diff(p['ow'])<=0):raise ValueError('Non-SSA output wires')
        for prefix in ('l','g'):
            ptr,idx,coeff=p[prefix+'p'],p[prefix+'i'],p[prefix+'c']
            if len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(idx) or np.any(np.diff(ptr)<0) or len(idx)!=len(coeff):
                raise ValueError('Invalid sparse form')
            if not np.all((coeff==1)|(coeff==-1)):raise ValueError('Non-ternary coefficient')
            for start in range(0,n,65536):
                stop=min(start+65536,n);outputs=np.repeat(p['ow'][start:stop],np.diff(ptr[start:stop+1]))
                if np.any(idx[ptr[start]:ptr[stop]]>=outputs):raise ValueError('Noncausal wire')

    def fresh(self):return {k:v.copy() for k,v in self.initial.items()}
    def step(self,flat):
        flat=np.ascontiguousarray(flat,dtype=np.int64)
        if flat.shape!=(len(self.program['fw']),):raise ValueError('State ABI shape mismatch')
        output=np.empty(len(self.program['yw']),np.int64)
        pointers=self._ptrs+[x.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) for x in (flat,output)]
        status=kernel()(1,len(self.program['initial']),len(flat),len(self.program['ow']),len(output),*pointers)
        if status:raise ArithmeticError(f'Flat ReGLU overflow/allocation error {status}')
        return output
    def __call__(self,state):
        flat=np.concatenate([np.asarray(state[k],np.int64).ravel() for k in self.initial])
        result=self.step(flat)
        def unpack(layout):
            return {k:result[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in layout.items()}
        return unpack(self.layout),unpack(self.observer_layout)
    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        np.savez(path/'weights.npz',**self.program);np.savez(path/'initial.npz',**self.initial)
        (path/'network.json').write_text(json.dumps(dict(layout=self.layout,observers=self.observer_layout,meta=self.meta),indent=2)+'\n')
    @classmethod
    def load(cls,path):
        path=Path(path);d=json.loads((path/'network.json').read_text())
        return cls(dict(np.load(path/'weights.npz',allow_pickle=False)),dict(np.load(path/'initial.npz',allow_pickle=False)),d['layout'],d['observers'],d['meta'])
