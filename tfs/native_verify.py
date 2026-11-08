"""Offline bounded batch verification of the exact normalized native artifacts.

No semantic feature callback, model inference or production dispatch lives here.
The integer head/ReGLU reference is shared with existing compiled-net checks;
runtime computation remains the Tern/Metal Engine.
"""
from pathlib import Path

import numpy as np
try:
    from scipy import sparse
except ImportError:
    sparse=None  # Optional exact-int64 acceleration; never a production backend.

from . import net as N
from .native import file_sha256


class Circuit(N.Net):
    def __init__(self,path,*,expected_sha256,code_bits=0,max_work_bytes=512*1024**2,term_chunk=1024):
        path=Path(path)
        if file_sha256(path)!=expected_sha256:raise ValueError('normalized verification artifact hash differs')
        a=np.load(path,mmap_mode='r')
        if a.ndim!=1 or a.dtype!=np.dtype('int64') or len(a)<32 or a[0] not in (1,2):
            raise ValueError('normalized verifier requires a supported flat int64 artifact')
        self.a=a;self.identity=expected_sha256;self.n=int(a[1]);self.depth=int(a[2]);self.nb=code_bits
        if type(term_chunk) is not int or term_chunk<1:raise ValueError('normalized term chunk must be positive')
        self.TREAL=int(a[8]);self.max_work_bytes=max_work_bytes;self.term_chunk=term_chunk
        self.input_w=a[a[16]:a[16]+a[17]];self.output_w=a[a[18]:a[18]+a[19]]
        self.fw=a[a[11]:a[11]+a[5]];self.pw=a[a[21]:a[21]+a[6]]
        self.ftable=a[a[14]:a[14]+a[7]*a[5]].reshape(int(a[7]),int(a[5]))
        constants=a[a[12]:a[12]+2*a[13]].reshape(-1,2)
        self.cw,self.cv=constants[:,0],constants[:,1]
        self.out_w=self.output_w[:code_bits]
        if len(self.output_w)<max(code_bits+2,1) and code_bits:
            raise ValueError('normalized forcing output map differs')
        self.fire_w=int(self.output_w[min(code_bits,len(self.output_w)-1)])
        self.notfire_w=int(self.output_w[min(code_bits+1,len(self.output_w)-1)])
        self.heads=[]
        for i in range(int(a[3])):
            p=int(a[9]+13*i);h=object.__new__(N.Head)
            h.name=f'head{i}';h.depth=int(a[p]);h.hd=int(a[p+1]);h.tgt=None
            exponent=0
            while 4**exponent<h.hd:exponent+=1
            if 4**exponent!=h.hd:raise ValueError('native head width is not an exact power of4')
            h.scale=1<<(6+exponent)
            q=a[a[p+3]:a[p+3]+3*a[p+4]].reshape(-1,3)
            k=a[a[p+5]:a[p+5]+3*a[p+6]].reshape(-1,3)
            h.q=tuple(q[:,j] for j in range(3));h.k=tuple(k[:,j] for j in range(3))
            h.v=a[a[p+7]:a[p+7]+a[p+2]];h.o=a[a[p+8]:a[p+8]+a[p+2]]
            self.heads.append(h)
        operations=a[a[10]:a[10]+6*a[4]].reshape(-1,6)
        self.by_depth=[]
        for depth in range(self.depth+1):
            rows=operations[operations[:,0]==depth]
            terms=[]
            for pointer,count in ((2,3),(4,5)):
                records=[]
                for local,row in enumerate(rows):
                    values=a[row[pointer]:row[pointer]+2*row[count]].reshape(-1,2)
                    records.extend((local,int(wire),int(coefficient)) for wire,coefficient in values)
                array=np.array(records,np.int64).reshape(-1,3)
                if not np.isin(array[:,2],[-1,0,1]).all():raise ValueError('normalized coefficient is not a trit')
                terms.append(tuple(array[:,j] for j in range(3)))
            self.by_depth.append((rows[:,1],*terms,[head for head in self.heads if head.depth==depth]))
        self.max_layer=max(len(layer[0]) for layer in self.by_depth)
        self.max_terms=max(max(len(layer[1][0]),len(layer[2][0])) for layer in self.by_depth)

    def inputs(self,rows):
        rows=np.asarray(rows,np.int64)
        if rows.ndim!=2 or rows.shape[1]!=len(self.input_w):raise ValueError('normalized explicit input map differs')
        T=len(rows)
        if not T:raise ValueError('normalized verification needs a nonempty enabled history')
        estimate=(8*self.n*T+16*self.max_layer*T+(64*T*T if self.heads else 0)+16*sum(head.hd for head in self.heads)*T+
                  8*min(self.term_chunk,self.max_terms)*T)
        if estimate>self.max_work_bytes:raise ValueError('bounded normalized verifier work budget exceeded')
        position=rows[:,int(self.a[25])-1] if self.a[25] else (
            np.arange(T) if self.heads or len(self.pw) else np.zeros(T,np.int64))
        limit=int(self.a[27]) if self.a[25] and self.a[27] else self.TREAL
        if T and (position.min()<0 or position.max()>=limit):raise ValueError('normalized position exceeds artifact capacity')
        values=np.zeros((self.n,T),np.int64)
        if len(self.fw):
            if not self.a[24]:raise ValueError('verification requires explicit device token input')
            ids=rows[:,int(self.a[24])-1]
            if T and (ids.min()<0 or ids.max()>=len(self.ftable)):raise ValueError('normalized token outside feature table')
            values[self.fw]=self.ftable[ids].T
        if len(self.pw):
            if self.a[26]==0:
                table=self.a[self.a[15]:self.a[15]+self.a[8]*self.a[6]].reshape(self.a[8],self.a[6])
                values[self.pw]=table[position].T
            else:
                specs=self.a[self.a[15]:self.a[15]+2*self.a[6]].reshape(-1,2)
                for wire,(kind,offset) in zip(self.pw,specs):
                    z=np.maximum(position+offset,0);aa=z>>10;bb=(z>>5)&31;cc=z&31
                    field=(position,(position==0),aa,bb,cc,aa*aa,bb*bb,cc*cc,aa*aa+bb*bb+cc*cc)[int(kind)]
                    values[wire]=field
        values[self.cw]=self.cv[:,None]
        values[self.input_w]=rows.T
        return values

    def ops(self,depth,values):
        outputs,left_terms,gate_terms,_=self.by_depth[depth]
        if not len(outputs):return
        T=values.shape[1]
        left=np.zeros((len(outputs),T),np.int64);gate=np.zeros_like(left)
        for (rows,wires,coefficients),target in ((left_terms,left),(gate_terms,gate)):
            for begin in range(0,len(rows),self.term_chunk):
                end=begin+self.term_chunk
                chunk=values[wires[begin:end]]  # Integer-array indexing is already a private copy.
                np.multiply(chunk,coefficients[begin:end,None],out=chunk)
                np.add.at(target,rows[begin:end],chunk)
        np.maximum(gate,0,out=gate)
        np.multiply(left,gate,out=left)
        values[outputs]=left

    def attend(self,h,Q,K,V,mask):
        # Native score scaling cancels exactly for its4^m head widths. Sparse
        # int64 multiplication avoids multiplying thousands of padded zeros in
        # FS/sort one-hot heads; it introduces no selector/semantic shortcut.
        qmax=max(abs(int(Q.min(initial=0))),abs(int(Q.max(initial=0))))
        kmax=max(abs(int(K.min(initial=0))),abs(int(K.max(initial=0))))
        if qmax*kmax*h.hd>np.iinfo(np.int64).max:raise ValueError('uncertified int64 attention score range')
        if sparse is not None and h.hd>64:
            scores=(sparse.csr_matrix(Q)@sparse.csr_matrix(K).T).toarray()
        else:scores=Q@K.T
        p=N.R.isoftmax(scores,mask)
        out=N.R.sat(N.R.rshr(N.R._mm(p,V,exact=True),N.R.F_P+N.R.F_H-N.R.F_X),32)
        exact=(p.max(axis=1)==1<<N.R.F_P)&np.all(out%32==0,axis=1)
        return N.R.rshr(out,5),exact

    def evaluate(self,rows,*,output_indices=None):
        # Large-vocabulary composition only materializes explicitly requested
        # force/source/mask cells, never V x T output copies.
        selected=self.output_w if output_indices is None else self.output_w[np.asarray(output_indices,np.intp)]
        if 8*len(selected)*len(rows)>self.max_work_bytes:
            raise ValueError('bounded verifier output map requires explicit selected cells')
        result=super().forward(rows)
        return result['vals'][selected].T
