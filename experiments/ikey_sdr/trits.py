"""Sparse signed {-1,0,+1} codes, exact packed storage, and signed memory."""
import numpy as np
from .sdr import Encoder,topk,unit,unpack_active_indices,TriadicMemory


def signed_topk(values,k):
    values=np.asarray(values)
    support=topk(np.abs(values),k)
    return (support*np.where(values<0,-1,1)).astype(np.int8)


class TritEncoder(Encoder):
    def encode(self,x):
        return signed_topk(np.asarray(x)@self.projection,self.k)

    def backproject(self,codes):
        return unit(codes.astype(np.float32)@self.projection.T)


def pack_trits(codes):
    codes=np.asarray(codes)
    if codes.ndim!=2 or not len(codes) or not 2<=codes.shape[1]<=32768:
        raise ValueError('nonempty code matrix of width 2..32768 required')
    if not np.isin(codes,[-1,0,1]).all():raise ValueError('only -1, 0, +1 are valid')
    count=np.count_nonzero(codes,axis=1);k=int(count[0])
    if not k or not np.all(count==k):raise ValueError('fixed positive sparsity required')
    indices=np.nonzero(codes)[1].reshape(len(codes),k).astype(np.uint16)
    signs=np.take_along_axis(codes,indices,axis=1)<0
    # Sorted index followed by its sign bit: 14 bits per entry at width 8192.
    words=(indices<<1)|signs.astype(np.uint16)
    nbits=(2*codes.shape[1]-1).bit_length()
    raw=((words[:,:,None]>>np.arange(nbits,dtype=np.uint16))&1).reshape(len(codes),-1)
    return np.packbits(raw,axis=1,bitorder='little'),codes.shape[1],k


def unpack_trit_words(payload,width,k):
    words=unpack_active_indices(payload,2*width,k)
    if np.any((words[:,1:]>>1)<=(words[:,:-1]>>1)):
        raise ValueError('one sign per unique active position required')
    return words


def unpack_trits(payload,width,k):
    words=unpack_trit_words(payload,width,k)
    return words>>1,np.where(words&1,-1,1).astype(np.int8)


def trit_overlap(queries,gallery,width,k,batch=128):
    """Exact integer dot product: same-sign matches minus opposite-sign matches."""
    qa=unpack_trit_words(queries,width,k)
    result=np.empty((len(queries),len(gallery)),np.int32)
    for start in range(0,len(gallery),batch):
        ga=unpack_trit_words(gallery[start:start+batch],width,k)
        for row,q in enumerate(qa):
            result[row,start:start+len(ga)]=np.isin(ga,q,kind='table').sum(1)-np.isin(ga,q^1,kind='table').sum(1)
    return result


class SignedTriadicMemory(TriadicMemory):
    """Sparse signed counter tensor; write x_i*y_j*z_k and read with signed keys."""
    def write(self,x,y,z):
        codes=(x,y,z);active=[np.flatnonzero(v) for v in codes]
        for missing in range(3):
            known=[i for i in range(3) if i!=missing];table=self.tables[missing]
            for a in active[known[0]]:
                for b in active[known[1]]:
                    row=table.setdefault((int(a),int(b)),{})
                    weight=int(codes[known[0]][a])*int(codes[known[1]][b])
                    for c in active[missing]:row[int(c)]=row.get(int(c),0)+weight*int(codes[missing][c])

    def read(self,a,b,missing):
        scores=np.zeros(self.width,np.int64)
        for i in np.flatnonzero(a):
            for j in np.flatnonzero(b):
                weight=int(a[i])*int(b[j])
                for k,v in self.tables[missing].get((int(i),int(j)),{}).items():scores[k]+=weight*v
        return scores
