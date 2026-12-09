"""Lossy fixed-weight SDR encodings; no claim of an inverse or named concepts."""
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def topk(x, k):
    x = np.asarray(x)
    if x.ndim != 2 or not 0 < k <= x.shape[1] or not np.isfinite(x).all():
        raise ValueError('finite matrix and 0 < k <= width required')
    # Stable tie handling is independent of row/candidate identity.
    idx = np.argsort(-x, axis=1, kind='stable')[:, :k]
    bits = np.zeros(x.shape, bool)
    np.put_along_axis(bits, idx, True, axis=1)
    return bits


class Encoder:
    def __init__(self, width=128, bits=2048, k=40, seed=41):
        self.width, self.bits, self.k = width, bits, k
        self.projection = (np.eye(width, dtype=np.float32) if width == bits else
                           np.random.default_rng(seed).standard_normal((width,bits)).astype(np.float32) / np.sqrt(width))

    def encode(self, x):
        return topk(np.asarray(x) @ self.projection, self.k)

    def backproject(self, bits):
        """Heuristic direction, not an inverse: sum active projection columns."""
        return unit(bits.astype(np.float32) @ self.projection.T)


def overlap(a, b, batch=64):
    """Exact popcount(AND), including widths not divisible by eight."""
    a, b = np.packbits(a, axis=1), np.packbits(b, axis=1)
    lut = np.array([i.bit_count() for i in range(256)], np.uint8)
    out = np.empty((len(a),len(b)), np.int32)
    for c in range(0,len(a),batch):
        out[c:c+batch] = lut[a[c:c+batch,None,:] & b[None,:,:]].sum(-1)
    return out


def ranking(scores, truth=None):
    """Expected top-1 under uniform tie breaking, plus strict accuracy and ties."""
    truth = np.arange(len(scores)) if truth is None else np.asarray(truth)
    maximum = scores.max(1)
    correct = scores[np.arange(len(scores)),truth] == maximum
    ties = (scores == maximum[:,None]).sum(1)
    return dict(top1=float(np.mean(correct/ties)), strict_top1=float(np.mean(correct & (ties==1))),
                tied_queries=float(np.mean(ties>1)), n=len(scores), candidates=scores.shape[1])


def permuted_and(a,b,c,seed=1):
    rng = np.random.default_rng(seed)
    return a[:,rng.permutation(a.shape[1])] & b[:,rng.permutation(b.shape[1])] & c[:,rng.permutation(c.shape[1])]


class TriadicMemory:
    """Explicit sparse associative tensor, with three indexes. Not invertible AND.

    Stores a counter for each active triple. Query any two roles by summing
    their incident counters. Storage grows with the number of associations.
    """
    def __init__(self, width):
        self.width = width
        self.tables = [{},{},{}]

    def write(self, x,y,z):
        active = [np.flatnonzero(v) for v in (x,y,z)]
        for missing in range(3):
            known = [i for i in range(3) if i != missing]
            table = self.tables[missing]
            for a in active[known[0]]:
                for b in active[known[1]]:
                    key = (int(a),int(b))
                    row = table.setdefault(key,{})
                    for c in active[missing]: row[int(c)] = row.get(int(c),0)+1

    def read(self, a,b,missing):
        scores = np.zeros(self.width, np.int64)
        for i in np.flatnonzero(a):
            for j in np.flatnonzero(b):
                for k,v in self.tables[missing].get((int(i),int(j)),{}).items(): scores[k] += v
        return scores


def pack_active_indices(codes):
    """Fixed-k rows: sorted indices, little-endian ceil(log2(width)) bits each.

    Width and k are shared table metadata, not repeated in each row. No values
    are stored because every active position is 1. Padding bits are zero.
    """
    codes=np.asarray(codes,dtype=bool)
    if codes.ndim!=2 or not 2<=codes.shape[1]<=65536 or not len(codes):
        raise ValueError('nonempty matrix with width in 2..65536 required')
    counts=codes.sum(1);k=int(counts[0])
    if not k or not np.all(counts==k): raise ValueError('fixed positive sparsity required')
    width=codes.shape[1];nbits=(width-1).bit_length()
    indices=np.nonzero(codes)[1].reshape(len(codes),k).astype(np.uint16)
    bits=((indices[:,:,None]>>np.arange(nbits,dtype=np.uint16))&1).reshape(len(codes),-1)
    return np.packbits(bits,axis=1,bitorder='little'),width,k


def unpack_active_indices(payload,width,k):
    payload=np.asarray(payload)
    if not 2<=width<=65536 or not 0<k<=width: raise ValueError('invalid width or sparsity')
    nbits=(width-1).bit_length();needed=k*nbits
    if payload.dtype!=np.uint8 or payload.ndim!=2 or payload.shape[1]!=(needed+7)//8:
        raise ValueError('invalid packed payload shape or dtype')
    bits=np.unpackbits(payload,axis=1,bitorder='little')
    if np.any(bits[:,needed:]): raise ValueError('nonzero padding bits')
    values=(bits[:,:needed].reshape(len(payload),k,nbits).astype(np.uint32)*(1<<np.arange(nbits,dtype=np.uint32))).sum(-1).astype(np.uint16)
    if np.any(values>=width) or np.any(values[:,1:]<=values[:,:-1]):
        raise ValueError('indices must be in range, unique, and sorted')
    return values


def packed_index_overlap(queries,gallery,width,k,batch=128):
    """Exact set intersection from packed storage; never expand a dense bitset.

    Decode only a gallery tile into uint16 indices. The temporary membership
    table in np.isin is shared by the tile, not allocated per stored code.
    """
    qi=unpack_active_indices(queries,width,k)
    result=np.empty((len(queries),len(gallery)),np.int32)
    for start in range(0,len(gallery),batch):
        gi=unpack_active_indices(gallery[start:start+batch],width,k)
        for row,q in enumerate(qi):
            result[row,start:start+len(gi)]=np.isin(gi,q,kind='table').sum(1)
    return result
