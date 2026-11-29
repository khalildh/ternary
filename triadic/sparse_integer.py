"""Exact int64 sparse products for the large structured graph experiment."""
from contextlib import contextmanager
import numpy as np
from triadic.step_loops import H


@contextmanager
def sparse_integer_matmuls():
    from scipy.sparse import csr_matrix
    old_h, old_r, original = H.mm, H.R._mm, np.matmul
    counts = dict(matmuls=0, sparse=0)

    def product(a, b):
        if a.shape[0]*a.shape[1]*b.shape[1] < 100000:
            return original(a, b)
        da = np.count_nonzero(a)/a.size
        db = np.count_nonzero(b)/b.size
        if min(da, db) > .15:
            return original(a, b)
        counts['sparse'] += 1
        if da <= db:
            return csr_matrix(a) @ b
        return (csr_matrix(b.T) @ a.T).T

    def mm(a, b, *args, **kwargs):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':
            raise TypeError('floating-point matrix operand in integer experiment')
        counts['matmuls'] += 1
        a, b = a.astype(np.int64, copy=False), b.astype(np.int64, copy=False)
        if args or kwargs or a.ndim < 2 or b.ndim < 2:
            return original(a, b, *args, **kwargs)
        if a.ndim == b.ndim == 2:
            return product(a, b)
        shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        aa = np.broadcast_to(a, shape+a.shape[-2:])
        bb = np.broadcast_to(b, shape+b.shape[-2:])
        out = np.empty(shape+(a.shape[-2], b.shape[-1]), np.int64)
        for idx in np.ndindex(shape):
            out[idx] = product(aa[idx], bb[idx])
        return out

    H.mm = mm
    H.R._mm = lambda a, b, exact=False: mm(a, b)
    np.matmul = mm
    try:
        yield counts
    finally:
        H.mm, H.R._mm, np.matmul = old_h, old_r, original
