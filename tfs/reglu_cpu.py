"""Physical evaluator for exported ReGLU weights, shared by any scalar circuit."""
import ctypes
import functools
import hashlib
import os
import subprocess
import sys
import numpy as np
from ternary.paths import ROOT


@functools.lru_cache(maxsize=1)
def kernel():
    src=ROOT/'tfs/reglu_cpu.c';key=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    directory=ROOT/'build/reglu_cpu';directory.mkdir(parents=True,exist_ok=True)
    lib=directory/f'{key}.so'
    if not lib.exists():
        temporary=lib.with_name(f'{key}.{os.getpid()}.tmp.so')
        subprocess.run(['clang','-O3','-std=c11','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',
                        str(src),'-o',str(temporary)],check=True)
        temporary.replace(lib)
    fn=ctypes.CDLL(str(lib)).reglu_eval
    fn.argtypes=[ctypes.c_int64]*5+[ctypes.POINTER(ctypes.c_int64)]*12
    fn.restype=ctypes.c_int
    return fn


def evaluate(initial,fw,ow,lp,li,lc,gp,gi,gc,yw,*features):
    if len(features)!=len(fw):raise ValueError(f'Expected {len(fw)} features, got {len(features)}')
    arrays=np.broadcast_arrays(*(np.asarray(x,np.int64) for x in features))
    shape=arrays[0].shape
    inputs=np.ascontiguousarray(np.stack(arrays,axis=-1).reshape(-1,len(arrays)))
    output=np.empty((len(inputs),len(yw)),np.int64)
    tensors=[np.ascontiguousarray(x,dtype=np.int64) for x in (initial,fw,ow,lp,li,lc,gp,gi,gc,yw,inputs,output)]
    pointers=[x.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) for x in tensors]
    status=kernel()(len(inputs),len(initial),len(fw),len(ow),len(yw),*pointers)
    if status:raise ArithmeticError(f'ReGLU evaluator overflow/allocation error {status}')
    return tuple(output[:,j].reshape(shape) for j in range(len(yw)))
