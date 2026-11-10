"""Direct packed integer ReGLU execution on Apple Metal; no CPU fallback."""
import ctypes as C
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import weakref
import numpy as np
from ternary.paths import ROOT
from .packed_reglu import PackedNetwork,I64


@functools.lru_cache(maxsize=1)
def library():
    if sys.platform!='darwin':raise RuntimeError('Packed Metal executor requires macOS')
    source=Path(__file__).with_suffix('.m')
    tag=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    directory=ROOT/'build/packed_reglu_gpu';directory.mkdir(parents=True,exist_ok=True)
    path=directory/(tag+'.dylib')
    if not path.exists():
        fd,name=tempfile.mkstemp(suffix='.dylib',dir=directory);os.close(fd)
        try:
            subprocess.run(['clang','-O3','-std=c11','-fobjc-arc','-dynamiclib','-framework','Foundation',
                            '-framework','Metal',str(source),'-o',name],check=True)
            Path(name).replace(path)
        finally:Path(name).unlink(missing_ok=True)
    lib=C.CDLL(str(path))
    lib.prg_create.argtypes=[C.c_char_p]+[C.c_uint32]*5+[C.POINTER(C.c_void_p),C.POINTER(C.c_uint64),C.c_char_p,C.c_uint64]
    lib.prg_create.restype=C.c_void_p
    lib.prg_step.argtypes=[C.c_void_p,I64,I64,C.c_char_p,C.c_uint64];lib.prg_step.restype=C.c_int
    lib.prg_info.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_double),C.c_char_p,C.c_uint64]
    lib.prg_info.restype=None;lib.prg_free.argtypes=[C.c_void_p];lib.prg_free.restype=None
    return lib


class MetalPackedNetwork(PackedNetwork):
    """Same state ABI as PackedNetwork, with persistent GPU buffers and schedule.

    Loading performs CPU validation and graph levelization. All numerical gate
    execution is on the GPU. Each synchronous step copies input/output state,
    submits one Metal command buffer and waits for GPU completion.
    """
    def __init__(self,p):
        if os.environ.get('TERN_NO_GPU')=='1':raise RuntimeError('TERN_NO_GPU=1 forbids Metal execution')
        super().__init__(p)
        if len(self.packed['ow'])>np.iinfo(np.uint32).max//3:raise ValueError('GPU overflow record exceeds uint32')
        self._lock=threading.Lock();self._lib=library();self._handle=None
        keys=('constant_index','constant_value','fw','ow','lp','li','lc_sign','gp','gi','gc_sign','yw')
        arrays=[self.packed[k] for k in keys]
        pointers=(C.c_void_p*11)(*(a.ctypes.data for a in arrays));sizes=(C.c_uint64*11)(*(a.nbytes for a in arrays))
        error=C.create_string_buffer(4096);shader=Path(__file__).with_suffix('.metal').read_bytes()
        self._handle=self._lib.prg_create(shader,int(self.packed['wire_count'][0]),len(self.packed['fw']),
            len(self.packed['ow']),len(self.packed['yw']),len(self.packed['constant_index']),pointers,sizes,error,len(error))
        if not self._handle:raise RuntimeError(error.value.decode())
        self._finalizer=weakref.finalize(self,self._lib.prg_free,self._handle)

    def close(self):
        with self._lock:
            if self._handle:self._finalizer();self._handle=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def step(self,flat):
        flat=np.ascontiguousarray(flat,dtype=np.int64)
        if flat.shape!=(len(self.packed['fw']),):raise ValueError('State ABI shape')
        out=np.empty(len(self.packed['yw']),np.int64);error=C.create_string_buffer(4096)
        with self._lock:
            if not self._handle:raise RuntimeError('Metal network is closed')
            status=self._lib.prg_step(self._handle,flat.ctypes.data_as(I64),out.ctypes.data_as(I64),error,len(error))
        if status<0:raise RuntimeError(error.value.decode())
        if status:raise ArithmeticError(f'Packed Metal ReGLU overflow {status}')
        return out

    def info(self):
        stats=(C.c_uint64*4)();seconds=C.c_double();name=C.create_string_buffer(512)
        with self._lock:
            if not self._handle:raise RuntimeError('Metal network is closed')
            self._lib.prg_info(self._handle,stats,C.byref(seconds),name,len(name))
        return dict(device=name.value.decode(),levels=stats[0],submissions=stats[1],metal_buffer_bytes=stats[2],
                    schedule_bytes=stats[3],last_gpu_seconds=seconds.value,cpu_fallback=False)


if __name__=='__main__':
    import argparse,json
    from .recurrent_actor import Run
    from .actor_mid_data import prompt
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('weights',type=Path)
    parser.add_argument('--case',default='["chain",2,3,0,4]');parser.add_argument('--delta',type=int,default=0)
    args=parser.parse_args()
    with MetalPackedNetwork.load(args.weights) as net:
        run=Run(net);run.state['intervention_delta'][:]=args.delta
        run.run(prompt(json.loads(args.case)),net.meta['capacity'])
        print(json.dumps(dict(answer_token_ids=run.public_answer(),tokens=run.tokens,
            microticks=run.ticks,halt=bool(run.regs['halt']),metal=net.info())))
