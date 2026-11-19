"""NumPy port adapter for repository comparisons; generated program.py is stdlib-only."""
import ctypes
import numpy as np
from .reglu_export_runtime import Program


class ExportedNetwork:
    def __init__(self,directory):
        self.program=Program(directory)
        m=self.program.manifest
        self.layout=m['layout'];self.observer_layout=m['observers'];self.meta=m['meta']
        flat=np.frombuffer(self.program.fresh(),dtype=np.int64)
        self.initial={k:flat[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape'])
                      for k,v in self.layout.items()}

    def fresh(self):return {k:v.copy() for k,v in self.initial.items()}

    def step(self,flat):
        flat=np.ascontiguousarray(flat,dtype=np.int64)
        if flat.shape!=(self.program.nf,):raise ValueError('state ABI shape')
        output=np.empty(self.program.ny,np.int64);ptr=ctypes.POINTER(ctypes.c_int64)
        status=self.program.library.reglu_step(flat.ctypes.data_as(ptr),len(flat),output.ctypes.data_as(ptr),len(output))
        if status:raise ArithmeticError(f'Exported ReGLU overflow/allocation error {status}')
        return output

    def __call__(self,state):
        flat=np.concatenate([np.asarray(state[k],np.int64).ravel() for k in self.initial]) if self.initial else np.empty(0,np.int64)
        output=self.step(flat)
        def unpack(layout):
            return {k:output[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in layout.items()}
        return unpack(self.layout),unpack(self.observer_layout)
