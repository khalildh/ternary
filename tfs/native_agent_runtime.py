"""Standalone code-branch experiments, copied into an export as code_tools.py.

No NumPy, original archive, graph interpreter, or activation patching. A replay
transplants boolean branch decisions only; all arithmetic uses recipient values.
"""
from array import array
import ctypes

try:
    from .reglu_export_runtime import Program
except ImportError:
    # program.so is a ctypes library, not a Python extension; ordinary import
    # would prefer it to the neighboring program.py on CPython.
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('_native_program',Path(__file__).with_name('program.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    Program=module.Program


class CodeProgram(Program):
    def __init__(self,directory):
        super().__init__(directory)
        self.sites=self.manifest['native_analysis']['sites']
        self.nsites=len(self.sites)
        u8=ctypes.POINTER(ctypes.c_uint8);u64=ctypes.POINTER(ctypes.c_uint64)
        self.library.native_configure.argtypes=[ctypes.c_uint64,ctypes.c_int,u8,u8,u8,u64]
        self.library.native_configure.restype=ctypes.c_int
        self.library.native_clear.argtypes=[];self.library.native_clear.restype=None
        self.selected=bytearray(self.nsites);self.policy=0;self.donor=None
        self.counts=array('Q',[0])*(3*self.nsites)
        self.decisions=bytearray(self.nsites)

    def configure(self,component=None,*,mode='natural',donor=None,sites=None):
        modes={'natural':0,'close':1,'replay':2}
        if mode not in modes:raise ValueError('unknown policy')
        if component is not None and component not in {s['component'] for s in self.sites}:
            raise ValueError('unknown code component')
        if mode!='natural' and component is None:raise ValueError('select a component')
        if mode=='replay' and (donor is None or len(donor)!=self.nsites or any(x not in (0,1) for x in donor)):
            raise ValueError('replay requires one boolean per source site')
        if sites is not None:
            sites=tuple(sites)
            if any(type(i) is not int or not 0<=i<self.nsites or self.sites[i]['component']!=component for i in sites):
                raise ValueError('source sites must belong to the selected component')
            sites=set(sites)
        self.selected=bytearray(int(s['component']==component and (sites is None or s['id'] in sites)) for s in self.sites)
        self.policy=modes[mode];self.donor=None if donor is None else bytearray(donor)

    def step(self,values):
        self.decisions=bytearray(self.nsites)
        self.counts=array('Q',[0])*(3*self.nsites)
        selected=(ctypes.c_uint8*self.nsites).from_buffer(self.selected)
        donor=None if self.donor is None else (ctypes.c_uint8*self.nsites).from_buffer(self.donor)
        captured=(ctypes.c_uint8*self.nsites).from_buffer(self.decisions)
        stats=(ctypes.c_uint64*(3*self.nsites)).from_buffer(self.counts)
        status=self.library.native_configure(self.nsites,self.policy,selected,donor,captured,stats)
        if status:raise ValueError('native experiment ABI')
        try:return super().step(values)
        finally:self.library.native_clear()

    def profile(self):
        result={}
        for site in self.sites:
            row=result.setdefault(site['component'],dict(evaluations=0,positive=0,changed=0))
            offset=3*site['id']
            for j,name in enumerate(('evaluations','positive','changed')):row[name]+=int(self.counts[offset+j])
        return result
