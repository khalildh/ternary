"""Standalone stdlib-only interface to the generated program; copied as program.py.

Input/output files are little-endian int64 vectors in manifest port order.
step() exposes all raw state/observer scalars before ABI narrowing. Feedback
casts match the declared bool/int8/int32/int64 state ports.
"""
import argparse
from array import array
import ctypes
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


class Program:
    def __init__(self,directory):
        self.directory=Path(directory).resolve()
        self.manifest=json.loads((self.directory/'manifest.json').read_text())
        build=json.loads((self.directory/'build.json').read_text())
        if self.manifest['format']!='standalone-reglu-c-v1':raise ValueError('export format')
        if sha(self.directory/'manifest.json')!=build['source_manifest_sha256']:raise ValueError('manifest identity')
        if sha(self.directory/'program.so')!=build['library_sha256']:raise ValueError('program identity')
        self.nf,self.ny=self.manifest['inputs'],self.manifest['outputs']
        self.library=ctypes.CDLL(str(self.directory/'program.so'))
        pointer=ctypes.POINTER(ctypes.c_int64)
        self.library.reglu_step.argtypes=[pointer,ctypes.c_uint64,pointer,ctypes.c_uint64]
        self.library.reglu_step.restype=ctypes.c_int
        self.library.reglu_initial.argtypes=[pointer,ctypes.c_uint64]
        self.library.reglu_initial.restype=ctypes.c_int

    def fresh(self):
        out=array('q',[0])*self.nf
        status=self.library.reglu_initial((ctypes.c_int64*self.nf).from_buffer(out),self.nf)
        if status:raise RuntimeError('initial ABI error')
        return out

    def step(self,values):
        if len(values)!=self.nf:raise ValueError('state ABI shape')
        data=values if isinstance(values,array) and values.typecode=='q' else array('q',map(int,values))
        output=array('q',[0])*self.ny
        status=self.library.reglu_step((ctypes.c_int64*self.nf).from_buffer(data),self.nf,
                                      (ctypes.c_int64*self.ny).from_buffer(output),self.ny)
        if status:raise ArithmeticError(f'Exported ReGLU overflow/allocation error {status}')
        return output

    def feedback(self,output):
        state=array('q',output[:self.nf])
        for port in self.manifest['layout'].values():
            dtype=port['dtype']
            if dtype=='int64':continue
            for i in range(port['start'],port['stop']):
                if dtype=='bool':state[i]=int(state[i]!=0)
                else:
                    bits=8 if dtype=='int8' else 32
                    state[i]=((state[i]+(1<<(bits-1)))%(1<<bits))-(1<<(bits-1))
        return state


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--ticks',type=int,default=1)
    p.add_argument('--until-stop',action='store_true');a=p.parse_args()
    if a.ticks<1:raise ValueError('positive tick bound required')
    program=Program(Path(__file__).parent)
    state=program.fresh()
    if a.input:
        state=array('q');state.frombytes(a.input.read_bytes())
        if sys.byteorder!='little':state.byteswap()
    stopped=program.manifest['observers'].get('stopped')
    if a.until_stop and not stopped:raise ValueError('no stopped observer')
    for tick in range(a.ticks):
        output=program.step(state)
        if a.until_stop and output[stopped['start']]:break
        state=program.feedback(output)
    if sys.byteorder!='little':output.byteswap()
    a.output.write_bytes(output.tobytes())
    print(json.dumps(dict(ticks=tick+1,output_sha256=sha(a.output),gpu_used=False)))


if __name__=='__main__':main()
