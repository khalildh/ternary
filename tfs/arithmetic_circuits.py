"""Exported arithmetic weights and compile-time bindings to the recurrent graph."""
from pathlib import Path
import subprocess
import sys
import weakref
import numpy as np
from ternary.paths import ROOT
from .region import NumericCircuit
from .reglu_cpu import evaluate

SPECS={'div63':('div',63),'div32':('div',32),'sqrt63':('sqrt',63),
       **{f'small{n}':('small',n) for n in (3,6,16,19,26,33)},
       'gain':('gain',0),'setup':('setup',0),'round32':('round32',0),'exp':('exp',0)}


def export(directory, *, round_bits=63, checked=False):
    """Export round32 with a 33..63-bit input width (63 by default).

    Explicit round_bits=40 reproduces the historical width. With checked=True,
    round32 and gain also output a fault for inputs outside their decomposition
    domain. Fault outputs are disabled by default.
    """
    if type(round_bits) is not int or not 33 <= round_bits <= 63:
        raise ValueError('round_bits must be 33..63')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for name,(kind,bits) in SPECS.items():
        if name == 'round32': bits = round_bits
        out=directory/name;out.mkdir(exist_ok=True)
        extra=['checked'] if checked and name in ('round32','gain') else []
        subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/arithmetic_net.tern'),
            kind,str(bits),str(out),*extra],cwd=ROOT,check=True)
    return directory


class Circuit:
    def __init__(self,path):
        p=NumericCircuit(path,2);net=p.net
        self.names=list(net.names);self.features=[n for n in p.inputs if n!='code0']
        # NumericCircuit.inputs contains only non-code named numeric features.
        self.features=[n for n in self.features if n in ('a','b')]
        def sparse(side):
            rows,idx,coeff=side;order=np.argsort(rows,kind='stable')
            ptr=np.concatenate([[0],np.cumsum(np.bincount(rows,minlength=len(net.op_w)))])
            return ptr,idx[order],coeff[order]
        self.program=[net.inputs(np.zeros(1,np.int64))[:,0],np.array([p.inputs[n] for n in self.features]),
            net.op_w,*sparse(net.op_l),*sparse(net.op_g),np.array(list(net.names.values()))]
        self.stats=net.stats()

    def __call__(self,*features):return dict(zip(self.names,evaluate(*self.program,*features)))

    def bind(self,graph,*features):
        if not hasattr(self,'bindings'):self.bindings=weakref.WeakKeyDictionary()
        if graph not in self.bindings:self.bindings[graph]=[graph.const(a) for a in self.program]
        output=graph.op('reglu_network',*self.bindings[graph],*features)
        return {name:graph.op('tuple_item',output,index=i) for i,name in enumerate(self.names)}


def load(directory):return {name:Circuit(Path(directory)/name) for name in SPECS}
