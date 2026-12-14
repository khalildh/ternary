"""A serializable fixed integer tensor DAG and a branch-free-in-data evaluator.

No actor, token, decoder, block dispatch, cache update, or halt semantics live in
this executor. Every node is evaluated on every invocation. ReGLU wire banks are
private scratch buffers; recurrent inputs are never modified in place.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tern import intref_hybrid as H
from tern import intref as R
from tern import intref_train as RT
from .reglu_cpu import evaluate as reglu_network


def reglu_init(initial, values, wires):
    out=initial.copy();out[wires]=values;return out


def reglu_level(v,w,lr,lw,lc,gr,gw,gc):
    left=np.zeros(len(w),np.int64);gate=np.zeros(len(w),np.int64)
    np.add.at(left,lr,lc*v[lw]);np.add.at(gate,gr,gc*v[gw])
    v[w]=left*np.maximum(gate,0);return v


# Numerical kernels have only tensor arguments and static numerical attributes.
# In particular, none can invoke a decoder, choose a phase, or mutate a cache.
OPS={
    'add':np.add,'sub':np.subtract,'mul':np.multiply,'div':np.floor_divide,
    'maximum':np.maximum,'where':np.where,'abs':np.abs,'sign':np.sign,
    'matmul':np.matmul,'einsum':lambda *x, equation:np.einsum(equation,*x),
    'reshape':lambda x,shape:x.reshape(shape),
    'transpose':lambda x,axes:x.transpose(axes),
    'take':lambda x,indices,axis=0:np.take(x,indices,axis=axis),
    'slice':lambda x,start,stop:x[:,start:stop],
    'pack':lambda *x:np.concatenate([np.asarray(v).reshape(-1) for v in x]),
    'concat':lambda *x,axis:np.concatenate(x,axis=axis),
    'sum':lambda x,axis,keepdims=False:x.sum(axis=axis,keepdims=keepdims),
    'max':lambda x,axis,keepdims=False:x.max(axis=axis,keepdims=keepdims),
    'cast':lambda x,dtype:np.asarray(x).astype(dtype),
    'clip':lambda x,limit:H.clampc(x,limit),
    'rshr':lambda x,shift:H.rshr(x,shift),
    'round_shift':R.rshr,
    'floor_shift':lambda x,shift:np.right_shift(x,shift),
    'iexp':R.iexp,
    'norm':lambda x,g,d0:RT.inorm(x,g,d0)[:2],
    'quant':H.quant,
    'linear':lambda q,a,w,e,s2,limit:H.lin(q,a,w,e,s2,limit),
    'levels':lambda x,h,dh,kvq:H.kv_quant(x,SimpleNamespace(H=h,DH=dh,KVQ=kvq)),
    'codes':lambda x,f,cq,gate:H.gated_codes(x,SimpleNamespace(F=f,CQ=cq,FK=0),gate)[1:3],
    'pair':lambda c,a,f:H.pair(c,a,SimpleNamespace(F=f)),
    'cube':lambda xy,a,w,e,x,d0:H.cube(xy,a,w,e,x,SimpleNamespace(D0=d0,FK=0)),
    'tuple_item':lambda x,index:x[index],
    'tuple':lambda *x:x,
    'expand':lambda x,axis:np.expand_dims(x,axis),
    'probabilities':H.qprobs,
    'reglu_init':reglu_init,'reglu_level':reglu_level,'reglu_network':reglu_network,
}


class Graph:
    def __init__(self):
        self.nodes=[];self.constants={};self.initial={};self.outputs={};self.observers={};self.meta={}

    def const(self,x):
        name=f'c{len(self.constants)}';self.constants[name]=np.asarray(x);return name

    def state(self,name,x):
        self.initial[name]=np.asarray(x);return 's:'+name

    def op(self,op,*inputs,**attrs):
        if op not in OPS:raise ValueError(op)
        name=f'n{len(self.nodes)}';self.nodes.append(dict(name=name,op=op,inputs=list(inputs),attrs=attrs));return name

    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        np.savez(path/'constants.npz',**self.constants)
        np.savez(path/'initial.npz',**self.initial)
        (path/'graph.json').write_text(json.dumps(dict(nodes=self.nodes,outputs=self.outputs,
            observers=self.observers,meta=self.meta),indent=2)+'\n')

    @classmethod
    def load(cls,path):
        path=Path(path);g=cls();data=json.loads((path/'graph.json').read_text())
        g.constants=dict(np.load(path/'constants.npz',allow_pickle=False))
        g.initial=dict(np.load(path/'initial.npz',allow_pickle=False))
        for k,v in data.items():setattr(g,k,v)
        return g

    def fresh(self):return {k:v.copy() for k,v in self.initial.items()}

    def __call__(self,state):
        values={**self.constants,**{'s:'+k:v for k,v in state.items()}}
        for node in self.nodes:
            values[node['name']]=OPS[node['op']](*(values[k] for k in node['inputs']),**node['attrs'])
        return ({k:values[v] for k,v in self.outputs.items()},
                {k:values[v] for k,v in self.observers.items()})


def inline(graph, child, inputs):
    """Copy one tensor DAG into another, wiring its state ports to supplied nodes."""
    wires = {"s:"+key: inputs[key] for key in child.initial}
    wires.update({key: graph.const(value) for key, value in child.constants.items()})
    for node in child.nodes:
        args = [wires[key] for key in node["inputs"]]
        wires[node["name"]] = graph.op(node["op"], *args, **node["attrs"])
    return tuple({key: wires[value] for key, value in ports.items()}
                 for ports in (child.outputs, child.observers))
