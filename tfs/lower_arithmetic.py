"""Lower every runtime division, integer sqrt and norm in the bounded graph.

Arithmetic algorithms are exported ReGLU weights. Their generic CPU evaluator
only computes sparse affine forms and ReGLU products. Tensor reductions, matrix
products, rounding shifts and routing remain numerical graph primitives.
"""
import copy
import math
import numpy as np
from tern import intref as R
from tern import intref_hybrid as H
from .tensor_recurrence import Graph

REMOVED={'div','norm','quant','levels','codes','probabilities','iexp','cube'}


class Builder:
    def __init__(self,graph,circuits):self.g,self.circuits=graph,circuits;self.faults=[]
    def op(self,name,*x,**kw):return self.g.op(name,*x,**kw)
    def c(self,x):return self.g.const(np.asarray(x,np.int64))
    def net(self,name,*x):
        out=self.circuits[name].bind(self.g,*x)
        if 'fault' in out:self.faults.append(out['fault'])    # (checked circuits: arithmetic_circuits.export(checked=))
        return out
    def div(self,a,b,kind='div63'):return self.net(kind,a,b)['q']
    def expand(self,x):return self.op('expand',x,axis=-1)
    def reshape(self,x,*shape):return self.op('reshape',x,shape=list(shape))
    def mul(self,x,y):return self.op('mul',x,y)
    def add(self,x,y):return self.op('add',x,y)
    def maximum(self,x,y):return self.op('maximum',x,y)
    def positive(self,x):
        return self.op('sub',self.maximum(x,self.c(0)),self.maximum(self.op('sub',x,self.c(1)),self.c(0)))
    def magnitude(self,x):return self.op('abs',x)
    def maxrow(self,x,keep=False):return self.op('max',x,axis=-1,keepdims=keep)
    def sumrow(self,x):return self.op('sum',x,axis=-1)
    def rounded_codes(self,x,reciprocal):
        mag=self.mul(self.magnitude(x),self.expand(reciprocal))
        return self.mul(self.op('sign',x),self.net('round32',mag)['q'])

    def norm(self,x,g,d0):
        if d0!=128:raise ValueError('lowered normalization is bounded to D0=128')
        v=self.net('gain',x,g)['v'];m=self.maxrow(self.magnitude(v))
        setup=self.net('setup',self.maxrow(self.magnitude(x)))
        zx=self.div(self.add(x,self.expand(setup['half'])),self.expand(setup['power']),'div32')
        ms=self.add(self.div(self.sumrow(self.mul(zx,zx)),self.c(d0)),setup['epsilon'])
        root=self.net('sqrt63',self.mul(ms,self.c(16384)))['root']
        rms=self.mul(root,setup['power'])
        a=self.div(self.mul(m,self.c(1<<31)),self.mul(rms,self.c(127)))
        reciprocal=self.div(self.c(127<<32),self.maximum(m,self.c(1)))
        return self.rounded_codes(v,reciprocal),a,rms

    def quant(self,x):
        m=self.maxrow(self.magnitude(x))
        reciprocal=self.div(self.c(127<<32),self.maximum(m,self.c(1)))
        return self.rounded_codes(x,reciprocal),self.div(self.mul(m,self.c(256)),self.c(127),'small33')

    def levels(self,x,h,dh,kvq):
        if kvq not in (1,4):raise ValueError('lowered KV levels support the toy (1 or 4)')
        z=self.reshape(x,-1,h,dh);az=self.magnitude(z)
        if kvq==1:
            total=self.expand(self.sumrow(az))
            keep=self.positive(self.op('sub',self.mul(az,self.c(2*dh)),total))
            scale=self.div(self.add(self.mul(total,self.c(2)),self.c(dh)),self.c(2*dh))
            value=self.mul(self.mul(self.op('sign',z),keep),scale)
        else:
            maximum=self.maxrow(az,True)
            n=self.div(self.add(self.mul(az,self.c(2*kvq)),maximum),
                self.maximum(self.mul(maximum,self.c(2)),self.c(1)),'small3')
            scale=self.div(self.add(self.mul(maximum,self.c(2)),self.c(kvq)),self.c(2*kvq))
            value=self.mul(self.mul(self.op('sign',z),n),scale)
        return self.reshape(value,-1,h*dh)

    def codes(self,x,f,cq,gate):
        if gate is not None or f!=8 or not 1<=cq<=127:raise ValueError('bounded ungated code quantizer required')
        x=self.reshape(x,-1,2,f);m=self.maxrow(self.magnitude(x))
        reciprocal=self.div(self.c(cq<<32),self.maximum(m,self.c(1)))
        codes=self.rounded_codes(x,reciprocal)
        root=self.net('sqrt63',self.add(self.sumrow(self.mul(x,x)),self.c(H.EPS_CODE)))['root']
        scale=self.div(self.mul(m,self.c(1<<32)),self.mul(root,self.c(cq)))
        return self.reshape(codes,-1,2*f),scale

    def exp(self,x):
        parts=self.net('exp',x);r=parts['residual'];value=self.c(R.EXP_COEFFS[0])
        for coeff in R.EXP_COEFFS[1:]:
            value=self.add(self.op('rshr',self.mul(value,r),shift=R.F_S),self.c(coeff))
        # Dynamic rounding shift is a primitive, not a division/sqrt algorithm.
        shifted=self.op('round_shift',value,parts['shift'])
        return self.mul(parts['live'],shifted)

    def probabilities(self,e,total,nb):
        # PBITS=15 and capacity160 bound the quotient to 0..32768 and the
        # trial denominator to <2^54. No 63-bit search is needed per key.
        numerator=self.add(self.mul(e,self.c(1<<H.PBITS)),self.op('floor_shift',total,shift=1))
        return self.div(numerator,total,'small16')

    def cube(self,xy,a,w,e,x,d0):
        # The only sqrt here is of a fixed compile-time dimension, folded into
        # a constant. The source runtime previously called math.isqrt for it.
        acc=self.op('matmul',xy,self.op('transpose',w,axes=[1,0]))
        a2=self.op('rshr',self.mul(a,self.c(math.isqrt(d0<<28))),shift=14)
        mult=self.op('rshr',self.mul(self.expand(a2),self.reshape(e,1,-1)),shift=34)
        y=self.op('clip',self.op('rshr',self.mul(acc,mult),shift=22),limit=H.I32MAX)
        return self.op('clip',self.add(x,y),limit=H.I32MAX)


def lower(source,circuits):
    """With checked circuits (arithmetic_circuits.export(checked=True)), every `fault` output is summed into a new
    recurrent state `dom` (dom' = dom + the tick's faults): an input outside a decomposition's domain is counted,
    never silently wrong. Unchecked circuits give the graph as before."""
    g=Graph();g.initial={k:v.copy() for k,v in source.initial.items()};g.meta=copy.deepcopy(source.meta)
    names={k:g.const(v) for k,v in source.constants.items()};names.update({'s:'+k:'s:'+k for k in g.initial})
    b=Builder(g,circuits);source_nodes={n['name']:n for n in source.nodes};counts={}
    for node in source.nodes:
        op=node['op'];args=[names[x] for x in node['inputs']];attrs=node['attrs']
        if op in REMOVED:counts[op]=counts.get(op,0)+1
        if op=='norm':out=g.op('tuple',*b.norm(*args,**attrs)[:2])
        elif op=='quant':out=g.op('tuple',*b.quant(*args))
        elif op=='codes':out=g.op('tuple',*b.codes(*args,**attrs))
        elif op=='levels':out=b.levels(*args,**attrs)
        elif op=='iexp':out=b.exp(*args)
        elif op=='probabilities':
            if int(source.constants[node['inputs'][2]])!=H.PBITS:raise ValueError('PBITS=15 required')
            if source.meta['capacity']>512:raise ValueError('bounded probability division requires capacity<=512')
            out=b.probabilities(*args)
        elif op=='cube':out=b.cube(*args,**attrs)
        elif op=='div':
            # Exact KV vectors divided by their own scale have levels -4..4.
            # Recognize that proven producer pattern; all other divisions use
            # the full 63-bit signed circuit.
            producer=source_nodes.get(node['inputs'][0],{})
            inner=source_nodes.get(producer.get('inputs',[''])[0],{})
            small=producer.get('op')=='reshape' and inner.get('op')=='levels' and inner['attrs']['kvq']<=4
            out=b.div(*args,kind='small3' if small else 'div63')
        else:out=g.op(op,*args,**attrs)
        names[node['name']]=out
    g.outputs={k:names[v] for k,v in source.outputs.items()}
    if b.faults:
        if 'dom' in g.initial:raise ValueError('the source graph already has a dom state')
        g.initial['dom']=np.zeros(1,np.int64)
        total='s:dom'
        for f in b.faults:total=g.op('add',total,g.op('sum',g.op('reshape',f,shape=[1,-1]),axis=1))
        g.outputs['dom']=total
    g.observers={k:names[v] for k,v in source.observers.items()}
    g.meta.update(format='integer-tensor-recurrence-arithmetic-v1',lowered=counts,
        arithmetic={k:v.stats for k,v in circuits.items()},arithmetic_domain='signed magnitudes <= INT64_MAX; int32 residuals/gains; fixed d128 toy')
    assert not REMOVED.intersection(n['op'] for n in g.nodes)
    return g


def compare_runs(a,b):
    assert a.records==b.records and a.events==b.events
    assert a.ticks==b.ticks and a.skill_calls==b.skill_calls and a.layer_checks==b.layer_checks
    assert a.forbidden_nonzero==b.forbidden_nonzero==0
    assert set(a.state)==set(b.state)
    for key in a.state:
        assert a.state[key].dtype==b.state[key].dtype and np.array_equal(a.state[key],b.state[key]),key
    if a.trace and b.trace:
        assert a.phases==b.phases and len(a.blocks)==len(b.blocks)
        for x,y in zip(a.blocks,b.blocks):
            assert x[:2]==y[:2] and np.array_equal(x[2],y[2])
