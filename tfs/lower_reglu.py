"""Compile the arithmetic tensor graph into a single scalar ReGLU network.

NumPy is used to resolve tensor shapes and static wiring at compile time only.
The exported artifact contains no tensor opcodes or nested circuit calls.
"""
import copy
import numpy as np
from .flat_reglu import Builder,Network


def lower(source,division_program,progress=False,provenance=None):
    """provenance: an optional dict, filled with each source node's builder-wire span, its output wires and the
    final wire map (tfs/reglu_lens.py labels the program from them); the program is the same with or without it."""
    b=Builder();names={k:b.const(v) for k,v in source.constants.items()}
    inputs=[]
    for k,v in source.initial.items():
        ids=b.allocate(v.size).reshape(v.shape);names['s:'+k]=ids;inputs.extend(ids.ravel())
    nodes={n['name']:n for n in source.nodes};counts={}
    def constant(x):return b.literal(x)
    def affine_level(bank,w,lr,lw,lc,gr,gw,gc):
        out=bank.copy();groups={}
        left=[[] for _ in w];right=[[] for _ in w]
        for r,j,c in zip(lr,lw,lc):left[r].append((bank[j],c))
        for r,j,c in zip(gr,gw,gc):right[r].append((bank[j],c))
        for i in range(len(w)):groups.setdefault((len(left[i]),len(right[i])),[]).append(i)
        for (nl,ng),ii in groups.items():
            l=np.array([[x[0] for x in left[i]] for i in ii],np.int64).reshape(len(ii),nl)
            c=np.array([[x[1] for x in left[i]] for i in ii],np.int64).reshape(len(ii),nl)
            g=np.array([[x[0] for x in right[i]] for i in ii],np.int64).reshape(len(ii),ng)
            d=np.array([[x[1] for x in right[i]] for i in ii],np.int64).reshape(len(ii),ng)
            out[w[ii]]=b.gate(l,c,g,d)
        return out
    def boolean_write_gate(name):
        # The supported recurrent graph constructs cache enables exclusively
        # as the outer product of its compiled one-hot block and slot ports.
        n=nodes.get(name,{})
        while n.get('op')=='reshape':n=nodes.get(n['inputs'][0],{})
        return n.get('op')=='einsum' and n['attrs']['equation']=='l,n->ln' and source.meta.get('format')=='integer-tensor-recurrence-arithmetic-v1'
    def cast_value(name,dtype):
        # Widening and repeated casts are fixed wiring. Push narrowing through
        # boolean cache-write muxes before broadcast, preserving modular casts.
        dt=np.dtype(dtype);node=nodes.get(name)
        if name.startswith('s:') and np.dtype(source.initial[name[2:]].dtype)==dt:return names[name]
        if node and node['op']=='cast' and np.dtype(node['attrs']['dtype']).kind=='i':
            prior=np.dtype(node['attrs']['dtype'])
            if prior.itemsize<=dt.itemsize:return names[name]
            if node['attrs']['dtype']=='int64':return cast_value(node['inputs'][0],dtype)
        if node and node['op']=='add' and dt.kind=='i' and dt.itemsize<8:
            old,mul=node['inputs'];mn=nodes.get(mul,{})
            if mn.get('op')=='mul':
                gate,sub=mn['inputs'];sn=nodes.get(sub,{})
                if sn.get('op')=='sub' and sn['inputs'][1]==old and boolean_write_gate(gate):
                    # These source muxes have 0/1 phase-and-slot enables.
                    return b.select(names[gate],cast_value(sn['inputs'][0],dtype),cast_value(old,dtype))
        return b.cast(names[name],dtype)
    spans=[];outs=[]
    for index,node in enumerate(source.nodes):
        start=b.size
        op=node['op'];args=[names[k] for k in node['inputs']];a=node['attrs'];counts[op]=counts.get(op,0)+1
        if op=='add':y=b.add(*args)
        elif op=='sub':y=b.sub(*args)
        elif op=='mul':y=b.mul(*args)
        elif op=='abs':y=b.absolute(*args)
        elif op=='sign':y=b.sign(*args)
        elif op=='maximum':y=b.maximum(*args)
        elif op=='clip':y=b.clip(*args,**a)
        elif op=='where':y=b.select(*args)
        elif op=='sum':y=b.reduce_sum(*args,**a)
        elif op=='max':y=b.reduce_max(*args,**a)
        elif op=='matmul':y=b.matmul(*args)
        elif op=='reshape':y=args[0].reshape(a['shape'])
        elif op=='expand':y=np.expand_dims(args[0],a['axis'])
        elif op=='transpose':y=np.transpose(args[0],a['axes'])
        elif op=='take':y=np.take(args[0],constant(args[1]),axis=a.get('axis',0))
        elif op=='slice':y=args[0][:,a['start']:a['stop']]
        elif op=='pack':y=np.concatenate([x.ravel() for x in args])
        elif op=='concat':y=np.concatenate(args,**a)
        elif op=='tuple':y=tuple(args)
        elif op=='tuple_item':y=args[0][a['index']]
        elif op=='cast':y=cast_value(node['inputs'][0],a['dtype'])
        elif op in ('rshr','floor_shift'):y=b.shift(args[0],a['shift'],op=='rshr')
        elif op=='round_shift':
            x,s=args;power=b.zero;half=b.zero
            for j in range(41):
                eq=b.sub(b.one,b.positive(b.absolute(b.sub(s,b.const(j)))))
                power=b.add(power,b.mul(eq,b.const(1<<j)))
                half=b.add(half,b.mul(eq,b.const(0 if j==0 else 1<<(j-1))))
            y=b.circuit(division_program,[b.add(x,half),power])[0]
        elif op=='linear':
            q,scale,w,e=args
            acc=b.matmul(q,w.T);mult=b.shift(b.mul(scale[:,None],e[None,:]),24,True)
            y=b.clip(b.shift(b.mul(acc,mult),a['s2'],True),a['limit'])
        elif op=='pair':
            c,ac=args;f=a['f'];y=(b.mul(c[:,:f,None],c[:,None,f:]).reshape(-1,f*f),b.shift(b.mul(ac[:,0],ac[:,1]),24,True))
        elif op=='einsum':
            x,z=args;eq=a['equation']
            if eq=='l,n->ln':y=b.mul(x[:,None],z[None,:])
            elif eq in ('l,lnhd->nhd','l,lnh->nh'):
                y=b.reduce_sum(b.mul(x.reshape((-1,)+(1,)*(z.ndim-1)),z),0)
            elif eq=='hd,nhd->hn':y=b.reduce_sum(b.mul(x[None,:,:],z),-1).T
            elif eq=='hn,nhd->hd':y=b.reduce_sum(b.mul(x.T[:,:,None],z),0)
            else:raise ValueError('Unsupported contraction '+eq)
        elif op=='reglu_init':
            y=args[0].copy();y[constant(args[2])]=args[1]
        elif op=='reglu_level':y=affine_level(args[0],*(constant(x) for x in args[1:]))
        elif op=='reglu_network':y=b.circuit([constant(x) for x in args[:10]],args[10:])
        else:raise ValueError('Unsupported opcode '+op)
        names[node['name']]=y
        if provenance is not None:spans.append((start,b.size));outs.append(y)
        if progress and (index%100==0 or index==len(source.nodes)-1):print('lower',index,op,'wires',b.size,flush=True)
    output=[];layout={};observers={}
    for mapping,destination in (({k:source.outputs[k] for k in source.initial},layout),(source.observers,observers)):
        for k,name in mapping.items():
            v=names[name];start=len(output);output.extend(v.ravel())
            dtype=source.initial[k].dtype if destination is layout else np.dtype('int64')
            destination[k]=dict(start=start,stop=len(output),shape=list(v.shape),dtype=str(dtype))
    program=b.finish(inputs,output)
    if provenance is not None:
        provenance.update(spans=np.asarray(spans,np.int64).reshape(-1,2),outputs=outs,retained=b.retained,
            inputs={k:names['s:'+k] for k in source.initial},output=np.asarray(output,np.int64))
    assert set(np.unique(program['lc']))<={-1,1} and set(np.unique(program['gc']))<={-1,1}
    meta=copy.deepcopy(source.meta);meta.update(format='flat-recurrent-reglu-v1',lowered_tensor_ops=counts,
        scalar_wires=len(program['initial']),scalar_gates=len(program['ow']),
        nonzero_trits=len(program['li'])+len(program['gi']),runtime_opcodes=['affine_times_relu_affine'])
    return Network(program,{k:v.copy() for k,v in source.initial.items()},layout,observers,meta)
