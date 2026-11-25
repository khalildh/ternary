"""Independent structured/lowered/native validation of matched value interventions."""
import argparse
import json
from pathlib import Path
import numpy as np
from .native_interaction_study import Network,Trace,source_patches
from .native_agent_discovery import case_key,decode,write
from .reglu_lens import LensNetwork
from .tensor_recurrence import Graph,OPS


def unflatten(values,shapes):
    parts=[];i=0
    for shape in shapes:
        n=int(np.prod(shape));parts.append(np.asarray(values[i:i+n],np.int64).reshape(shape));i+=n
    assert i==len(values)
    return parts[0] if len(parts)==1 else tuple(parts)


def structured(graph,net,state,condition,candidate=None,replacement=None):
    vals={**graph.constants,**{'s:'+k:v for k,v in state.items()}}
    g=net.boundaries['groups'];q=net.query
    for n in graph.nodes:
        if n['name']=='n560' and candidate=='qmax':
            v=vals[n['inputs'][0]];m=np.array(replacement,np.int64)
            reciprocal=np.where(m>0,(np.int64(127)<<32)//np.maximum(m,1),0)
            value=np.sign(v)*((np.abs(v)*reciprocal[:,None]+(np.int64(1)<<31))>>32),(m<<8)//127
        else:value=OPS[n['op']](*(vals[k] for k in n['inputs']),**n['attrs'])
        if n['name']=='n555' and condition!='N':
            value=value.copy()
            if 'B' in condition:value[0,q['book_slot']]=0
            if 'C' in condition:value[3,q['query_slot']]=0
        if candidate and n['name']==g[candidate]['base']:
            value=unflatten(replacement,g[candidate]['shapes'])
        vals[n['name']]=value
    raw=np.concatenate([np.asarray(vals[graph.outputs[k]],np.int64).ravel() for k in net.layout]+
                       [np.asarray(vals[graph.observers[k]],np.int64).ravel() for k in net.observer_layout])
    return raw,vals


def validate(root,graph,archive,cases,out):
    root=Path(root);net=Network(root/'native',root/'boundaries.json');g=Graph.load(graph);lower=LensNetwork.load(archive)
    records=[];checked=0
    for case in cases:
        t=Trace(root/'traces'/case_key(case));net.set_query(t.query);flat=t.states[t.query['tick']-1].astype(np.int64);state=decode(net,flat);captures={}
        todo=[dict(condition=c,candidate=None,direction='factorial') for c in ('N','B','C','BC')]
        for candidate in net.boundaries['groups']:
            todo.extend(dict(condition=c,candidate=candidate,direction=d) for c,d in [('BC','rescue'),('N','reproduce'),('N','sham')])
        for e in todo:
            c,k,d=e['condition'],e['candidate'],e['direction'];patches=source_patches(t,net.boundaries,c);replacement=None
            if k:
                replacement=captures['BC' if d=='reproduce' else 'N'][k];patches+=list(zip(net.boundaries['groups'][k]['wires'],replacement))
            exp=dict(ticks=[t.query['tick']],phase=1,patches=patches);net.configure(exp);net.tick=t.query['tick']-1
            native=net.step(flat);bank=lower.evaluate(flat,patches)
            np.testing.assert_array_equal(native,bank[lower.packed['yw']])
            expected,vals=structured(g,net,state,c,k,replacement)
            structured_exact=bool(np.array_equal(native,expected));domain=None
            if k=='qmax':
                max_input=int(np.max(np.abs(vals['n559'])))*((127<<32)//max(1,int(replacement[0])))+(1<<31)
                if max_input >= 1<<40:domain=dict(operation='round32',input_max=max_input,exclusive_bound=1<<40)
            if domain is None:np.testing.assert_array_equal(native,expected,err_msg=str((case,e)))
            np.testing.assert_array_equal(net.program.captured_values,bank[net.capture_ids])
            capture=net.captures[str(t.query['tick'])]['groups']
            if k is None:
                captures[c]=capture
                for name,info in net.boundaries['groups'].items():
                    value=np.abs(vals['n559']).max(axis=-1) if name=='qmax' else vals[info['base']]
                    parts=value if isinstance(value,tuple) else (value,)
                    np.testing.assert_array_equal(capture[name],np.concatenate([np.asarray(a).ravel() for a in parts]),err_msg=name)
            checked+=len(native);records.append(dict(case=case,experiment=e,raw_scalars=len(native),internal_values=len(net.capture_ids),native_lowered_exact=True,structured_exact=structured_exact,domain_violation=domain))
    write(out,dict(query_checks=records,raw_scalars=checked,all_native_lowered_exact=True,structured_domain_failures=sum(r['domain_violation'] is not None for r in records),meaning='Independent structured operations, lowered executor, and generated native C; full outputs checked at each intervention tick, plus bounded native SSA cells against lowered bank.'))
    print('validated',len(records),'query experiments;',checked,'raw output scalars')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--graph',required=True);p.add_argument('--archive',required=True);p.add_argument('--cases',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();validate(a.root,a.graph,a.archive,json.loads(Path(a.cases).read_text()),a.out)
