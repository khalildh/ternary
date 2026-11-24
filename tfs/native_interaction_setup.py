"""Prepare verified source boundaries for the native interaction/rescue study."""
import json
from pathlib import Path
import numpy as np
from .tensor_recurrence import Graph,OPS
from .reglu_export_runtime import sha
from .native_value_capture import instrument as capture
from .native_value_intervention import instrument
from .native_agent_discovery import write


def mapping(arithmetic,provenance):
    graph=Graph.load(arithmetic);meta=json.loads((Path(provenance)/'nodes.json').read_text())
    z=np.load(Path(provenance)/'provenance.npz');owner,elem=z['wire_node'],z['wire_elem'];memo={}
    def resolve(name):
        if name in memo:return memo[name]
        i=int(name[1:]);node=graph.nodes[i];m=meta['nodes'][i]
        if node['op'] in ('tuple','tuple_item','reshape','transpose','expand'):
            value=OPS[node['op']](*(resolve(k) for k in node['inputs']),**node['attrs'])
        else:
            shapes=m['shape'];parts=[np.full(s,-1,np.int64) for s in shapes];flat=np.concatenate([a.ravel() for a in parts]);tags=np.flatnonzero((owner==i)&(elem>=0));flat[elem[tags]]=tags
            offset=0;value=[]
            for a in parts:value.append(flat[offset:offset+a.size].reshape(a.shape));offset+=a.size
            value=tuple(value) if len(value)>1 else value[0]
        memo[name]=value;return value
    last={n['base']:i for i,n in enumerate(meta['nodes'])}
    bases={'attended':'n559','quant':'n560','projected':'n563','residual':'n565','norm':'n566','ffn_input':'n569','ffn_codes':'n570','block':'n576'}
    groups={k:dict(node=last[v],base=v) for k,v in bases.items()}
    groups.update(qmax=dict(node=680,base=None),qcodes=dict(node=692,base='n561'),qscale=dict(node=695,base='n562'))
    for k,d in groups.items():
        value=resolve('n'+str(d['node']));parts=value if isinstance(value,tuple) else (value,)
        ids=np.concatenate([a.ravel() for a in parts]);assert np.all(ids>=0),(k,'missing boundary')
        d.update(wires=ids.tolist(),shapes=[list(a.shape) for a in parts],component=meta['nodes'][d['node']]['component'])
    ports={k:resolve('n'+str(last[v])) for k,v in dict(pw='n555',probs='n553',VT='n529',VS='n537').items()}
    parts=resolve('n482');ports['input_norm']=np.concatenate([x.ravel() for x in parts])
    assert all(np.all(a>=0) for a in ports.values())
    return groups,{k:v.tolist() for k,v in ports.items()},dict(labels_sha256=sha(Path(provenance)/'nodes.json'),mapping_sha256=sha(Path(provenance)/'provenance.npz'))


def prepare(root,plain,arithmetic,provenance,archive):
    from .native_agent_survey import prepare_labels
    _,_,verified=prepare_labels(plain,archive,provenance)
    root=Path(root);groups,ports,proof=mapping(arithmetic,provenance)
    proof.update(verified);proof['archive_sha256']=sha(archive)
    # All weighted-value outputs are patchable; query selection is case-specific.
    sites=sorted({w for d in groups.values() for w in d['wires']}|set(np.asarray(ports['pw']).ravel().tolist()))
    root.mkdir(parents=True,exist_ok=True)
    write(root/'boundaries.json',dict(groups=groups,ports=ports,proof=proof))
    capture(plain,root/'capture',objects=True)
    result=instrument(root/'capture',root/'native',sites,objects=True)
    print(json.dumps(dict(sites=len(sites),capture_candidate_cells=len({w for d in groups.values() for w in d['wires']}),sources=len({x['file'] for x in result['locations']}))),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--plain',required=True);p.add_argument('--arithmetic',required=True);p.add_argument('--provenance',required=True);p.add_argument('--archive',required=True)
    a=p.parse_args();prepare(a.root,a.plain,a.arithmetic,a.provenance,a.archive)
