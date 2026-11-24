"""Read-only localization of existing counterfactual trajectories at the next block."""
from pathlib import Path
import json
import numpy as np
from .native_interaction_study import Network,Trace
from .native_agent_discovery import decode,write,case_key


def probe(root,cases,out,graph=None,archive=None):
    root=Path(root);net=Network(root/'native',root/'boundaries.json');rows=[]
    if graph:
        from .native_interaction_validate import structured
        from .tensor_recurrence import Graph
        from .reglu_lens import LensNetwork
        model=Graph.load(graph);lower=LensNetwork.load(archive)
    for case in cases:
        key=case_key(case)
        paths=[root/'factorial'/key/'N.json',root/'rescue'/key/'BC-norm-reproduce.json',root/'rescue'/key/'BC-norm-rescue.json',root/'factorial'/key/'BC.json']
        for path in paths:
            record=json.loads(path.read_text());t=Trace(record['job']['trace']);q=t.query
            net.set_query(q);net.configure(record['experiment']);net.tick=q['tick']-1
            state=decode(net,t.states[q['tick']-1].astype(np.int64))
            for tick in range(q['tick'],q['tick']+4):
                before=state;state,_=net(state)
                if graph:
                    if tick==q['tick']:
                        label=record['experiment']['label'];parts=label.split('-');cond=parts[0];candidate=None;replacement=None
                        if len(parts)==3:
                            candidate=parts[1];direction=parts[2];cond=cond if direction=='rescue' else 'N'
                            patchmap=dict(record['experiment']['patches']);replacement=[patchmap[w] for w in net.boundaries['groups'][candidate]['wires']]
                        patches=record['experiment']['patches']
                    else:cond='N';candidate=None;replacement=None;patches=[]
                    raw,vals=structured(model,net,before,cond,candidate,replacement)
                    flat=lower.flat(before);bank=lower.evaluate(flat,patches)
                    np.testing.assert_array_equal(raw,bank[lower.packed['yw']])
                    import hashlib
                    assert hashlib.sha256(raw.astype('<i8').tobytes()).hexdigest()==net.captures[str(tick)]['output_sha256']
                    np.testing.assert_array_equal(net.captures[str(tick)]['probes']['input_norm'],np.concatenate([a.ravel() for a in vals['n435']]))
                assert net.captures[str(tick)]['output_sha256']==record['captures'][str(tick)]['output_sha256'],(path,tick)
            rows.append(dict(case=case,source=str(path.relative_to(root)),capture=net.captures,original_output_hashes_exact=True,three_backend_exact=bool(graph)))
    write(out,rows)
    print('enriched',len(rows),'existing runs; all query-cycle raw-output hashes exact')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--cases',required=True);p.add_argument('--out',required=True)
    p.add_argument('--graph');p.add_argument('--archive')
    a=p.parse_args();probe(a.root,json.loads(Path(a.cases).read_text()),a.out,a.graph,a.archive)
