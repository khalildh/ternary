"""Read-only localization of existing counterfactual trajectories at the next block."""
from pathlib import Path
import json
import numpy as np
from .native_interaction_study import Network,Trace
from .native_agent_discovery import decode,write,case_key


def probe(root,cases,out):
    root=Path(root);net=Network(root/'native',root/'boundaries.json');rows=[]
    for case in cases:
        key=case_key(case)
        paths=[root/'factorial'/key/'N.json',root/'rescue'/key/'BC-norm-reproduce.json',root/'rescue'/key/'BC-norm-rescue.json',root/'factorial'/key/'BC.json']
        for path in paths:
            record=json.loads(path.read_text());t=Trace(record['job']['trace']);q=t.query
            net.set_query(q);net.configure(record['experiment']);net.tick=q['tick']-1
            state=decode(net,t.states[q['tick']-1].astype(np.int64))
            for tick in range(q['tick'],q['tick']+4):
                state,_=net(state)
                assert net.captures[str(tick)]['output_sha256']==record['captures'][str(tick)]['output_sha256'],(path,tick)
            rows.append(dict(case=case,source=str(path.relative_to(root)),capture=net.captures,original_output_hashes_exact=True))
    write(out,rows)
    print('enriched',len(rows),'existing runs; all query-cycle raw-output hashes exact')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--cases',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();probe(a.root,json.loads(Path(a.cases).read_text()),a.out)
