"""Execute the frozen native-program book-copy discovery confirmation protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
from .native_agent_discovery import (Network,Program,Trace,baseline,case_key,write,run_jobs,D)


def prepare_one(args):
    exported,original,root,case=args
    net=Network(exported)
    trace=baseline(net,case,Path(root)/'traces'/case_key(case),Program(original))
    return dict(case=case,correct=trace.result['correct'],ticks=trace.T)


def header_query(trace):
    """First root-written requested-book header; excludes prompt and raw-book calls."""
    records=trace.result['records']
    row=next((r for r in records if r['owner']==0 and r['state']['request'] and
              not r['forced'] and r['token'] in (D.BOOK_A,D.BOOK_B)),None)
    if row is None:return None
    previous=next(r for r in records if r['at']==row['at']-1)
    ticks=[i+1 for i,c in enumerate(trace.contexts) if tuple(c)==(1,previous['at'],0,previous['at'])]
    if len(ticks)!=1:raise ValueError('header query context')
    original=next(r for r in records if r['owner']==0 and not r['state']['request'] and r['token'] in (D.BOOK_A,D.BOOK_B))
    return dict(at=row['at'],tick=ticks[0],book=row['token'],book_slot=original['at'],query_slot=previous['at'],query_token=previous['token'])


def jobs(root,provenance):
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    p=np.load(Path(provenance)/'provenance.npz');jobs=[];selections=[]
    def add(own,donor,experiment,label):
        job=dict(own=str(root/'traces'/case_key(own)),experiment=experiment,out=str(root/'confirmation'/label))
        if donor:job['donor']=str(root/'traces'/case_key(donor))
        jobs.append(job)
    for stage,pair in protocol['pairs'].items():
        if not stage.startswith('confirm/'):continue
        family=stage.split('/')[1]
        for direction in ('own','donor'):
            own=pair[direction];donor=pair['donor' if direction=='own' else 'own']
            trace=Trace(root/'traces'/case_key(own));q=header_query(trace)
            selections.append(dict(family=family,direction=direction,case=own,query=q))
            exp=dict(mode='replay',components=['attn.quant'],phase=1,ticks=[2])
            add(own,donor,exp,f'{family}-{direction}-early-control.json')
            if q is None:
                if family!='leaf':raise ValueError('missing requested-book header')
                continue
            dq=header_query(Trace(root/'traces'/case_key(donor)))
            if q['tick']!=dq['tick']:raise ValueError('donor header timing')
            add(own,donor,dict(exp,ticks=[q['tick']]),f'{family}-{direction}-transfer.json')
            if family not in ('delegate','chain','siblings'):continue
            if q['query_token']!=D.BOS:raise ValueError('H2 requires plain child question')
            for name,head,slot in [('book0',0,q['book_slot']),('book3',3,q['book_slot']),('self3',3,q['query_slot'])]:
                tags=np.flatnonzero((p['wire_node']==674)&(p['wire_elem']==head*160+slot))
                if len(tags)!=1:raise ValueError('value-contribution source selection')
                tag=int(tags[0]);exp=dict(mode='close',components=['attn.mix'],phase=1,ticks=[q['tick']],window=[tag,tag+1])
                add(own,None,exp,f'{family}-{direction}-{name}.json')
    write(root/'confirmation-selections.json',selections);write(root/'confirmation-jobs.json',jobs)
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exported',required=True);parser.add_argument('--original',required=True)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--provenance',required=True)
    parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args()
    if not (a.root/'confirmation_plan.json').exists():raise ValueError('copy frozen confirmation plan before running')
    protocol=json.loads((a.root/'protocol.json').read_text())
    todo=[(a.exported,a.original,str(a.root),c) for k,p in protocol['pairs'].items() if k.startswith('confirm/') for c in p.values()]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(prepare_one,todo):print(json.dumps(result),flush=True)
    run_jobs(jobs(a.root,a.provenance),a.exported,a.workers)


if __name__=='__main__':main()
