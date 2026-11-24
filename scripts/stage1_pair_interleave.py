"""Change only the sealed retention pilot order using a deterministic pair rule.

All row tensors, masks, classes and original nonpair relative order are retained.
The two records of every matched pair remain adjacent and in their source order.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read(p): return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,v):
    with Path(p).open('x') as f:
        json.dump(v,f,indent=2); f.write('\n')


def checkpoints(order,metadata):
    groups=[];pending=0;positions=0;completed=[];opened=set()
    for cursor,key in enumerate(order):
        r=metadata[tuple(key)];pending+=r['N'];positions+=r['N']
        if r['kind']=='matched_pair':
            pair=r['pair_id']
            if pair in opened: completed.append(pair)
            else: opened.add(pair)
        if pending>=2048:
            groups.append(dict(update=len(groups)+1,cursor=cursor+1,positions=pending,cumulative_positions=positions,complete_pairs=len(completed)))
            pending=0
    assert pending==0 and len(groups)==32 and positions==85603
    return groups


def build(root,out):
    prior=root/'build/stage1/retention_control_pilot_v1'
    p=read(prior/'manifest.json');assert sha(prior/'manifest.json')==(prior/'SEALED.sha256').read_text().strip()
    data=Path(p['data']);m=read(data/'manifest.json');assert sha(data/'manifest.json')==p['data_sha256']
    assert read(data/'verification.json')['passed'] and read(prior/'native_data_verify.json')['passed']
    shards=[(pool,s) for pool,info in m['pools'].items() for s in info['shards']]
    metadata={};file_pins={}
    for si,(pool,s) in enumerate(shards):
        folder=data/s['path']
        for filename,h in s['files'].items():
            assert sha(folder/filename)==h;file_pins[str(folder/filename)]=h
        for ri,line in enumerate((folder/'records.jsonl').open()):
            r=json.loads(line);assert r['N']==s['N'] and r['pool']==pool;metadata[si,ri]=r
    old=np.load(prior/'order.npy');assert sha(prior/'order.npy')==p['order_sha256']
    assert len(old)==269 and len({tuple(r) for r in old})==269
    ordinary=[];pairs={}
    for key in old.tolist():
        r=metadata[tuple(key)]
        if r['kind']=='matched_pair':pairs.setdefault(r['pair_id'],[]).append(key)
        else:ordinary.append(key)
    assert len(pairs)==24 and len(ordinary)==221
    for pair,rs in pairs.items():
        assert len(rs)==2
        assert [metadata[tuple(r)]['variant'] for r in rs]==['answer','continue']
        indices=[i for i,row in enumerate(old.tolist()) if row in rs];assert indices[1]==indices[0]+1
    old_groups=checkpoints(old,metadata)
    assert [g['complete_pairs'] for g in old_groups if g['update'] in (8,16,24,32)]==[0,2,14,24]
    total=sum(metadata[tuple(r)]['N'] for r in ordinary);assert total==80409
    pair_order=list(pairs);new=[];j=0;seen=0
    for row in ordinary:
        while j<24 and seen*24*32>=total*(32*j+1):
            new.extend(pairs[pair_order[j]]);j+=1
        new.append(row);seen+=metadata[tuple(row)]['N']
    while j<24:new.extend(pairs[pair_order[j]]);j+=1
    assert Counter(map(tuple,new))==Counter(map(tuple,old))
    assert [r for r in new if metadata[tuple(r)]['kind']!='matched_pair']==ordinary
    for pair,rs in pairs.items():
        i=new.index(rs[0]);assert new[i+1]==rs[1]
    groups=checkpoints(new,metadata)
    assert [g['complete_pairs'] for g in groups if g['update'] in (8,16,24,32)]==[7,12,18,24]
    assert not out.exists();out.mkdir(parents=True)
    np.save(out/'order.npy',np.array(new,dtype='<i8'))
    (out/'individual_problem_train').hardlink_to(prior/'individual_problem_train')
    proof=dict(passed=True,records=269,ordinary_records=221,pairs=24,positions=85603,updates=32,
        dataset_reused_without_copy=str(data),dataset_sha256=sha(data/'manifest.json'),all_dataset_files=file_pins,
        same_row_multiset=True,ordinary_relative_order_exact=True,pair_internal_order_and_adjacency_exact=True,pair_first_appearance_order_exact=pair_order,
        old_checkpoints=[g for g in old_groups if g['update'] in (8,16,24,32)],new_checkpoints=[g for g in groups if g['update'] in (8,16,24,32)],
        algorithm='Before each ordinary row, insert pair j while seen_ordinary_positions*24*32 >= total_ordinary_positions*(32*j+1); append remaining pairs. j is zero-based.',
        source_plan_sha256=sha(prior/'manifest.json'),source_order_sha256=sha(prior/'order.npy'))
    write(out/'order_verification.json',proof)
    rows=[dict(cursor=i,pool=metadata[tuple(key)]['pool'],shard=key[0],row=key[1],N=metadata[tuple(key)]['N']) for i,key in enumerate(new)]
    pins={**p['pins'],str(prior/'manifest.json'):sha(prior/'manifest.json'),str(prior/'order.npy'):sha(prior/'order.npy'),str(Path(__file__).resolve()):sha(__file__)}
    for f in (out/'order.npy',out/'order_verification.json',out/'individual_problem_train'):pins[str(f)]=sha(f)
    plan={**p,'format':'ordering-only-interleaved-pair-pilot-v1','order_sha256':sha(out/'order.npy'),'rows':rows,'groups':groups,'pins':pins,
        'parent_plan':str(prior/'manifest.json'),'intervention':'Ordering only; all269 exact records, masks, classes, ordinary relative order and total32-update budget unchanged.',
        'schedule':proof['algorithm'],'order_verification':str(out/'order_verification.json'),
        'early_check':dict(checkpoints=[8,16],decision_checkpoint=16,standalone_correct_min=16,followup_correct_min=5,both_sides_correct_min=5,total_correct_min=25,
            decision='All four conditions required at16 to continue the bounded trial. Repeat the same joint gate at32 before full VALID100. If either gate fails, stop and preserve evidence; no long run or promotion.',
            scope='Fixed52 histories;20 standalone and20 corresponding follow-up histories form this joint diagnostic. No change to frozen language or native100 scoring.'),
        'automatic_continuation':False,'max_updates':32,'no_new_data_or_heldout_read':True}
    write(out/'manifest.json',plan);(out/'SEALED.sha256').write_text(sha(out/'manifest.json')+'\n')
    print(json.dumps(dict(records=len(new),positions=85603,checkpoints=proof['new_checkpoints'],early_gate=plan['early_check']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();build(a.root,a.output)
