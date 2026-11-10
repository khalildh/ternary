"""Freeze a whole-problem pilot with bounded matched pairs and skill retention.

Keep every ordinary native and language row from the initial individual pilot.
Replace only a bounded subset of auxiliary rows, preserving every sampled
auxiliary family, with three previously verified matched pairs per list opcode.
Selection uses source metadata and lengths only. No heldout examples are read.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np

POOLS = ('native','actors','browser','reason_causal','assistant','general')
OPS = ('sort','desc','uniq','rev','min','max','kth','count')


def read(p): return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,v):
    with Path(p).open('x') as f:
        json.dump(v,f,indent=2); f.write('\n')


def sealed(folder):
    assert sha(folder/'manifest.json') == (folder/'SEALED.sha256').read_text().strip()
    return read(folder/'manifest.json')


def build(root,out):
    assert not out.exists()
    oldroot=root/'build/stage1/individual_problems_replay_v3'
    pairroot=root/'build/stage1/matched_problem_pairs_v1'
    priorroot=root/'build/stage1/individual_mixed_pilot_v1'
    old,paired,prior=sealed(oldroot),sealed(pairroot),sealed(priorroot)
    assert read(pairroot/'verification.json')['passed']
    assert read(root/'build/stage1/matched_problem_pilot_v1/prompt_disjointness.json')['passed']
    pins={str(p):sha(p) for p in [Path(__file__).resolve(),oldroot/'manifest.json',pairroot/'manifest.json',
        pairroot/'verification.json',priorroot/'manifest.json',root/'build/stage1/matched_problem_pilot_v1/prompt_disjointness.json']}
    for path,h in paired['source_pins'].items(): assert sha(path)==h
    old_shards=[(pool,s) for pool in POOLS for s in old['pools'][pool]['shards']]
    pair_shards=paired['pools']['native']['shards']
    cache={}

    def source(folder,s,row,pool):
        path=folder/s['path'];key=str(path)
        if key not in cache:
            for name,h in s['files'].items():
                assert sha(path/name)==h; pins[str(path/name)]=h
            cache[key]=(np.load(path/'tokens.npy'),np.load(path/'targets.npy'),
                np.load(path/'target_classes.npy') if pool=='actors' else None,
                [json.loads(line) for line in (path/'records.jsonl').open()])
        x,y,c,meta=cache[key]
        return dict(pool=pool,N=s['N'],x=x[row].copy(),y=y[row].copy(),classes=None if c is None else c[row].copy(),
            source_dataset=str(folder),source_manifest_sha256=sha(folder/'manifest.json'),source_shard=s['path'],source_row=row,
            original_record=meta[row],family=meta[row].get('family',pool))

    original=[];aux=defaultdict(list)
    for i,r in enumerate(prior['rows']):
        pool,s=old_shards[r['shard']]; assert pool==r['pool'] and s['N']==r['N']
        item=source(oldroot,s,r['row'],pool);item.update(original_cursor=i,kind='retained_original')
        original.append(item)
        if pool in ('actors','browser','reason_causal'):aux[(pool,item['family'])].append(i)
    fixed={i for i,r in enumerate(original) if r['pool'] in ('native','assistant','general')}
    assert sum(original[i]['N'] for i in fixed if original[i]['pool']=='native')==9502
    assert len([i for i in fixed if original[i]['pool']=='native'])==60
    assert sum(original[i]['N'] for i in fixed if original[i]['pool']!='native')==62399
    # Retain at least half (rounded up) of each previously sampled auxiliary
    # family, including all singleton families. Keep source order within family.
    anchors={i for indices in aux.values() for i in indices[:(len(indices)+1)//2]}
    locations=read(pairroot/'locations.json');pairs=defaultdict(list)
    for line in (pairroot/'train.jsonl').open():
        r=json.loads(line)
        if int(r['pair_id'].split('-')[-1])>=3:continue
        si,ri=locations[r['id']];item=source(pairroot,pair_shards[si],ri,'native')
        item.update(kind='matched_pair',pair_id=r['pair_id'],variant=r['variant']);pairs[r['pair_id']].append(item)
    chosen=[f'{op}-{i:04d}' for i in range(3) for op in OPS]
    assert len(pairs)==24 and set(pairs)==set(chosen)
    pair_positions=sum(r['N'] for rs in pairs.values() for r in rs)
    assert pair_positions==5194 and pair_positions<=.25*23204
    target_aux=23204-9502-pair_positions
    need=target_aux-sum(original[i]['N'] for i in anchors)
    assert need>=0,(target_aux,need)
    optional=[i for indices in aux.values() for i in indices if i not in anchors]
    random.Random(2026110903).shuffle(optional)
    reachable={0:()}
    for i in optional:
        for total,indices in list(reachable.items())[::-1]:
            n=total+original[i]['N']
            if n<=need and n not in reachable:reachable[n]=indices+(i,)
        if need in reachable:break
    assert need in reachable,'no exact whole-record retention subset'
    kept=fixed|anchors|set(reachable[need]);removed=[i for i in range(len(original)) if i not in kept]
    assert len(removed)>=len(chosen)
    rng=random.Random(2026110904)
    # Insert pairs only where removed auxiliary rows stood. All retained native,
    # language and auxiliary records keep their original relative order.
    for attempt in range(20000):
        slots=sorted(rng.sample(removed,len(chosen)));keys=chosen.copy();rng.shuffle(keys);insert=dict(zip(slots,keys))
        order=[]
        for i,item in enumerate(original):
            if i in kept:order.append(item)
            elif i in insert:order.extend(pairs[insert[i]])
        groups=[];pending=0;positions=0
        for i,r in enumerate(order):
            pending+=r['N'];positions+=r['N']
            if pending>=2048:groups.append(dict(update=len(groups)+1,cursor=i+1,positions=pending,cumulative_positions=positions));pending=0
        if len(groups)==32 and pending==0:break
    else:raise ValueError('cannot fit32 complete-record update boundaries')
    assert positions==85603
    assert [r['original_cursor'] for r in order if r['kind']=='retained_original']==sorted(kept)
    assert { (r['pool'],r['family']) for r in order if r['pool'] in ('actors','browser','reason_causal')}==set(aux)
    out.mkdir(parents=True);data=out/'data';data.mkdir();buckets=defaultdict(list)
    for i,r in enumerate(order):r['cursor']=i;buckets[(r['pool'],r['N'])].append(r)
    pools={};schedule=[None]*len(order);all_shards=[]
    for pool in POOLS:
        ss=[];count=0;targets=0
        for (p,n),items in sorted(buckets.items()):
            if p!=pool:continue
            for part,start in enumerate(range(0,len(items),128)):
                batch=items[start:start+128];folder=data/p/f'N{n:04d}_{part:03d}';folder.mkdir(parents=True)
                x=np.array([r['x'] for r in batch]);y=np.array([r['y'] for r in batch]);np.save(folder/'tokens.npy',x);np.save(folder/'targets.npy',y)
                if p=='actors':np.save(folder/'target_classes.npy',np.array([r['classes'] for r in batch],dtype='u1'))
                with (folder/'records.jsonl').open('x') as f:
                    for ri,r in enumerate(batch):
                        meta={k:v for k,v in r.items() if k not in ('x','y','classes')};meta.update(index=ri,split='train')
                        f.write(json.dumps(meta,sort_keys=True)+'\n');schedule[r['cursor']]=[len(all_shards),ri]
                s=dict(path=str(folder.relative_to(data)),N=n,S=len(batch),K=0,supervised_targets=int((y>=0).sum()),files={p.name:sha(p) for p in folder.iterdir()})
                ss.append(s);all_shards.append(s);count+=len(batch);targets+=s['supervised_targets']
        pools[pool]=dict(source_records=count,supervised_targets=targets,shards=ss)
    np.save(out/'order.npy',np.array(schedule,dtype='<i8'))
    m=dict(format='tern-stage1-individual-whole-problems-v2',split='train',pools=pools,
        records=len(order),supervised_targets=sum(p['supervised_targets'] for p in pools.values()),source_pins=pins,
        tokenizer_sha256=old['tokenizer_sha256'],frozen_gates=old['frozen_gates'],packing=False,padding=False,clipping=False,repeated_filler=False,
        scope='All60 original native and72 original language records retained exactly, with family-preserving auxiliary subset and24 matched TRAIN pairs.',
        latent_scope='Actor and reason rows retain existing causal masks/classes; no numeric latent-history supervision is added.')
    write(data/'manifest.json',m);(data/'SEALED.sha256').write_text(sha(data/'manifest.json')+'\n')
    # Independent all-cell comparison to original source arrays, including the
    # actor target-class vector. No remasking, prompt rewriting or row cutting.
    checked=0;actors=0
    for pool in POOLS:
        for s in pools[pool]['shards']:
            folder=data/s['path'];x=np.load(folder/'tokens.npy');y=np.load(folder/'targets.npy')
            classes=np.load(folder/'target_classes.npy') if pool=='actors' else None
            for i,line in enumerate((folder/'records.jsonl').open()):
                r=json.loads(line);src=Path(r['source_dataset'])/r['source_shard'];j=r['source_row']
                np.testing.assert_array_equal(x[i],np.load(src/'tokens.npy')[j]);np.testing.assert_array_equal(y[i],np.load(src/'targets.npy')[j])
                if classes is not None:np.testing.assert_array_equal(classes[i],np.load(src/'target_classes.npy')[j]);actors+=1
                checked+=1
    before=Counter(r['family'] for r in original if r['pool']=='native')
    after=Counter(r['family'] for r in order if r['pool']=='native' and r['kind']=='retained_original');assert before==after
    verification=dict(passed=True,records=checked,all_original_cells_and_masks_exact=True,actor_class_vectors_exact=actors,
        all60_native_records_retained=True,all72_language_records_retained=True,retained_original_relative_order_unchanged=True,
        native_family_counts=dict(after),auxiliary_families_retained=len(aux),matched_pairs=24,matched_pair_fraction_of_nonlanguage_positions=pair_positions/23204,
        no_new_heldout_read=True,no_packing_padding_or_clipping=True)
    write(data/'verification.json',verification)
    pin_more=[data/'manifest.json',data/'verification.json',out/'order.npy']
    for p in pin_more:pins[str(p)]=sha(p)
    for path,h in prior['pins'].items():
        if not any(s in path for s in ('/order.npy','/individual_problem_train','/individual_problems_replay_v3/manifest.json')):pins[path]=h
    binary=priorroot/'individual_problem_train';(out/'individual_problem_train').hardlink_to(binary);pins[str(out/'individual_problem_train')]=sha(binary)
    rows=[dict(cursor=i,pool=r['pool'],shard=schedule[i][0],row=schedule[i][1],N=r['N']) for i,r in enumerate(order)]
    pool_positions=Counter();pool_counts=Counter();category_positions=Counter()
    for r in order:pool_positions[r['pool']]+=r['N'];pool_counts[r['pool']]+=1;category_positions[r['kind']]+=r['N']
    plan=dict(format='retention-controlled-matched-whole-problem-pilot-v1',source=prior['source'],data=str(data),data_sha256=sha(data/'manifest.json'),order_sha256=sha(out/'order.npy'),
        requested_updates=32,threshold_positions=2048,lr=67109,seed=20261108,positions=positions,records=len(order),max_context=max(r['N'] for r in order),groups=groups,rows=rows,pins=pins,
        env=prior['env'],evaluate=prior['evaluate'],actual_pool_positions=dict(pool_positions),actual_pool_records=dict(pool_counts),category_positions=dict(category_positions),
        matched_pairs=chosen,matched_positions=pair_positions,nonlanguage_positions=23204,matched_fraction_cap=.25,
        retained_original_cursors=sorted(kept),removed_auxiliary_cursors=removed,coverage=verification,
        schedule=dict(seed=2026110904,length_only_selection_attempt=attempt,original_relative_order_preserved=True),
        unchanged=['RAW896 and carried optimizer','all60 ordinary native rows and72 language rows with exact masks','85603 input positions,32 updates,lr67109,2048 accumulation threshold','unchanged52-history diagnostic and frozen language/native100 scoring'],
        intervention='24 matched pairs occupy22.38% of non-language positions; removed only auxiliary rows while retaining every sampled auxiliary family and at least half its records.',
        early_check='Observe unchanged diagnostic at8; finish predeclared32-update budget unless execution/resource/integrity guard fails. No score-dependent schedule or checkpoint selection.',
        automatic_continuation=False,numeric_latent_history_training=False)
    write(out/'manifest.json',plan);(out/'SEALED.sha256').write_text(sha(out/'manifest.json')+'\n')
    print(json.dumps({k:plan[k] for k in ('records','positions','actual_pool_positions','actual_pool_records','matched_positions')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();build(a.root,a.output)
