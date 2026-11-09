"""Bounded signed CALL learning with independent examples and language replay.

The schedule is registered before launch. It starts from RAW896's carried
optimizer, visits each of 48 unique signed examples eight times, and uses 128
distinct TRAIN language documents. Repeated epochs are explicit; there is no
padding, packing, clipping, fabricated filler, or checkpoint promotion.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from tfs.native_capability import file_hash
from tfs import native_abi2 as ABI
from scripts import model_call_learning as M
from scripts import model_call_seed_pilot as P
from scripts.model_call_matched_receipt import arm_receipt

STAGE=P.STAGE
DIVERSE=STAGE/'model_call_diverse_v2'
REPLAY=STAGE/'individual_problems_replay_v3'
POOL_ORDER=('native','actors','browser','reason_causal','assistant','general')


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    original=P.verify(STAGE/'model_call_seed_pilot_v1')
    protected=dict(original['protected_pins'])
    def pin(p):protected[str(p)]=file_hash(p)
    manifests={}
    for name,root in [('seed',P.SEED/'dataset'),('diverse',DIVERSE/'dataset'),('replay',REPLAY)]:
        pin(root/'manifest.json');manifests[name]=P.read(root/'manifest.json')
        assert manifests[name]['tokenizer_sha256']==file_hash(P.PACKAGE/'tokenizer.json')
        assert manifests[name]['split']=='train' and not any(manifests[name][k] for k in ('packing','padding','clipping','repeated_filler'))
    assert file_hash(DIVERSE/'dataset/manifest.json')=='7ca25e5f31ed54eb1544f3a110a56ee068a439c08737d77467a6e83587203da7'
    pin(DIVERSE/'plan.json');pin(DIVERSE/'matched_receipt.json')
    pin(Path(__file__));pin(Path(M.__file__));pin(Path(P.__file__))
    pin(Path(__file__).with_name('model_call_matched_receipt.py'))
    data=out/'dataset';data.mkdir()
    pools={k:dict(source_records=0,supervised_targets=0,shards=[]) for k in POOL_ORDER}
    references={};cached={}
    def add_row(root,shard,index,pool,identity):
        key=(str(root),shard['path'])
        if key not in cached:
            folder=root/shard['path']
            for name,digest in shard['files'].items():
                assert file_hash(folder/name)==digest;pin(folder/name)
            cached[key]=(np.load(folder/'tokens.npy'),np.load(folder/'targets.npy'),
                         [json.loads(l) for l in (folder/'records.jsonl').read_text().splitlines()])
        tokens,targets,metadata=cached[key];r=metadata[index]
        assert r['split']=='train'
        x=tokens[index:index+1];y=targets[index:index+1]
        assert x.shape==(1,shard['N']) and y.shape==(1,1,shard['N']) and x[0,0]==0
        assert np.all((y[0,0,:-1]<0)|(y[0,0,:-1]==x[0,1:]))
        folder=data/pool/f'row_{len(pools[pool]["shards"]):04d}';folder.mkdir(parents=True)
        np.save(folder/'tokens.npy',x);np.save(folder/'targets.npy',y)
        r={**r,'training_identity':identity,'source_manifest_sha256':file_hash(root/'manifest.json'),
           'source_shard':shard['path'],'source_row':index}
        (folder/'records.jsonl').write_text(json.dumps(r,sort_keys=True)+'\n')
        count=int(np.count_nonzero(y>=0))
        s=dict(path=str(folder.relative_to(data)),N=shard['N'],S=1,K=0,supervised_targets=count,
               files={f.name:file_hash(f) for f in folder.iterdir()})
        pools[pool]['shards'].append(s);pools[pool]['source_records']+=1;pools[pool]['supervised_targets']+=count
        references[identity]=dict(pool=pool,local_shard=len(pools[pool]['shards'])-1,row=0,N=shard['N'],id=identity,targets=count)
    signed={}
    forbidden={tuple(p) for p in P.read(DIVERSE/'plan.json')['development_pairs']}
    forbidden|={tuple(p) for p in P.read(P.SEED/'plan.json')['excluded_pairs']}
    for name,root in [('seed',P.SEED/'dataset'),('diverse',DIVERSE/'dataset')]:
        signed[name]=[]
        for shard in manifests[name]['pools']['native']['shards']:
            for i,line in enumerate((root/shard['path']/'records.jsonl').read_text().splitlines()):
                r=json.loads(line);assert tuple(sorted((r['a'],r['b']))) not in forbidden
                identity=name+':'+r['id'];add_row(root,shard,i,'native',identity);signed[name].append(identity)
        signed[name].sort()
    assert len(signed['seed'])==32 and len(signed['diverse'])==16
    rng=random.Random(20261111);language={}
    for pool in ('assistant','general'):
        choices=[(s,i) for s in manifests['replay']['pools'][pool]['shards'] if 700<=s['N']<=900 for i in range(s['S'])]
        rng.shuffle(choices);assert len(choices)>=64
        language[pool]=[];seen=set()
        for shard,i in choices:
            record=json.loads((REPLAY/shard['path']/'records.jsonl').read_text().splitlines()[i])
            identity=pool+':'+record['document_id']
            if identity in seen:continue
            seen.add(identity);add_row(REPLAY,shard,i,pool,identity);language[pool].append(identity)
            if len(seen)==64:break
        assert len(seen)==64
    # Native loader indexes pools in this fixed order, then each pool's shards.
    offset=0
    for pool in POOL_ORDER:
        for r in references.values():
            if r['pool']==pool:r['shard']=offset+r['local_shard']
        offset+=len(pools[pool]['shards'])
    schedule=[];groups=[]
    for epoch in range(8):
        old=signed['seed'].copy();new=signed['diverse'].copy();rng.shuffle(old);rng.shuffle(new)
        for group in range(8):
            index=epoch*8+group
            identities=old[group*4:group*4+4]+new[group*2:group*2+2]+[language['assistant'][index],language['general'][index]]
            rows=[dict(references[i],epoch=epoch) for i in identities]
            assert sum(r['N'] for r in rows[:-1])<2048<=sum(r['N'] for r in rows)
            schedule.extend(rows);groups.append(dict(update=index+1,cursor=len(schedule),positions=sum(r['N'] for r in rows)))
    visits=Counter(r['id'] for r in schedule)
    assert all(visits[i]==8 for i in signed['seed']+signed['diverse']) and len(schedule)==512
    manifest=dict(format='tern-stage1-individual-whole-problems-v2',split='train',pools=pools,
                  records=sum(p['source_records'] for p in pools.values()),supervised_targets=sum(p['supervised_targets'] for p in pools.values()),
                  packing=False,padding=False,clipping=False,repeated_filler=False,
                  tokenizer_sha256=file_hash(P.PACKAGE/'tokenizer.json'),
                  source_manifests={name:file_hash(root/'manifest.json') for name,root in [('seed',P.SEED/'dataset'),('diverse',DIVERSE/'dataset'),('replay',REPLAY)]},
                  scope='48 unique signed examples plus 128 distinct language TRAIN documents; explicit eight signed epochs in order.npy',
                  excluded_remote_pairs=sorted(forbidden))
    P.write(data/'manifest.json',manifest);(data/'SEALED.sha256').write_text(file_hash(data/'manifest.json')+'\n');pin(data/'manifest.json')
    for pool in pools.values():
        for s in pool['shards']:
            for name in s['files']:pin(data/s['path']/name)
    order=np.array([[r['shard'],r['row']] for r in schedule],np.int64);np.save(out/'order.npy',order);pin(out/'order.npy')
    binary=STAGE/'individual_mixed_pilot_v1/individual_problem_train';pin(binary)
    reader=STAGE/'individual_mixed_pilot_v1/verify_individual_problems';pin(reader)
    output=P.MAIN/'runs/stage1-signed-call-diverse-training-v1';assert not output.exists()
    command=[str(binary),'individual-train',str(P.RAW),str(data),str(out/'order.npy'),str(output),
             'manifest_sha256='+file_hash(data/'manifest.json'),'order_sha256='+file_hash(out/'order.npy'),
             'updates=64','ckpt_every=64','update_positions=2048','lr=67109','seed=20261108','etrit=1',
             'attn=recompute','attn_chunk=32','layer_recompute=1']
    # Register copies of fixed input bytes; no test output influences TRAIN.
    for name,source,chat in [('development',DIVERSE,True),('frozen_remote',P.SEED,False)]:
        clone_cases(source,out/name,chat,pin)
    plan=dict(format='signed-call-diverse-training-v1',source=str(P.RAW),source_inventory=original['source_inventory'],
              source_reason='Carry RAW896 optimizer unchanged; separate registered run replays the original seed alongside new data, without resetting optimizer or reinterpreting seed2 resume metadata.',
              output=str(output),candidate=str(output/'step_64'),command=command,rows=schedule,groups=groups,
              records=len(schedule),unique_records=manifest['records'],signed_unique_records=48,signed_presentations=384,signed_epochs=8,
              input_positions=sum(r['N'] for r in schedule),supervised_targets=sum(r['targets'] for r in schedule),
              threshold=2048,evaluate=original['evaluate'],env=original['env'],protected_pins=protected,
              remote_gate=dict(required_frozen_successes=4,no_injected_calls=True,no_fallback=True),
              policy='One bounded run and its final evaluation. Fixed remote/language/native gates unchanged. No automatic promotion or second run.',
              promoted=False)
    P.write(out/'preregister.json',plan);(out/'PREREGISTERED.sha256').write_text(file_hash(out/'preregister.json')+'\n')
    print(json.dumps({k:plan[k] for k in ('records','unique_records','signed_presentations','input_positions','supervised_targets','candidate')}),flush=True)


def clone_cases(source,target,chat,pin):
    target.mkdir();plan=P.read(source/'plan.json');rows=[]
    for row in plan['rows']:
        if row['split']!='heldout':continue
        folder=target/'heldout'/row['id'];case=folder/'case';case.mkdir(parents=True)
        for name in ('prompt.npy','nonce.npy','limits.npy')+(('stops.npy',) if chat else ()):
            src=Path(row['path'])/'case'/name;pin(src);shutil.copy2(src,case/name);pin(case/name)
        r={**row,'path':str(folder)};P.write(folder/'task.json',r);rows.append(r)
    P.write(target/'plan.json',{**plan,'rows':rows,'comparison_arm':'diverse64'})
    (target/'plan.sha256').write_text(file_hash(target/'plan.json')+'\n');pin(target/'plan.json')
    shutil.copy2(source/'open_loop',target/'open_loop');pin(target/'open_loop')


def train(out,p):
    assert not Path(p['output']).exists()
    data=out/'dataset';reader=STAGE/'individual_mixed_pilot_v1/verify_individual_problems'
    r=subprocess.run([str(reader),str(data),file_hash(data/'manifest.json')],capture_output=True,text=True,
                     env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},timeout=120)
    P.write(out/'native_reader.json',dict(code=r.returncode,stdout=r.stdout,stderr=r.stderr,binary_sha256=file_hash(reader)))
    assert r.returncode==0,r.stderr
    with P.lease():
        g=P.run_child(p['command'],cwd=P.WORK,env={**os.environ,**p['env']},log=out/'train.log',seconds=1800,cap_kib=12*1024*1024,require_metal=True)
        P.write(out/'training_guard.json',g)
    assert g['code']==0 and g['stop'] is None and not g['leftover_owned_pids'] and not g['leftover_group_pids']
    dest=Path(p['candidate']);rows=[json.loads(l) for l in (dest.parent/'records.jsonl').read_text().splitlines()]
    assert len(rows)==p['records']
    for actual,wanted in zip(rows,p['rows']):
        assert all(actual[k]==wanted[k] for k in ('shard','row','N'))
    metrics=[json.loads(l) for l in (dest.parent/'metrics.jsonl').read_text().splitlines()]
    assert [m['positions'] for m in metrics]==[g['positions'] for g in p['groups']]
    assert sum(m['targets'] for m in metrics)==p['supervised_targets']
    assert sum(m['records'] for m in metrics)==p['records']
    counters=[]
    for f in P.RAW.glob('*.ct.npy'):
        before=np.load(f);after=np.load(dest/f.name)
        if before[1]>0:
            assert int(after[1])-int(before[1])==64
            counters.append(f.name)
    assert len(counters)==75
    assert int(np.load(dest/'E.tst.npy')[0])-int(np.load(P.RAW/'E.tst.npy')[0])==64
    meta=np.load(dest/'individual.meta.npy')
    assert meta[2:4].tolist()==[64,512] and meta[5]==p['input_positions']
    epoch_losses=[]
    for epoch in range(8):
        selected=[(actual,wanted) for actual,wanted in zip(rows,p['rows']) if wanted['pool']=='native' and wanted['epoch']==epoch]
        assert len(selected)==48
        epoch_losses.append(sum(a['loss_q16'] for a,w in selected)/65536/sum(a['targets'] for a,w in selected))
    P.write(out/'optimizer_check.json',dict(active_srm_tensors_advanced_64=len(counters),etrit_advanced_64=True,
            individual_meta=meta.tolist(),signed_epoch_losses=epoch_losses,
            loss_scope='Repeated identical TRAIN examples, not held-out generalization. Language rows excluded from these epoch means.'))
    for name,entry in P.read(p['source_inventory']).items():assert file_hash(P.RAW/name)==entry['sha256']
    P.write(out/'checkpoint.json',dict(path=str(dest),files={f.name:file_hash(f) for f in dest.iterdir() if f.is_file()}))
    descriptor=ABI.build_descriptor(dest,P.PACKAGE,P.SERVICE,binary=P.SERVICE/'native_skill_rpc')
    P.write(out/'candidate_descriptor.json',descriptor)
    raw=P.read(P.SEED/'heldout/heldout-000/descriptor.json')
    assert all(descriptor['pins'][k]==raw['pins'][k] for k in raw['pins'] if k!='checkpoint_sha256')
    P.write(out/'training.json',dict(completed=True,updates=len(metrics),records=len(rows),positions=p['input_positions'],
            targets=p['supervised_targets'],seconds=g['seconds'],metal=g['metal'],source_unchanged=True,
            losses=[m['loss_q16']/65536/m['targets'] for m in metrics],promoted=False))
    P.verify(out)
    print(json.dumps(P.read(out/'training.json')),flush=True)


def evaluate_remote(out,p):
    descriptor=P.read(out/'candidate_descriptor.json');receipts={}
    for name,chat in [('development',True),('frozen_remote',False)]:
        target=out/name
        M.run(target,'open_loop',STAGE/'model_call_provider_v3/provider',Path(p['candidate']),P.PACKAGE,P.SERVICE)
        M.report_baseline(target,P.PACKAGE)
        receipts[name]=arm_receipt(target,descriptor['pins']['checkpoint_sha256'],descriptor['descriptor_id'],chat)
        print(json.dumps(dict(suite=name,**receipts[name]['scores'])),flush=True)
    P.write(out/'remote_receipt.json',dict(candidate=p['candidate'],**receipts,promoted=False))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('prepare','train','remote','gates'));a.add_argument('--out',type=Path,required=True);a=a.parse_args()
    if a.action=='prepare':prepare(a.out)
    else:
        p=P.verify(a.out)
        if a.action=='train':train(a.out,p)
        elif a.action=='remote':evaluate_remote(a.out,p)
        else:P.frozen_gates(a.out,p)
