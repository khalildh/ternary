"""One separately registered add-on curriculum run with #355 replay preserved."""
import argparse
import copy
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from scripts import model_call_count_data_v1 as D
from scripts import model_call_chain_mix_v1 as M
from scripts import model_call_chain_result_v1 as R
from scripts import model_call_dictionary_repair_v1 as F
from scripts import model_call_dictionary_repair_audit_v1 as A
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash


def prepare(out, source):
    old=P.verify(D.REPAIR); study=D.verify(source);fresh=D.D.read(source/'dataset/manifest.json')
    assert file_hash(source/'dataset/manifest.json')==(source/'dataset/SEALED.sha256').read_text().strip()
    protected={**old['protected_pins'],**study['protected_pins']}
    def pin(p):protected[str(p)]=file_hash(p)
    for name,digest in fresh['source_pins'].items():assert file_hash(name)==digest;protected[name]=digest
    for p in (source/'plan.json',source/'REGISTERED.sha256',source/'dataset/manifest.json',source/'teacher_audit.json',Path(__file__),Path(M.__file__),Path(R.__file__),Path(A.__file__)):pin(p)
    for name in ('model_call_chain_eval_v1.py','model_call_count_eval_v1.py','model_call_first_turn.py','model_call_matched_receipt.py'):pin(Path(__file__).with_name(name))
    output=P.MAIN/'runs/stage1-call-count-curriculum-v1';assert not out.exists() and not output.exists()
    out.mkdir(parents=True);data=out/'dataset';data.mkdir()
    original=D.D.read(D.REPAIR/'dataset/manifest.json');manifest=copy.deepcopy(original)
    pools={p:dict(source_records=0,supervised_targets=0,shards=[]) for p in D.D.POOL_ORDER};refs={}
    for root,content,added in [(D.REPAIR/'dataset',original,False),(source/'dataset',fresh,True)]:
        for pool,contents in content['pools'].items():
            for shard in contents['shards']:
                src=root/shard['path'];record=json.loads((src/'records.jsonl').read_text());assert shard['S']==1 and shard['K']==0
                for name,digest in shard['files'].items():assert file_hash(src/name)==digest;pin(src/name)
                if added:
                    identity='matched_count:'+record['id'];kind={0:'no_call',1:'single',3:'chain'}[record['call_count']]
                    record.update(training_identity=identity,training_kind=kind,source_manifest_sha256=file_hash(root/'manifest.json'))
                else:identity=record['training_identity'];kind=record['training_kind']
                local=len(pools[pool]['shards']);dest=data/pool/f'row_{local:05d}';dest.mkdir(parents=True)
                for name in ('tokens.npy','targets.npy'):shutil.copy2(src/name,dest/name)
                (dest/'records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
                if not added:
                    for name,digest in shard['files'].items():assert file_hash(dest/name)==digest
                x=np.load(dest/'tokens.npy');y=np.load(dest/'targets.npy');assert x.shape==(1,shard['N']) and y.shape==(1,1,shard['N'])
                assert x.dtype==y.dtype==np.dtype('int64') and x[0,0]==0 and np.all((y[0,0,:-1]<0)|(y[0,0,:-1]==x[0,1:]))
                if added:assert y[0,0,-1]==4
                target_count=int(np.count_nonzero(y>=0));assert target_count==shard['supervised_targets']
                pools[pool]['shards'].append(dict(shard,path=str(dest.relative_to(data)),files={p.name:file_hash(p) for p in dest.iterdir()}))
                pools[pool]['source_records']+=1;pools[pool]['supervised_targets']+=target_count
                refs[identity]=dict(id=identity,pool=pool,local_shard=local,row=0,N=shard['N'],targets=target_count,kind=kind)
    newids=sorted(i for i in refs if i.startswith('matched_count:'));assert len(newids)==48
    rng=random.Random(20261123)
    # Only record lengths select the first complete accumulation schedule. No losses consulted.
    for attempt in range(10000):
        slots={}
        for epoch in range(8):
            possible=[i for i,r in enumerate(old['rows']) if r['epoch']==epoch]
            for identity in newids:
                slot=rng.choice(possible);slots.setdefault(slot,[]).append(dict(refs[identity],epoch=epoch))
        schedule=[]
        for i,row in enumerate(old['rows']):
            schedule.extend(slots.get(i,[]));schedule.append(dict(refs[row['id']],epoch=row['epoch']))
        groups,tail=F.group_schedule(schedule)
        if tail==0:break
    else:raise AssertionError('No whole-record accumulation schedule')
    assert [r['id'] for r in schedule if r['id'] not in newids]==[r['id'] for r in old['rows']]
    counts=Counter(r['id'] for r in schedule)
    assert all(counts[i]==8 for i in newids)
    assert {i:n for i,n in counts.items() if i not in newids}==dict(Counter(r['id'] for r in old['rows']))
    offset=0
    for pool in D.D.POOL_ORDER:
        for row in schedule:
            if row['pool']==pool:row['shard']=offset+row['local_shard']
        offset+=len(pools[pool]['shards'])
    manifest.update(pools=pools,records=offset,supervised_targets=sum(p['supervised_targets'] for p in pools.values()),
        scope='All #355 records unchanged; add 48 matched zero/one/three-call examples with explicit stop and protected replies masked.')
    manifest['source_manifests']['matched_count']=file_hash(source/'dataset/manifest.json')
    D.D.save(data/'manifest.json',manifest);(data/'SEALED.sha256').write_text(file_hash(data/'manifest.json')+'\n')
    for p in data.rglob('*'):
        if p.is_file():pin(p)
    np.save(out/'order.npy',np.asarray([[r['shard'],r['row']] for r in schedule],np.int64));pin(out/'order.npy')
    for name,src,chat in [('development',P.STAGE/'model_call_diverse_v2',True),('frozen_remote',P.SEED,False)]:
        M.T.clone_cases(src,out/name,chat,pin)
        cloned=D.D.read(out/name/'plan.json');cloned['comparison_arm']='call_count_curriculum_v1'
        (out/name/'plan.json').write_text(json.dumps(cloned,indent=2)+'\n')
        (out/name/'plan.sha256').write_text(file_hash(out/name/'plan.json')+'\n');pin(out/name/'plan.json')
    updates=len(groups);command=old['command'].copy();command[3:6]=[str(data),str(out/'order.npy'),str(output)]
    command[6:10]=['manifest_sha256='+file_hash(data/'manifest.json'),'order_sha256='+file_hash(out/'order.npy'),f'updates={updates}',f'ckpt_every={updates}']
    plan=dict(old,format='matched-call-count-training-v1',output=str(output),candidate=str(output/f'step_{updates}'),command=command,
        rows=schedule,groups=groups,records=len(schedule),unique_records=offset,updates=updates,input_positions=sum(r['N'] for r in schedule),
        supervised_targets=sum(r['targets'] for r in schedule),unique_chains=80,chain_presentations=640,unique_single_calls=64,single_presentations=512,
        unique_no_calls=16,no_call_presentations=128,protected_pins=protected,matched_data=str(source),matched_registration=file_hash(source/'plan.json'),
        acceptance=study['acceptance'],prior_run=str(D.REPAIR),schedule_seed=20261123,schedule_attempts=attempt+1,
        old_records_and_visits_unchanged=True,old_relative_order_unchanged=True,
        policy='One final run from RAW896; additive matched supervision. Not a matched-budget causal experiment. Frozen gates and #355 gains required; no outcome-driven retry or automatic promotion.',promoted=False)
    D.D.save(out/'preregister.json',plan);(out/'PREREGISTERED.sha256').write_text(file_hash(out/'preregister.json')+'\n');P.verify(out)
    print(json.dumps({k:plan[k] for k in ('updates','records','unique_records','input_positions','supervised_targets','candidate','schedule_attempts')}),flush=True)


def dictionary_gate(out):
    current=D.D.read(out/'gates/tools/paired_100.json')['checkpoints']['seed2']
    prior=D.D.read(D.REPAIR/'gates/tools/paired_100.json')['checkpoints']['seed2']
    successful=set(D.D.read(D.REPAIR/'repair.json')['source']['valid_success_cases'])
    evaluation=D.D.read(out/'gates/tools/plan.json');lengths=np.load(evaluation['assets']['lengths']['path']);rows=[]
    for row in evaluation['selected']:
        if not row['family'].startswith('dictionary.'):continue
        index=row['case'];traces={}
        for arm,root in [('prior',D.REPAIR),('candidate',out)]:
            traces[arm]=A.first_reply(root/'gates/tools/seed2'/f'case{index:03d}',int(lengths[index]))
        old=next(r for r in prior['cases'] if r['case']==index);new=next(r for r in current['cases'] if r['case']==index)
        assert traces['candidate']['trace_sha256']==new['trace_sha256'] and traces['prior']['trace_sha256']==old['trace_sha256']
        preserved=all(new[k]==old[k] for k in ('answer_correct','call_sequence_exact')) and traces['candidate']['first_call_span']==traces['prior']['first_call_span'] and traces['candidate']['next_policy_token']==traces['prior']['next_policy_token']
        rows.append(dict(case=index,expected_success=index in successful,answer_correct=new['answer_correct'],exact_call=new['call_sequence_exact'],
            direct_answer=traces['candidate']['next_policy_token']==F.ACCORDING,missing_preserved=preserved,traces=traces))
    positive=[r for r in rows if r['expected_success']];negative=[r for r in rows if not r['expected_success']]
    assert len(positive)==21 and len(negative)==2
    metrics=dict(answers=sum(r['answer_correct'] for r in positive),exact_calls=sum(r['exact_call'] for r in positive),
        direct_answers=sum(r['direct_answer'] for r in positive),missing_preserved=sum(r['missing_preserved'] for r in negative))
    return dict(metrics=metrics,rows=rows,pass_gate=metrics['answers']>=14 and metrics['exact_calls']==21 and metrics['direct_answers']==21 and metrics['missing_preserved']==2)


def report(out,portable):
    result=R.receipt(out);plan=P.verify(out);source=Path(plan['matched_data']);study=D.verify(source)
    dictionary=dictionary_gate(out);matched=D.D.read(out/'matched_evaluation/receipt.json')
    native=result['native']['metrics']
    result['gates'].update(native_repair_answers=native['answers']>=65,native_repair_calls=native['exact_call_sequences']>=67,
        native_repair_both=native['both']>=59,dictionary_repair_preserved=dictionary['pass_gate'],fresh_matched=matched['summary']['candidate']['passes']==24)
    result.update(format='matched-call-count-training-result-v1',all_gates_pass=all(result['gates'].values()),dictionary=dictionary,matched=matched,
        new_teacher=D.D.read(source/'teacher_audit.json'),curriculum=dict(new_unique=48,new_presentations=384,old_records_unchanged=True,
            old_relative_order_unchanged=True,registration_sha256=file_hash(source/'plan.json'),kind_loss=kind_loss(out,plan)),
        scope=plan['policy'],promoted=False)
    D.D.save(out/'result.json',result);D.D.save(portable,result)
    print(json.dumps(dict(gates=result['gates'],matched=matched['summary'],native=native,dictionary=dictionary['metrics'],language=result['language'],promoted=False)),flush=True)


def kind_loss(out,plan):
    records=[json.loads(s) for s in (Path(plan['output'])/'records.jsonl').read_text().splitlines()];result={}
    for count in (0,1,3):
        result[str(count)]=[]
        for epoch in range(8):
            rows=[a for a,b in zip(records,plan['rows']) if b['id'].startswith('matched_count:') and b['id'].endswith(f'-c{count}') and b['epoch']==epoch]
            assert len(rows)==16
            result[str(count)].append(sum(r['loss_q16'] for r in rows)/65536/sum(r['targets'] for r in rows))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','train','report'));p.add_argument('--out',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--portable',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.source)
    elif a.action=='train':M.train(a.out,P.verify(a.out))
    else:report(a.out,a.portable)
