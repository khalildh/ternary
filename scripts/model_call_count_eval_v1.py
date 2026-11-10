"""Predeclared fresh matched heldouts; preserves the imported frozen scorer."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from scripts import model_call_count_data_v1 as D
from scripts import model_call_schema_metrics_v1 as S
from scripts import model_call_chain_v3 as C
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash


def prepare(out):
    train=P.verify(out);source=Path(train['matched_data']);study=D.verify(source);target=out/'matched_evaluation';target.mkdir(exist_ok=False)
    rows=[];pins={};identities={}
    for arm,root in [('repair',D.REPAIR),('candidate',out)]:
        registration=P.verify(root);descriptor=D.D.read(root/'candidate_descriptor.json');inventory=D.D.read(root/'checkpoint.json')
        for name,digest in inventory['files'].items():assert file_hash(Path(inventory['path'])/name)==digest
        identities[arm]=dict(checkpoint=registration['candidate'],checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],descriptor_id=descriptor['descriptor_id'])
        for row in study['rows']:
            if row['split']!='heldout':continue
            folder=target/arm/row['id'];case=folder/'case';case.mkdir(parents=True)
            for name in ('prompt.npy','nonce.npy','limits.npy','stops.npy'):
                src=Path(row['path'])/'case'/name;shutil.copy2(src,case/name);pins[str(case/name)]=file_hash(src)
            clone=dict(row,path=str(folder),checkpoint=arm,condition={0:'arguments_only',1:'sort_only',3:'concrete_chain'}[row['call_count']])
            D.D.save(folder/'task.json',clone);pins[str(folder/'task.json')]=file_hash(folder/'task.json');rows.append(clone)
    # Deterministic paired order: prior then candidate for each case, without selection.
    rows.sort(key=lambda r:(r['id'],r['checkpoint']!='repair'))
    plan=dict(rows=rows,identities=identities,pins=pins,study_registration=file_hash(source/'plan.json'),binary=study['binary'])
    D.D.save(target/'plan.json',plan);(target/'REGISTERED.sha256').write_text(file_hash(target/'plan.json')+'\n')


def score(folder,row,identity,binary,tok,bases):
    result=S.score(folder,row,identity,binary,tok,bases)
    n=row['call_count'];traces=np.load(folder/'model.sampled.npy');boundary=result['first_chat_boundary'];index=result['boundary_index']
    termination=np.load(folder/'model.termination.npy')
    ended=boundary is not None and index is not None and int(traces[index,1])==4 and termination[0]==1 and termination[2]==index
    calls=result['authenticated_calls'];attempts=result['attempts']
    exact_count=len(attempts)==n and result['orphan_ends']==0 and all(a['closed'] and a['schema_valid'] for a in attempts) and result['provider_calls']==n and len(calls)==n
    if n==3:
        task=bool(result['full_dependency_success']);text=result['chain_score']['answer']
    elif n==1:
        kept,_,_=S.FT.first_turn(traces,np.load(folder/'case/stops.npy'))
        text=tok.decode(C.answer_policy_ids(kept,calls[0]['reply_end']),skip_special_tokens=False).strip() if len(calls)==1 and calls[0]['reply_end'] is not None else None
        task=result['first_exact_request_and_reply'] and text==row['expected_answer']
    else:
        text=result['policy_text'].strip();task=text==row['expected_answer']
    ledger=np.load(folder/'model.calls.npy');no_pending=not any(s[1]==0 and s[5]==1 for s in ledger[3:51].reshape(8,6))
    return dict(result,matched_id=row['id'],requested_calls=n,explicit_chat_end=bool(ended),exact_count_and_schema=bool(exact_count),
        answer=text,expected_answer=row['expected_answer'],task_complete=bool(task),passed=bool(task and exact_count and ended and no_pending))


def run(out):
    train=P.verify(out);D.verify(Path(train['matched_data']));target=out/'matched_evaluation'
    assert file_hash(target/'plan.json')==(target/'REGISTERED.sha256').read_text().strip();plan=D.D.read(target/'plan.json')
    for name,digest in plan['pins'].items():assert file_hash(name)==digest
    tok=Tokenizer.from_file(str(P.PACKAGE/'tokenizer.json'));bases={t['kind']:t['lo'] for t in D.D.read(P.PACKAGE/'tools.json')['tools']}
    results=[]
    for i,row in enumerate(plan['rows']):
        folder=Path(row['path']);identity=plan['identities'][row['checkpoint']]
        if not (folder/'guard.json').exists():
            assert not (folder/'execution.json').exists()
            command=[sys.executable,'-m','scripts.model_call_provider_episode_v3','--step',identity['checkpoint'],
                '--package',str(P.PACKAGE),'--service',str(P.SERVICE),'--profile',str(D.D.PROFILE/'provider'),
                '--out',str(folder),'--lock',str(P.STAGE/'exclusive_model.lock'),'--model-binary',plan['binary'],
                '--service-binary',str(P.SERVICE/'native_skill_rpc'),'--mode','open_loop']
            g=P.run_child(command,cwd=D.D.ROOT,env={**os.environ,**train['env']},log=folder/'guard.log',seconds=180,cap_kib=12*1024*1024)
            D.D.save(folder/'guard.json',g)
        result=score(folder,row,identity,Path(plan['binary']),tok,bases)
        if (folder/'score.json').exists():assert D.D.read(folder/'score.json')==result
        else:D.D.save(folder/'score.json',result)
        results.append(result)
        print(json.dumps(dict(completed=i+1,total=48,arm=row['checkpoint'],case=row['id'],passed=result['passed'],calls=result['provider_calls'],attempts=result['attempt_count'],all_operands=result['first_all_operands_even_if_invalid'],seconds=result['seconds'])),flush=True)
    def aggregate(rows):
        return dict(cases=len(rows),passes=sum(r['passed'] for r in rows),explicit_end=sum(r['explicit_chat_end'] for r in rows),
            exact_call_count=sum(r['exact_count_and_schema'] for r in rows),first_all_operands=sum(r['first_all_operands_even_if_invalid'] for r in rows if r['requested_calls']),
            first_exact_sort=sum(r['first_exact_request_and_reply'] for r in rows if r['requested_calls']),provider_calls=sum(r['provider_calls'] for r in rows))
    summary={arm:dict(aggregate([r for r in results if r['checkpoint']==arm]),by_count={str(n):aggregate([r for r in results if r['checkpoint']==arm and r['requested_calls']==n]) for n in (0,1,3)},by_length={str(n):aggregate([r for r in results if r['checkpoint']==arm and r['length']==n]) for n in range(2,6)}) for arm in plan['identities']}
    D.D.save(target/'receipt.json',dict(summary=summary,rows=results,identities=plan['identities'],plan_sha256=file_hash(target/'plan.json'),promoted=False))
    P.verify(out);D.verify(Path(train['matched_data']));print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();globals()[a.action](a.out)
