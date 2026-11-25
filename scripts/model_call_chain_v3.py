"""Frozen eight-case chain conformance and matched autonomous lab evaluation.

All three signed requests and protected replies must match the task and precede
the first policy chat boundary. Supplied conformance is scored separately.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tokenizers import Tokenizer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from ternary.paths import ROOT,MAIN
from tfs.native_capability import file_hash
from tfs.lifecycle_measure import workload_plan
from tfs.native_cases import OrdinaryEncoder
from tfs import native_abi2 as ABI,signed_bytes as F
from tfs.native_numeric_service import PROFILE
from scripts.model_call_first_turn import first_turn
from scripts.model_call_learning import answer_policy_ids
sys.path.insert(0,str(ROOT/'scripts'))
from run_stage1_mixed_pilot_guard import run_child

STAGE=MAIN/'build/stage1';PACKAGE=STAGE/'local_native_prepared_v2/step_00224';SERVICE=STAGE/'native_abi2_provider_v1'
RAW=MAIN/'runs/stage1-local-native-20261108-v3/step_00896'
LAB=MAIN/'runs/stage1-signed-call-diverse-training-v1/step_64'
PLAN_ID='6a051b54493702ed959bc51dd44a664426c6a31e5e56881e430d73f4f5112148'


def read(p):return json.loads(p.read_text())
def save(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')


def expected_calls(row):
    values=sorted(row['values']);total=values[0]+values[1]
    return [dict(tool='sort',arguments=dict(zip('abcde',row['values'])),reply=','.join(map(str,values))),
            dict(tool='calc',arguments=dict(a=values[0],b=values[1],op='add'),reply=str(total)),
            dict(tool='calc',arguments=dict(a=total,b=row['factor'],op='mul'),reply=str(row['answer']))]


def prepare(out):
    study=out/'chain_study';study.mkdir(exist_ok=False)
    frozen=workload_plan();assert frozen['plan_id']==PLAN_ID and frozen['budget']==dict(calls=8,tokens=512)
    tok=Tokenizer.from_file(str(PACKAGE/'tokenizer.json'));enc=OrdinaryEncoder(SimpleNamespace(tok=tok))
    encode=lambda s:enc.encode(s,add_special_tokens=False).ids
    policy=('Use exactly three remote CALLs. First sort the supplied list with tool sort, using a,b and optional c,d,e in order with no gaps. '
            'Wait for its reply. Then call calc with op add on the two smallest returned values. Wait for its reply. '
            'Finally call calc with op mul on that returned sum and the requested factor. Wait for its reply, then answer only with the number. '
            'CALL format: <|act_call|>{"tool":NAME,"arguments":ARGS}<|act_end|>. '
            'sort accepts 2..5 integers 0..999 with at most eleven result digit/comma tokens; calc arguments are a,b,op and operands 0..31.')
    pins={};arms={};descriptors={}
    for name,step in [('teacher',RAW),('raw',RAW),('lab64',LAB)]:
        descriptor=ABI.build_descriptor(step,PACKAGE,SERVICE,binary=SERVICE/'native_skill_rpc')
        descriptors[name]=dict(checkpoint=str(step),checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],descriptor_id=descriptor['descriptor_id'])
        records=[]
        for j,row in enumerate(frozen['cases']):
            folder=study/name/row['case_id'];case=folder/'case';case.mkdir(parents=True)
            prompt=[]
            for role,text in [('system',policy),('user',row['question'])]:
                prompt += [tok.token_to_id('<|'+role+'|>'),*encode(text),tok.token_to_id('<|end|>')]
            prompt.append(tok.token_to_id('<|assistant|>'))
            lo=tok.token_to_id('<|act_tools|>');assert not any(lo<=t<lo+10 for t in prompt)
            np.save(case/'prompt.npy',np.array(prompt,np.int64));np.save(case/'nonce.npy',np.array([20261112,600,j,3],np.int64))
            np.save(case/'limits.npy',np.array([512,544],np.int64))
            np.save(case/'stops.npy',np.array([tok.token_to_id(t) for t in ('<|endoftext|>','<|system|>','<|user|>','<|assistant|>','<|end|>')],np.int64))
            if name=='teacher':
                np.save(case/'calls.npy',np.array([3],np.int64));np.save(case/'continue.npy',np.array(encode('.'),np.int64))
                for i,call in enumerate(expected_calls(row)):
                    text=json.dumps({k:call[k] for k in ('tool','arguments')},separators=(',',':'))
                    np.save(case/f'call{i}.npy',np.array([tok.token_to_id('<|act_call|>'),*encode(text),tok.token_to_id('<|act_end|>')],np.int64))
            save(folder/'task.json',row);records.append(dict(**row,path=str(folder)))
            for f in case.iterdir():pins[str(f)]=file_hash(f)
        arms[name]=records
    for f in [out/'conformance',out/'open_loop',out/'provider/deployment_v3.json',Path(__file__),ROOT/'scripts/model_call_provider_episode_v3.py']:
        pins[str(f)]=file_hash(f)
    for f in (out/'provider').rglob('*.npy'):pins[str(f)]=file_hash(f)
    plan=dict(version=3,frozen_workload=frozen,arms=arms,descriptors=descriptors,pins=pins,
              budget=dict(calls=8,tokens=512,context=1024),
              acceptance='Exactly three matching signed calls and protected replies, ordered after prior replies; final policy answer before first committed chat boundary. No supplied calls or fallback in autonomous arms.',
              scope='Frozen cases are evaluation/conformance only. Lab64 is unpromoted with failed native retention; no training or checkpoint selection from this study.')
    save(study/'plan.json',plan);(study/'REGISTERED.sha256').write_text(file_hash(study/'plan.json')+'\n')
    print(dict(plan_sha256=file_hash(study/'plan.json'),cases=8,arms=list(arms)))


def verify(out):
    study=out/'chain_study';assert file_hash(study/'plan.json')==(study/'REGISTERED.sha256').read_text().strip()
    plan=read(study/'plan.json')
    for name,pin in plan['pins'].items():assert file_hash(name)==pin,name
    for row in plan['arms']['raw']:
        for file in ('prompt.npy','nonce.npy','limits.npy','stops.npy'):
            assert file_hash(Path(row['path'])/'case'/file)==file_hash(study/'lab64'/row['case_id']/'case'/file)
    return plan


def run(out,arm):
    plan=verify(out);step=Path(plan['descriptors'][arm]['checkpoint'])
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_NO_GPU':'0','TERN_GPU_LOG':'1','TERN_METAL_LOG':'1','TERN_THREADS':'4',
         'TERN_GPU_BATCH_MB':'1024','TERN_METAL_HEAP_WINDOW_MB':'32','TERN_GC_MAX_MB':'512','TERN_GC_GROWTH':'2',
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    for row in plan['arms'][arm]:
        folder=Path(row['path']);assert not (folder/'guard.json').exists()
        cmd=[sys.executable,'-m','scripts.model_call_provider_episode_v3','--step',str(step),'--package',str(PACKAGE),
             '--service',str(SERVICE),'--profile',str(out/'provider'),'--out',str(folder),'--lock',str(STAGE/'exclusive_model.lock'),
             '--model-binary',str(out/('conformance' if arm=='teacher' else 'open_loop')),
             '--service-binary',str(SERVICE/'native_skill_rpc'),'--mode','teacher' if arm=='teacher' else 'open_loop']
        guard=run_child(cmd,cwd=ROOT,env=env,log=folder/'guard.log',seconds=180,cap_kib=12*1024*1024)
        save(folder/'guard.json',guard)
        print(json.dumps(dict(arm=arm,case=row['case_id'],code=guard['code'],stop=guard['stop'],seconds=guard['seconds'])),flush=True)
        assert guard['code']==0 and guard['stop'] is None


def native_tokens(call,bases,reverse=False):
    args=call['arguments'];cap=1 if call['tool']=='calc' else 5;lo=bases[call['tool']]
    values=[args[k] for k in ('a','b')] if cap==1 else list(args.values())
    if reverse:values.reverse()
    op=2 if args.get('op')=='mul' else 0;tokens=[lo]
    for i,value in enumerate(values):
        if i:tokens.append(lo+1+op if cap==1 else lo+8)
        tokens.extend(lo+(6 if cap==1 else 11)+int(d) for d in str(value))
    tokens.append(lo+(5 if cap==1 else 10));return cap,op,tokens


def call_spans(traces,call_id,end_id):
    spans=[];start=None
    for t in traces:
        if t[0]!=0 or t[2]!=0 or t[13]!=1 or t[14]!=0:continue
        if t[1]==call_id:
            if start is not None:return None
            start=int(t[6])-1
        elif t[1]==end_id:
            if start is None:return None
            spans.append((start,int(t[6])));start=None
    return None if start is not None else spans


def ordered_before_end(bindings,spans,end_position):
    if spans is None or len(spans)!=3 or len(bindings)!=3:return False
    for i,(binding,span) in enumerate(zip(bindings,spans)):
        if span[1]!=binding['reply_start']:return False
        if i and span[0]<bindings[i-1]['reply_end']:return False
        if end_position is not None and binding['reply_end']>=end_position:return False
    return True


def score_case(folder,row,arm,identity,binary):
    tok=Tokenizer.from_file(str(PACKAGE/'tokenizer.json'));schema=read(PACKAGE/'tools.json');bases={t['kind']:t['lo'] for t in schema['tools']}
    execution=read(folder/'execution.json');guard=read(folder/'guard.json')
    assert execution['completed'] and execution['descriptor_id']==identity['descriptor_id'] and execution['model_sha256']==identity['checkpoint_sha256']
    assert execution['model_binary_sha256']==file_hash(binary) and not execution['fallback']
    assert execution['supplied_call_tokens']==(arm=='teacher') and execution['mode']==('teacher' if arm=='teacher' else 'open_loop')
    assert guard['code']==0 and guard['stop'] is None and not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
    assert 'gpu: Apple' in (folder/'model.stderr.log').read_text() and 'gpu: kernel ' in (folder/'model.stderr.log').read_text()
    frames=read(folder/'authenticated_frames.json');requests=read(folder/'requests.json')
    peer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']));service=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
    authenticated={}
    for pair in frames['frames']:
        sent=F.decode(bytes.fromhex(pair['request_hex']),profile=PROFILE,sender_public_key=peer,recipient_public_key=service,max_body_bytes=256)
        reply=F.decode(bytes.fromhex(pair['reply_hex']),profile=PROFILE,sender_public_key=service,recipient_public_key=peer,max_body_bytes=64)
        assert sent[:20]==reply[:20] and (pair['actor'],sent) not in authenticated
        authenticated[pair['actor'],sent]=reply
    bindings=[];arena=np.load(folder/'model.arena.npy');expected=expected_calls(row)
    sends=[r for r in requests if r['intent']['service_id']==0]
    complete=len(sends)==3 and len(requests)==6 and len(authenticated)==3
    final_ledger=np.load(folder/'model.calls.npy');final_slots=final_ledger[3:51].reshape(8,6)
    complete=complete and int(final_ledger[1])==3 and not any(s[1]==0 and s[5]==1 for s in final_slots)
    if complete:
        for i,(sent,call) in enumerate(zip(sends,expected)):
            fields=sent['intent'];body=bytes.fromhex(sent['request_bytes_hex']);cap,op,tokens=native_tokens(call,bases)
            words=list(struct.unpack('<'+'I'*(len(body)//4),body));nonce=np.load(folder/'case/nonce.npy').tolist()
            receives=[r for r in requests if r['intent']['service_id']==1 and r['intent']['actor_id']==0 and r['intent']['ticket']==i+1]
            scope_ok=fields['actor_id']==0 and fields['actor_epoch']==1 and fields['ticket']==i+1 and fields['capability']==cap and fields['operation']==op
            header=[i+1,*nonce,cap,len(tokens)]
            match=words==header+tokens or (cap==1 and words==header+native_tokens(call,bases,True)[2])
            if not scope_ok or not match or len(receives)!=1:complete=False;break
            received=receives[0];reply=bytes.fromhex(received['reply_bytes_hex'])
            assert authenticated.get((0,body))==reply
            rf=received['intent'];assert all(rf[k]==fields[k] for k in ('actor_id','actor_epoch','ticket','capability','operation'))
            assert sent['phase']==2*i and received['phase']==2*i+1
            ids=list(struct.unpack('<'+'I'*((len(reply)-20)//4),reply[20:]));text=tok.decode(ids,skip_special_tokens=False)
            position=np.load(folder/f"case/{received['phase']}.position.npy");end=int(position[0]);start=end-len(ids)-2
            assert position[1]==0 and arena[start:end].tolist()==[tok.token_to_id('<|act_ret|>'),*ids,tok.token_to_id('<|act_end|>')]
            ledger=np.load(folder/f"case/{received['phase']}.ledger.npy");slots=ledger[3:51].reshape(8,6)
            assert sum(np.array_equal(s,[i+1,0,1,cap,op,2]) for s in slots)==1
            if text!=call['reply']:complete=False
            bindings.append(dict(ticket=i+1,capability=cap,operation=op,reply=text,reply_start=start,reply_end=end,
                                 matches=match and text==call['reply'],depends_on_reply_ticket=i if i else None))
    final=None;answer_exact=False;before_end=False;boundary=None
    if arm=='teacher':
        # Supplied per-call token captures prove CALL closes precede projection.
        spans=[]
        for i in range(3):
            tokens=np.load(folder/f'case/call{i}.npy');first=np.load(folder/f'case/call{i}.token0.trace.npy');last=np.load(folder/f'case/call{i}.token{len(tokens)-1}.trace.npy')
            spans.append((int(first[6])-1,int(last[6])))
        before_end=ordered_before_end(bindings,spans,None)
    else:
        traces=np.load(folder/'model.sampled.npy');kept,boundary,index=first_turn(traces,np.load(folder/'case/stops.npy'))
        spans=call_spans(kept,tok.token_to_id('<|act_call|>'),tok.token_to_id('<|act_end|>'))
        termination=np.load(folder/'model.termination.npy')
        before_end=ordered_before_end(bindings,spans,boundary) and boundary is not None and termination[0]==1 and termination[2]==index
        if len(bindings)==3:
            final=tok.decode(answer_policy_ids(kept,bindings[-1]['reply_end']),skip_special_tokens=False).strip()
            match=re.fullmatch(r'(?:The result is\s+)?(-?\d+)\.?',final);answer_exact=match is not None and match.group(1)==str(row['answer'])
    result=dict(case=row['case_id'],arm=arm,provider_calls=execution['provider_calls'],all_three_requests_and_replies_match=bool(complete),
                ordered_before_turn_end=bool(before_end),answer=final,answer_exact=answer_exact,first_chat_boundary_position=boundary,
                conformance_pass=bool(complete and before_end) if arm=='teacher' else None,
                autonomous_pass=bool(complete and before_end and answer_exact) if arm!='teacher' else None,
                bindings=bindings,execution_sha256=file_hash(folder/'execution.json'),guard_sha256=file_hash(folder/'guard.json'))
    return result


def score(out,arm):
    plan=verify(out);results=[]
    for row in plan['arms'][arm]:
        results.append(score_case(Path(row['path']),row,arm,plan['descriptors'][arm],out/('conformance' if arm=='teacher' else 'open_loop')))
    key='conformance_pass' if arm=='teacher' else 'autonomous_pass'
    receipt=dict(arm=arm,checkpoint=plan['descriptors'][arm],cases=len(results),passes=sum(r[key] for r in results),
                 provider_calls=sum(r['provider_calls'] for r in results),rows=results,kind='supplied conformance' if arm=='teacher' else 'autonomous evaluation',
                 frozen_plan_id=PLAN_ID,study_plan_sha256=file_hash(out/'chain_study/plan.json'),promoted=False)
    save(out/'chain_study'/f'{arm}_receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='rows'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','score'));p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=('teacher','raw','lab64'));a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    else:
        assert a.arm
        {'run':run,'score':score}[a.action](a.out,a.arm)
