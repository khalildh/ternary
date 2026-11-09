"""Frozen exclusions, bounded RAW896 baseline and real signed teacher episodes.

No trainer is launched. Output rows are exact independent per-problem contexts.
"""
import argparse,hashlib,json,os,random,struct,sys,re
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from tokenizers import Tokenizer
from tfs.native_cases import OrdinaryEncoder
from tfs.lifecycle_measure import workload_plan
from tfs.native_capability import file_hash
ROOT=Path(__file__).resolve().parents[1]
from ternary.paths import MAIN as BASE
PLAN='6a051b54493702ed959bc51dd44a664426c6a31e5e56881e430d73f4f5112148'

def exclusions():
    plan=workload_plan();assert plan['plan_id']==PLAN
    pairs=set()
    for c in plan['cases']:
        a,b=sorted(c['values'])[:2];pairs.add(tuple(sorted((a,b))));pairs.add(tuple(sorted((a+b,c['factor']))))
    assert len(pairs)==15
    demos={(12,31),(1,9)}
    return plan,pairs,demos

def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def prepare(out,package):
    assert not (out/'plan.json').exists(),'preserve frozen episode plan'
    tok=Tokenizer.from_file(str(package/'tokenizer.json'));ordinary=OrdinaryEncoder(SimpleNamespace(tok=tok))
    enc=lambda s:ordinary.encode(s,add_special_tokens=False).ids
    actor=json.loads((package/'actor_v2.json').read_text()) if (package/'actor_v2.json').exists() else json.loads((BASE/'runs/stage1-local-native-20261108-v3/step_00896/actor_v2.json').read_text())
    lo=actor['v0'];plan,frozen,demos=exclusions()
    held=[(17,23,'mul'),(14,27,'add'),(19,29,'mul'),(22,30,'add')]
    held_pairs={tuple(sorted((a,b))) for a,b,_ in held};assert not held_pairs&(frozen|demos)
    reserved=frozen|demos|held_pairs
    candidates=[(a,b) for a in range(32) for b in range(a,32) if (a,b) not in reserved]
    rng=random.Random(20261109);rng.shuffle(candidates)
    train=[(*pair,'add' if j%2==0 else 'mul') for j,pair in enumerate(candidates[:32])]
    system='You have the remote calc tool. To use it, emit <|act_call|> followed by a JSON object with tool "calc" and arguments a, b, op, then <|act_end|>. Allowed operations are "add" and "mul". Operands are integers 0 through 31. Read the tool reply and answer the user with the result.'
    rows=[]
    for split,cases in [('heldout',held),('train',train)]:
        for j,(a,b,op) in enumerate(cases):
            name=f'{split}-{j:03d}';folder=out/split/name;case=folder/'case';case.mkdir(parents=True)
            question=f'Use the remote calc tool to {"add" if op=="add" else "multiply"} {a} and {b}. Return only the result.'
            prompt=[]
            for role,text in [('system',system),('user',question)]:
                marker=tok.token_to_id('<|'+role+'|>');end=tok.token_to_id('<|end|>');assert marker is not None and end is not None
                prompt += [marker,*enc(text),end]
            prompt.append(tok.token_to_id('<|assistant|>'))
            assert not any(lo<=t<lo+10 for t in prompt),'literal prompt became an actor action'
            np.save(case/'prompt.npy',np.array(prompt,np.int64));np.save(case/'nonce.npy',np.array([20261109,100 if split=='heldout' else 200,j,1],np.int64))
            np.save(case/'limits.npy',np.array([96,128],np.int64))
            expected=a+b if op=='add' else a*b
            row=dict(id=name,split=split,a=a,b=b,op=op,question=question,expected=str(expected),path=str(folder))
            if split=='train':
                call=[lo+1,*enc(json.dumps(dict(tool='calc',arguments=dict(a=a,b=b,op=op)),separators=(',',':'))),lo+9]
                answer=enc(str(expected));np.save(case/'call0.npy',np.array(call,np.int64));np.save(case/'answer.npy',np.array(answer,np.int64))
                row.update(call_tokens=len(call),answer_tokens=len(answer))
            save(folder/'task.json',row);rows.append(row)
    info=dict(version=1,frozen_workload=plan,frozen_pairs=sorted(frozen),demo_pairs=sorted(demos),heldout_pairs=sorted(held_pairs),excluded_pairs=sorted(reserved),exclusion_scope='commutative pair excluded across both operations',rows=rows,teacher_records=32,heldout_records=4,base_checkpoint='RAW896',training_started=False,tokenizer_sha256=file_hash(package/'tokenizer.json'),scope='bounded baseline and seed dataset; not the complete 4k-per-skill curriculum')
    save(out/'plan.json',info);(out/'plan.sha256').write_text(file_hash(out/'plan.json')+'\n')
    return info

def run(out,mode,profile,step,package,service):
    sys.path.insert(0,str(ROOT/'scripts'))
    from run_stage1_mixed_pilot_guard import run_child
    plan=json.loads((out/'plan.json').read_text());assert file_hash(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_NO_GPU':'0','TERN_GPU_BATCH_MB':'1024','TERN_METAL_HEAP_WINDOW_MB':'32','TERN_GPU_LOG':'1','TERN_METAL_LOG':'1','TERN_THREADS':'4','TERN_GC_MAX_MB':'512','TERN_GC_GROWTH':'2','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    rows=[r for r in plan['rows'] if r['split']==('heldout' if mode=='open_loop' else 'train')]
    for row in rows:
        folder=Path(row['path'])
        if (folder/'guard.json').exists():
            old=json.loads((folder/'guard.json').read_text());assert old['code']==0 and old['stop'] is None,'preserve failed episode; inspect before retry'
            continue
        cmd=[sys.executable,'-m','scripts.model_call_provider_episode','--step',str(step),'--package',str(package),'--service',str(service),'--profile',str(profile),'--out',str(folder),'--lock',str(BASE/'build/stage1/exclusive_model.lock'),'--model-binary',str(out/('open_loop' if mode=='open_loop' else 'teacher')),'--service-binary',str(service/'native_skill_rpc'),'--mode',mode]
        receipt=run_child(cmd,cwd=ROOT,env=env,log=folder/'guard.log',seconds=180,cap_kib=12*1024*1024)
        save(folder/'guard.json',receipt)
        print(json.dumps(dict(id=row['id'],code=receipt['code'],stop=receipt['stop'],seconds=receipt['seconds'])),flush=True)
        assert receipt['code']==0 and receipt['stop'] is None,'episode did not complete'

def answer_policy_ids(traces,reply_end=None,actor=0):
    traces=np.asarray(traces,dtype=np.int64)
    if traces.ndim!=2 or traces.shape[1]!=16:raise ValueError('model trace ABI')
    boundary=-1 if reply_end is None else reply_end
    return [int(t[1]) for t in traces if t[0]==actor and t[2]==0 and t[13]==1 and t[14]==0 and t[6]>boundary and 17<=t[1]<177147]

def request_matches(words,row,lo,nonce,ticket):
    words=list(map(int,words))
    if len(words)<12 or words[:7]!=[ticket,*nonce,1,len(words)-7]:return False
    for a,b in ((row['a'],row['b']),(row['b'],row['a'])):
        expected=[lo,*[lo+6+int(d) for d in str(a)],lo+(1 if row['op']=='add' else 3),*[lo+6+int(d) for d in str(b)],lo+5]
        if words[7:]==expected:return True
    return False

def authenticated_answer_boundary(folder,row,package):
    """Use signed data, exact admitted scope, settled ledger and protected arena."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from tfs import signed_bytes as F
    from tfs.native_numeric_service import PROFILE
    requests=json.loads((folder/'requests.json').read_text());frames=json.loads((folder/'authenticated_frames.json').read_text())
    peer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']))
    service=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
    signed={}
    for pair in frames['frames']:
        request=F.decode(bytes.fromhex(pair['request_hex']),profile=PROFILE,sender_public_key=peer,recipient_public_key=service,max_body_bytes=256)
        reply=F.decode(bytes.fromhex(pair['reply_hex']),profile=PROFILE,sender_public_key=service,recipient_public_key=peer,max_body_bytes=256)
        signed[(pair['actor'],request[:20])]=(request,reply)
    schema=json.loads((package/'tools.json').read_text());lo=next(t['lo'] for t in schema['tools'] if t['kind']=='calc')
    tokenizer=Tokenizer.from_file(str(package/'tokenizer.json'));result_token=tokenizer.token_to_id('<|act_ret|>');end_token=tokenizer.token_to_id('<|act_end|>')
    arena=np.load(folder/'model.arena.npy');nonce=np.load(folder/'case/nonce.npy').tolist();last=None
    for event in requests:
        fields=event['intent']
        if fields['service_id']!=1 or fields['actor_id']!=0:continue
        reply=bytes.fromhex(event['reply_bytes_hex']);key=(0,reply[:20])
        if key not in signed or signed[key][1]!=reply:continue
        request=signed[key][0];ticket=fields['ticket'];words=struct.unpack('<'+'I'*(len(request)//4),request)
        sent=[e for e in requests if e['intent']['service_id']==0 and e['intent']['actor_id']==0 and e['intent']['ticket']==ticket and bytes.fromhex(e['request_bytes_hex'])==request]
        assert len(sent)==1,'signed reply has no unique admitted request'
        phase=event['phase'];ledger=np.load(folder/f'case/{phase}.ledger.npy')
        valid=any(ledger[3+6*j:9+6*j].tolist()==[ticket,0,1,1,fields['operation'],2] for j in range(4))
        if not valid:continue
        reply_ids=list(struct.unpack('<'+'I'*((len(reply)-20)//4),reply[20:]));end=int(np.load(folder/f'case/{phase}.position.npy')[0]);start=end-len(reply_ids)-2
        assert start>=0 and arena[start:end].tolist()==[result_token,*reply_ids,end_token],'authenticated reply was not protected decoder input'
        matches=request_matches(words,row,lo,nonce,ticket) and fields['capability']==1 and fields['operation']==(0 if row['op']=='add' else 2)
        last=dict(reply_end=end,ticket=ticket,request_matches_task=matches,reply_matches_task=tokenizer.decode(reply_ids,skip_special_tokens=False)==row['expected'],request_sha256=hashlib.sha256(request).hexdigest(),reply_sha256=hashlib.sha256(reply).hexdigest())
    return last

def report_baseline(out,package):
    tok=Tokenizer.from_file(str(package/'tokenizer.json'));plan=json.loads((out/'plan.json').read_text());rows=[]
    for row in plan['rows']:
        if row['split']!='heldout':continue
        folder=Path(row['path']);execution=json.loads((folder/'execution.json').read_text());sampled=np.load(folder/'model.sampled.npy')
        ids=sampled[:,1].tolist();policy_ids=sampled[sampled[:,2]==0,1].tolist();text=tok.decode(ids,skip_special_tokens=False)
        np.save(folder/'model.policy_sampled.npy',np.array(policy_ids,np.int64))
        boundary=authenticated_answer_boundary(folder,row,package)
        answer_ids=answer_policy_ids(sampled,None if boundary is None else boundary['reply_end'])
        final=tok.decode(answer_ids,skip_special_tokens=False).strip()
        match=re.fullmatch(r'(?:The result is\s+)?(-?\d+)\.?',final)
        answer_number=match.group(1) if match else None;answer_correct=answer_number==row['expected']
        ledger=np.load(folder/'model.calls.npy');logical_calls=int(ledger[1])
        pending=any(ledger[3+6*j+1]==0 and ledger[3+6*j+5]==1 for j in range(4))
        task_pass=answer_correct and boundary is not None and boundary['request_matches_task'] and boundary['reply_matches_task'] and not pending
        result=dict(id=row['id'],question=row['question'],expected=row['expected'],decode_tokens=ids,policy_sampled_tokens=policy_ids,forced_token_count=int(np.count_nonzero(sampled[:,2]==1)),sampled_text=text,final_ordinary_answer=final,answer_number=answer_number,logical_calls=logical_calls,answer_exact=answer_correct,provider_calls=execution['provider_calls'],task_pass=bool(task_pass),authenticated_answer_boundary=boundary,injected_call_tokens=False,fallback=False)
        save(folder/'task_result.json',result);rows.append(result)
    summary=dict(mode='open_loop_RAW896',cases=len(rows),provider_calls=sum(r['provider_calls'] for r in rows),task_passes=sum(r['task_pass'] for r in rows),answers_exact=sum(r['answer_exact'] for r in rows),rows=rows,plan_sha256=file_hash(out/'plan.json'))
    save(out/'baseline.json',summary);return summary

def origin_targets(tokens,call_start,call_end,reply_end):
    """Shift loss by one token, preserving only real policy-origin spans."""
    tokens=np.asarray(tokens,dtype=np.int64);n=len(tokens)
    if n<4 or tokens[0]!=0 or not 1<=call_start<call_end<reply_end<n:
        raise ValueError('invalid complete prompt/CALL/reply/answer spans')
    origin=np.zeros(n,np.uint8);origin[call_start:call_end]=1
    origin[call_end:reply_end]=2;origin[reply_end:]=3
    mask=np.isin(origin,[1,3]).astype(np.uint8)
    targets=np.where(mask[1:]==1,tokens[1:],-1).astype(np.int64)
    return origin,mask,targets

def verify_frames(folder):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from tfs import signed_bytes as F
    from tfs.native_numeric_service import PROFILE
    frames=json.loads((folder/'authenticated_frames.json').read_text())
    peer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']))
    service=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
    assert len(frames['frames'])==1
    pair=frames['frames'][0];assert pair['actor']==0
    request=F.decode(bytes.fromhex(pair['request_hex']),profile=PROFILE,sender_public_key=peer,recipient_public_key=service,max_body_bytes=256)
    reply=F.decode(bytes.fromhex(pair['reply_hex']),profile=PROFILE,sender_public_key=service,recipient_public_key=peer,max_body_bytes=256)
    assert request==np.load(folder/'case/0.exported.npy').tobytes() and reply==np.load(folder/'case/1.quarantine.npy').tobytes()
    return hashlib.sha256(request).hexdigest(),hashlib.sha256(reply).hexdigest()

def dataset(out,package):
    plan=json.loads((out/'plan.json').read_text());assert file_hash(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    reserved={tuple(p) for p in plan['excluded_pairs']};groups=defaultdict(list);source_pins={};total=0;calls=0;answers=0
    tok=Tokenizer.from_file(str(package/'tokenizer.json'));root=out/'dataset';root.mkdir(exist_ok=False)
    for row in plan['rows']:
        if row['split']!='train':continue
        assert tuple(sorted((row['a'],row['b']))) not in reserved
        folder=Path(row['path']);case=folder/'case';ex=json.loads((folder/'execution.json').read_text())
        assert ex['mode']=='teacher' and ex['provider_calls']==1 and ex['physical_requests']==2
        positions=np.load(folder/'model.positions.npy');assert positions[1]==0
        tokens=np.load(folder/'model.arena.npy')[:int(positions[0])].copy()
        prompt=np.r_[0,np.load(case/'prompt.npy')];call=np.load(case/'call0.npy');answer=np.load(case/'answer.npy')
        a=len(prompt);b=a+len(call);c=int(np.load(folder/'model.answer_start.npy')[0]);d=len(tokens)
        assert np.array_equal(tokens[:a],prompt) and np.array_equal(tokens[a:b],call) and np.array_equal(tokens[c:],answer)
        reply=np.load(case/'1.quarantine.npy').tobytes();ids=list(struct.unpack('<'+'I'*((len(reply)-20)//4),reply[20:]))
        assert tok.decode(ids,skip_special_tokens=False)==row['expected'] and tokens[b+1:c-1].tolist()==ids
        assert c-b==len(ids)+2 and tokens[b]==call[0]+9 and tokens[c-1]==call[-1]
        for j in range(len(call)):
            trace=np.load(case/f'call0.token{j}.trace.npy');assert trace[2]==0 and trace[12]==0 and trace[13]==1 and trace[14]==0
        for j in range(len(answer)):
            trace=np.load(case/f'answer{j}.trace.npy');assert trace[2]==0 and trace[12]==0 and trace[13]==1 and trace[14]==0
        ledger=np.load(folder/'model.calls.npy');assert ledger[1]==1 and ledger[8]==2
        boundary=authenticated_answer_boundary(folder,row,package)
        assert boundary is not None and boundary['reply_end']==c and boundary['request_matches_task']
        request_sha,reply_sha=verify_frames(folder)
        request=np.load(case/'0.exported.npy').tobytes()
        words=struct.unpack('<'+'I'*(len(request)//4),request)
        lo=next(t['lo'] for t in json.loads((package/'tools.json').read_text())['tools'] if t['kind']=='calc')
        expected_native=[lo,*[lo+6+int(d) for d in str(row['a'])],lo+(1 if row['op']=='add' else 3),*[lo+6+int(d) for d in str(row['b'])],lo+5]
        assert list(words)==[1,*np.load(case/'nonce.npy').tolist(),1,len(expected_native),*expected_native]
        from tfs.actor_artifact import WireGraph
        packet=WireGraph(BASE/'build/stage1/model_call_provider_v3/wire/packet')
        assert np.array_equal(packet.step(np.load(case/'call0.packet_input.npy')),np.load(case/'call0.packet.npy'))
        from tfs.skill_abi import EMPTY_EVENT
        for f in case.glob('call0.token*.event.npy'):assert np.array_equal(np.load(f),EMPTY_EVENT)
        origin,mask,targets=origin_targets(tokens,a,b,c)
        assert mask[0]==0 and not mask[:a].any() and not mask[b:c].any()
        np.save(folder/'document.tokens.npy',tokens);np.save(folder/'document.origins.npy',origin);np.save(folder/'document.mask.npy',mask)
        n=d-1
        metadata=dict(**row,request_sha256=request_sha,reply_sha256=reply_sha,document_sha256=hashlib.sha256(tokens.astype('<i8').tobytes()).hexdigest(),policy_call_span=[a,b],protected_reply_span=[b,c],policy_answer_span=[c,d],source_origin='actual full-RAW896 teacher replay through compiled producer + signed provider',source_tokens=d)
        groups[n].append((tokens[:-1],targets,metadata));total+=int(mask.sum());calls+=b-a;answers+=d-c
        for name in ('execution.json','requests.json','authenticated_frames.json','guard.json','document.tokens.npy','document.origins.npy','document.mask.npy'):source_pins[str(folder/name)]=file_hash(folder/name)
    shards=[]
    for n,rows in sorted(groups.items()):
        folder=root/'native'/f'N{n:04d}_000';folder.mkdir(parents=True)
        np.save(folder/'tokens.npy',np.stack([r[0] for r in rows]));np.save(folder/'targets.npy',np.stack([r[1] for r in rows])[:,None,:])
        (folder/'records.jsonl').write_text(''.join(json.dumps(r[2],sort_keys=True)+'\n' for r in rows))
        shards.append(dict(path=str(folder.relative_to(root)),N=n,S=len(rows),K=0,files={p.name:file_hash(p) for p in folder.iterdir()},supervised_targets=sum(int(np.count_nonzero(r[1]>=0)) for r in rows)))
    pools={p:dict(source_records=0,supervised_targets=0,shards=[]) for p in ('native','actors','browser','reason_causal')}
    pools['native']=dict(source_records=32,supervised_targets=total,shards=shards)
    manifest=dict(format='tern-stage1-individual-whole-problems-v1',split='train',pools=pools,records=32,supervised_targets=total,policy_call_targets=calls,policy_answer_targets=answers,packing=False,clipping=False,padding=False,repeated_filler=False,source_pins=source_pins,plan_sha256=file_hash(out/'plan.json'),tokenizer_sha256=file_hash(package/'tokenizer.json'),frozen_workload_plan_id=PLAN,excluded_pairs=plan['excluded_pairs'],origin_classes={'0':'prompt','1':'policy_call','2':'protected_reply','3':'policy_answer'},training_started=False,scope='32 verified seed examples; not complete curriculum',trainer_contract='existing individual_problem_data + individual_problem_train, B=1 and exact T per row; no optimizer changes')
    save(root/'manifest.json',manifest);(root/'SEALED.sha256').write_text(file_hash(root/'manifest.json')+'\n');return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','baseline','teacher','report','dataset'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--package',type=Path,default=BASE/'build/stage1/local_native_prepared_v2/step_00224');p.add_argument('--step',type=Path,default=BASE/'runs/stage1-local-native-20261108-v3/step_00896');p.add_argument('--profile',type=Path,default=BASE/'build/stage1/model_call_provider_v3/provider');p.add_argument('--service',type=Path,default=BASE/'build/stage1/native_abi2_provider_v1');a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.package)
    elif a.action in ('baseline','teacher'):run(a.out,'open_loop' if a.action=='baseline' else 'teacher',a.profile,a.step,a.package,a.service)
    elif a.action=='report':print(json.dumps(report_baseline(a.out,a.package)))
    else:
        m=dataset(a.out,a.package);print(json.dumps({k:v for k,v in m.items() if k not in ('pools','source_pins')}))
if __name__=='__main__':main()
