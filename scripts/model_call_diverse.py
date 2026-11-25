"""Prespecified diverse TRAIN/development continuation after a seed failure."""
import argparse,json,random,shutil,sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tokenizers import Tokenizer
from ternary.paths import MAIN,ROOT
from tfs.native_cases import OrdinaryEncoder
from tfs.native_capability import file_hash
from tfs.actor_artifact import WireGraph
from scripts import model_call_learning as M
STAGE=MAIN/'build/stage1';PACKAGE=STAGE/'local_native_prepared_v2/step_00224';SEED=STAGE/'model_call_learning_v1'

def prepare(out,chat_turns=False):
    out.mkdir(parents=True,exist_ok=False)
    assert file_hash(SEED/'plan.json')==(SEED/'plan.sha256').read_text().strip()
    seed=json.loads((SEED/'plan.json').read_text());assert seed['frozen_workload']['plan_id']==M.PLAN
    reserved={tuple(p) for p in seed['excluded_pairs']}
    reserved|={tuple(sorted((r['a'],r['b']))) for r in seed['rows']}
    pairs=[(a,b) for a in range(32) for b in range(a,32) if (a,b) not in reserved]
    rng=random.Random(20261110);rng.shuffle(pairs);chosen=pairs[:24];development=set(chosen[16:])
    tok=Tokenizer.from_file(str(PACKAGE/'tokenizer.json'));ordinary=OrdinaryEncoder(SimpleNamespace(tok=tok));enc=lambda s:ordinary.encode(s,add_special_tokens=False).ids
    lo=tok.token_to_id('<|act_tools|>');rows=[]
    policies=[
        'Call remote calc using <|act_call|>{"tool":"calc","arguments":{"a":A,"b":B,"op":OP}}<|act_end|>. OP is add or mul; integers A,B are 0..31. Wait for the reply, then give only the number.',
        'Use the remote calculator, not a native calculator token stream. Write a single JSON tool call between <|act_call|> and <|act_end|>. The tool is calc; arguments are a, b, op (add or mul), and both integers must be 0..31. Read the reply before answering.',
        'Available remote tool: calc(a:int,b:int,op:add|mul), with a and b in 0..31. Protocol: <|act_call|> then JSON with tool and arguments fields, then <|act_end|>. After the tool returns, output its numerical result.',
        'Solve the request via one remote calc CALL. CALL syntax is <|act_call|> JSON <|act_end|>; JSON identifies tool calc and arguments a, b, op. Addition uses add and multiplication uses mul. Inputs are bounded 0..31. Answer after the reply.'
    ]
    def question(a,b,op,j):
        verb='sum' if op=='add' else 'product';symbol='+' if op=='add' else '*'
        return [f'What is the {verb} of {a} and {b}? Use remote calc and answer only with the result.',f'Compute {a} {symbol} {b} through the remote calculator.',f'Please send {a} and {b} to remote calc for {"addition" if op=="add" else "multiplication"}, then report the value.',f'I need the {verb}: first number {a}, second number {b}. Obtain it with a remote tool call.'][j%4]
    parser_dir=STAGE/'model_call_provider_v3/wire/parser';graph=WireGraph(parser_dir);meta=json.loads((parser_dir/'common_parser.json').read_text());n=meta['state_size']
    parsed=[]
    for j,(a,b) in enumerate(chosen):
        split='train' if j<16 else 'heldout';name=('diverse-train-' if j<16 else 'development-')+f'{j if j<16 else j-16:03d}';op='add' if j%2==0 else 'mul'
        folder=out/split/name;case=folder/'case';case.mkdir(parents=True)
        q=question(a,b,op,j);prompt=[]
        for role,text in [('system',policies[j%4]),('user',q)]:prompt += [tok.token_to_id('<|'+role+'|>'),*enc(text),tok.token_to_id('<|end|>')]
        prompt.append(tok.token_to_id('<|assistant|>'));assert not any(lo<=t<lo+10 for t in prompt)
        np.save(case/'prompt.npy',np.array(prompt,np.int64));np.save(case/'nonce.npy',np.array([20261110,300,j,1],np.int64));np.save(case/'limits.npy',np.array([96,128],np.int64))
        if chat_turns:np.save(case/'stops.npy',np.array([tok.token_to_id(t) for t in ('<|endoftext|>','<|system|>','<|user|>','<|assistant|>','<|end|>')],np.int64))
        expected=a+b if op=='add' else a*b
        row=dict(id=name,split=split,evaluation_role='development' if split=='heldout' else 'train',a=a,b=b,op=op,question=q,expected=str(expected),path=str(folder),prompt_variant=j%4)
        if split=='train':
            arg_order=[('a','b','op'),('op','b','a'),('b','a','op'),('op','a','b')][j%4];values=dict(a=a,b=b,op=op);args={k:values[k] for k in arg_order}
            obj=dict(tool='calc',arguments=args) if j%2==0 else dict(arguments=args,tool='calc')
            text=json.dumps(obj,separators=(',',':') if j%3 else (', ',': '));state=np.zeros(n,np.int64)
            for byte,eof in [*((v,0) for v in text.encode()),(0,1)]:
                result=graph.step(np.r_[state,byte,eof]);state=result[:n]
            assert result[n+7]==1 and result[n+8]==1 and result[n+11]==0
            call=[lo+1,*enc(text),lo+9];answer=enc(str(expected))
            if chat_turns:answer.append(tok.token_to_id('<|end|>'))
            np.save(case/'call0.npy',np.array(call,np.int64));np.save(case/'answer.npy',np.array(answer,np.int64))
            row.update(call_tokens=len(call),answer_tokens=len(answer),json_text=text);parsed.append(name)
        M.save(folder/'task.json',row);rows.append(row)
    for name in ('open_loop','teacher'):shutil.copy2(SEED/name,out/name)
    plan=dict(version=1,role='prespecified training/development expansion, never frozen-gate tuning',rows=rows,source_seed_plan_sha256=file_hash(SEED/'plan.json'),frozen_workload=seed['frozen_workload'],excluded_pairs=sorted(reserved|development),development_pairs=sorted(development),train_records=16,development_records=8,teacher_records=16,heldout_records=8,training_started=False,tokenizer_sha256=file_hash(PACKAGE/'tokenizer.json'),fixed_rules=dict(seed=20261110,prompt_variants=4,argument_orders=4,top_level_orders=2,spacing_variants=2),compiled_parser_preflight=parsed)
    if chat_turns:
        earlier=json.loads((STAGE/'model_call_diverse_v1/plan.json').read_text())
        assert [(r['a'],r['b'],r['op'],r['question'],r.get('json_text')) for r in rows]==[(r['a'],r['b'],r['op'],r['question'],r.get('json_text')) for r in earlier['rows']]
        plan.update(version=2,development_arms={'raw':str(MAIN/'runs/stage1-local-native-20261108-v3/step_00896'),'seed2':str(MAIN/'runs/stage1-signed-call-seed-pilot-v1/step_2')},chat_stop_names=['<|endoftext|>','<|system|>','<|user|>','<|assistant|>','<|end|>'],supervised_chat_end_targets=16,previous_plan_sha256=file_hash(STAGE/'model_call_diverse_v1/plan.json'),change_scope='same pairs, prompts and CALL syntax; tokenizer-bound stop IDs and one supervised chat-end token per teacher answer')
        shutil.copy2(STAGE/'model_call_learning_v1/chat_loop',out/'open_loop')
    M.save(out/'plan.json',plan);(out/'plan.sha256').write_text(file_hash(out/'plan.json')+'\n')
    print(json.dumps(dict(train=16,development=8,plan_sha256=file_hash(out/'plan.json'))))

def development_candidate(out):
    plan=json.loads((out/'plan.json').read_text());assert plan['version']==2
    candidate=Path(plan['development_arms']['seed2']);arm=out/'candidate';arm.mkdir(exist_ok=False)
    newrows=[]
    for row in plan['rows']:
        if row['split']!='heldout':continue
        target=arm/'heldout'/row['id'];case=target/'case';case.mkdir(parents=True)
        for name in ('prompt.npy','nonce.npy','limits.npy','stops.npy'):shutil.copy2(Path(row['path'])/'case'/name,case/name)
        newrow={**row,'path':str(target)};M.save(target/'task.json',newrow);newrows.append(newrow)
    subplan={**plan,'rows':newrows,'comparison_arm':'seed2'};M.save(arm/'plan.json',subplan);(arm/'plan.sha256').write_text(file_hash(arm/'plan.json')+'\n');shutil.copy2(out/'open_loop',arm/'open_loop')
    M.run(arm,'open_loop',STAGE/'model_call_provider_v3/provider',candidate,PACKAGE,STAGE/'native_abi2_provider_v1')
    result=M.report_baseline(arm,PACKAGE);result.update(mode='open_loop_development_candidate',candidate=str(candidate),original_scorer_output_sha256=file_hash(arm/'baseline.json'))
    M.save(arm/'candidate_report.json',result)

def seal(out):
    plan=json.loads((out/'plan.json').read_text());assert file_hash(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    forbidden={tuple(p) for p in plan['excluded_pairs']};groups=defaultdict(list);sources={};count=total=0
    root=out/'dataset';root.mkdir(exist_ok=False)
    for row in plan['rows']:
        if row['split']!='train':continue
        assert tuple(sorted((row['a'],row['b']))) not in forbidden
        folder=Path(row['path']);case=folder/'case';x=json.loads((folder/'execution.json').read_text());assert x['mode']=='teacher' and x['provider_calls']==1
        pos=np.load(folder/'model.positions.npy');assert pos[1]==0
        tokens=np.load(folder/'model.arena.npy')[:int(pos[0])];prompt=np.r_[0,np.load(case/'prompt.npy')];call=np.load(case/'call0.npy');answer=np.load(case/'answer.npy')
        a=len(prompt);b=a+len(call);c=int(np.load(folder/'model.answer_start.npy')[0])
        assert np.array_equal(tokens[:a],prompt) and np.array_equal(tokens[a:b],call) and np.array_equal(tokens[c:],answer)
        boundary=M.authenticated_answer_boundary(folder,row,PACKAGE);assert boundary['request_matches_task'] and boundary['reply_matches_task'] and boundary['reply_end']==c
        M.verify_frames(folder)
        for kind,length in [('call0.token',len(call)),('answer',len(answer))]:
            for j in range(length):
                t=np.load(case/f'{kind}{j}.trace.npy');assert t[2]==0 and t[12]==0 and t[13]==1 and t[14]==0
        origin,mask,targets=M.origin_targets(tokens,a,b,c)
        if plan.get('version')==2:assert answer[-1]==4 and mask[-1]==1
        np.save(folder/'document.tokens.npy',tokens);np.save(folder/'document.origins.npy',origin);np.save(folder/'document.mask.npy',mask)
        metadata=dict(**row,policy_call_span=[a,b],protected_reply_span=[b,c],policy_answer_span=[c,len(tokens)],signed_reply_sha256=boundary['reply_sha256'])
        groups[len(tokens)-1].append((tokens[:-1],targets,metadata));count+=1;total+=int(mask.sum())
        for name in ('execution.json','requests.json','authenticated_frames.json','guard.json','document.tokens.npy','document.origins.npy','document.mask.npy'):sources[str(folder/name)]=file_hash(folder/name)
    assert count==16
    shards=[]
    for n,rows in sorted(groups.items()):
        folder=root/'native'/f'N{n:04d}_000';folder.mkdir(parents=True);np.save(folder/'tokens.npy',np.stack([r[0] for r in rows]));np.save(folder/'targets.npy',np.stack([r[1] for r in rows])[:,None,:])
        (folder/'records.jsonl').write_text(''.join(json.dumps(r[2],sort_keys=True)+'\n' for r in rows))
        shards.append(dict(path=str(folder.relative_to(root)),N=n,S=len(rows),K=0,supervised_targets=sum(int(np.count_nonzero(r[1]>=0)) for r in rows),files={p.name:file_hash(p) for p in folder.iterdir()}))
    pools={p:dict(source_records=0,supervised_targets=0,shards=[]) for p in ('native','actors','browser','reason_causal')};pools['native']=dict(source_records=count,supervised_targets=total,shards=shards)
    m=dict(format='tern-stage1-individual-whole-problems-v1',split='train',pools=pools,records=count,supervised_targets=total,packing=False,clipping=False,padding=False,repeated_filler=False,source_pins=sources,plan_sha256=file_hash(out/'plan.json'),tokenizer_sha256=file_hash(PACKAGE/'tokenizer.json'),frozen_workload_plan_id=plan['frozen_workload']['plan_id'],excluded_pairs=plan['excluded_pairs'],training_started=False,source_plan_version=plan['version'],supervised_chat_end_targets=count if plan['version']==2 else 0,scope='diversified new TRAIN seed; development never in TRAIN')
    M.save(root/'manifest.json',m);(root/'SEALED.sha256').write_text(file_hash(root/'manifest.json')+'\n');print(json.dumps(dict(records=count,targets=total,manifest_sha256=file_hash(root/'manifest.json'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','teacher','development','development_candidate','seal'));p.add_argument('--out',type=Path,required=True);p.add_argument('--chat-turns',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.chat_turns)
    elif a.action=='seal':seal(a.out)
    elif a.action=='development_candidate':development_candidate(a.out)
    else:
        M.run(a.out,'teacher' if a.action=='teacher' else 'open_loop',STAGE/'model_call_provider_v3/provider',MAIN/'runs/stage1-local-native-20261108-v3/step_00896',PACKAGE,STAGE/'native_abi2_provider_v1')
        if a.action=='development':M.report_baseline(a.out,PACKAGE)
