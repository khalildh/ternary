"""Preregistered matched zero/one/three-call TRAIN and untouched held-out cases."""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
from scripts import model_call_chain_data_v1 as D
from scripts import model_call_chain_v3 as C
from scripts import model_call_schema_diagnostic_v1 as Q
from scripts import model_call_schema_metrics_v1 as S
from scripts import model_call_seed_pilot as P
from tfs.actor_artifact import WireGraph
from tfs.native_capability import file_hash
from tfs.native_cases import OrdinaryEncoder

REPAIR = P.STAGE / 'model_call_dictionary_repair_v1'
DIAGNOSTIC = P.STAGE / 'model_call_schema_diagnostic_v1'
TEACHER = P.STAGE / 'model_call_count_teacher_v1_binary'
POLICY = ('Tools: sort(a,b,c?,d?,e?) and calc(a,b,op), where op is add or mul. '
          'Send JSON with tool and arguments fields between <|act_call|> and <|act_end|>; wait for each reply. '
          'For sort, copy every input value to a,b,c,d,e in order, without gaps. '
          'Make exactly the requested number of calls. Output only the requested answer, then end the turn.')
REQUESTS = {
    0: 'Use zero calls. Copy the input values in their original order, separated by commas. Ignore the multiplier.',
    1: 'Use one call to sort all input values. Answer with the sorted values separated by commas. Ignore the multiplier.',
    3: 'Use three calls: sort all input values; calc add the two smallest returned values; calc mul that returned sum by the supplied multiplier. Answer with the final number.'}


def fresh_cases(excluded_pairs, excluded_lists):
    rng = random.Random(20261122); used_pairs = set(excluded_pairs); used_lists = set(excluded_lists); rows = []
    # Reserve evaluation first, with no outcome-dependent selection.
    for split, count in [('heldout', 2), ('train', 4)]:
        for n in (5, 4, 3, 2):
            for i in range(count):
                for trial in range(1000000):
                    a, b = sorted(rng.sample(range(0, 32), 2))
                    if a + b > 31 or (a, b) in used_pairs: continue
                    tail = [rng.randrange(b, 100 if i % 2 else 32) for _ in range(n - 2)]
                    values = [a, b, *tail]
                    if len(values) != n or len(','.join(map(str, values))) > 11: continue
                    if tuple(sorted(values)) in used_lists: continue
                    fs = [f for f in range(2, 32) if tuple(sorted((a+b, f))) not in used_pairs and tuple(sorted((a+b, f))) != (a,b)]
                    if not fs: continue
                    rng.shuffle(values)
                    if n > 3: values.remove(a); values.append(a)
                    if values == sorted(values): values.reverse()
                    factor = rng.choice(fs)
                    row = dict(case_id=f'count-{split}-n{n}-{i:03d}', split=split, length=n, values=values, factor=factor, answer=(a+b)*factor)
                    if n > 3: assert sum(sorted(values[:3])[:2]) * factor != row['answer']
                    used_pairs |= D.pairs(row); used_lists.add(tuple(sorted(values))); rows.append(row); break
                else: raise AssertionError(f'Fresh case selection exhausted: {split} {n} {i}')
    return rows


def expected(row):
    return C.expected_calls(row)[:row['call_count']]


def answer(row):
    if row['call_count'] == 0: return ','.join(map(str, row['values']))
    if row['call_count'] == 1: return ','.join(map(str, sorted(row['values'])))
    return str(row['answer'])


def verify(out):
    assert file_hash(out / 'plan.json') == (out / 'REGISTERED.sha256').read_text().strip()
    plan = D.read(out / 'plan.json')
    for name, digest in plan['protected_pins'].items(): assert file_hash(name) == digest, name
    return plan


def prepare(out):
    prior = P.verify(REPAIR); protected = dict(prior['protected_pins'])
    def pin(p): protected[str(p)] = file_hash(p)
    for root in (REPAIR, Q.OLD):
        for name in ('preregister.json','PREREGISTERED.sha256','checkpoint.json','candidate_descriptor.json','result.json'): pin(root / name)
        for name, digest in D.read(root / 'checkpoint.json')['files'].items():
            p = Path(D.read(root / 'checkpoint.json')['path']) / name
            assert file_hash(p) == digest; pin(p)
    forbidden, lists = Q.exclusions(pin)
    for name in ('plan.json','REGISTERED.sha256','result.json'): pin(DIAGNOSTIC / name)
    for row in D.read(DIAGNOSTIC / 'plan.json')['cases']:
        forbidden |= D.pairs(row); lists.add(tuple(sorted(row['values'])))
    cases = fresh_cases(forbidden, lists)
    assert Counter(r['split'] for r in cases) == {'train':16,'heldout':8}
    for p in (Path(__file__), Path(S.__file__), Path(C.__file__), Path(Q.__file__), Path(P.__file__),
              D.ROOT / 'scripts/model_call_count_train_v1.py', D.ROOT / 'scripts/model_call_count_eval_v1.py',
              D.ROOT / 'scripts/model_call_provider_episode_v3.py',
              D.ROOT / 'examples/actor_model_provider_count_teacher_v1.tern', TEACHER, D.PROFILE / 'open_loop', P.SERVICE / 'native_skill_rpc'):
        pin(p)
    for p in (D.PROFILE / 'provider').rglob('*'):
        if p.is_file(): pin(p)
    out.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(P.PACKAGE/'tokenizer.json')); enc = OrdinaryEncoder(SimpleNamespace(tok=tok))
    encode = lambda s: enc.encode(s,add_special_tokens=False).ids
    rows = []
    for index, case in enumerate(cases):
        for count in (0,1,3):
            row = dict(case, id=case['case_id']+f'-c{count}', call_count=count)
            user = f"Values: {case['values']}. Multiplier: {case['factor']}. {REQUESTS[count]}"
            prompt = []
            for role, text in [('system', POLICY), ('user', user)]:
                prompt += [tok.token_to_id(f'<|{role}|>'), *encode(text), 4]
            prompt.append(3)
            lo = tok.token_to_id('<|act_tools|>'); assert not any(lo <= t < lo+10 for t in prompt)
            # No answer/call fixtures enter held-out folders.
            folder = out / case['split'] / row['id']; inputs = folder/'case'; inputs.mkdir(parents=True)
            row.update(path=str(folder),user=user,policy=POLICY,expected_answer=answer(row))
            arrays = dict(prompt=prompt,nonce=[20261122,357,index,count],limits=[512,544],stops=[0,1,2,3,4])
            if case['split'] == 'train':
                arrays.update(calls=[count], **{'continue':[], 'answer':[*encode(answer(row)),4]})
                for i, call in enumerate(expected(row)):
                    text = json.dumps({k:call[k] for k in ('tool','arguments')},separators=(',',':'))
                    arrays[f'call{i}'] = [lo+1,*encode(text),lo+9]
            for name, ids in arrays.items():
                p=inputs/f'{name}.npy'; np.save(p,np.asarray(ids,np.int64)); pin(p)
            D.save(folder/'task.json',row);pin(folder/'task.json');rows.append(row)
    plan = dict(format='matched-call-count-data-v1',rows=rows,cases=cases,policy=POLICY,requests=REQUESTS,
        train_records=48,heldout_records=24,train_groups=16,heldout_groups=8,selection_seed=20261122,
        exclusions=dict(calculator_pairs=sorted(forbidden),canonical_lists=sorted(lists),no_test_data_read=True,
            scope='Known earlier signed/replay/frozen/VALID and #356 diagnostic operands, plus mutual numeric disjointness between all new groups.'),
        source_checkpoint=str(P.RAW),source_identity=D.read(D.PROFILE/'chain_study/plan.json')['descriptors']['teacher'],
        teacher=str(TEACHER),binary=str(D.PROFILE/'open_loop'),env=prior['env'],protected_pins=protected,
        training_policy=dict(source='RAW896 with carried optimizer',intervention='Add 48 matched whole examples eight times to the unchanged #355 records and visits; preserve their relative order. Deterministic whole-record insertion, no packing.',
            presentations=8,lr_q32=67109,position_accumulation=2048,seed=20261108,automatic_retry=False,
            native_replay='All 1026 #355 native replay records retained, including standalone dictionary positives.',language_replay='All 257 #355 documents retained.'),
        acceptance=dict(fresh_matched=24,frozen_chains=8,frozen_single_archived=4,frozen_single_first_turn=4,
            native_answers=65,native_exact_calls=67,native_both=59,dictionary_answers=14,dictionary_exact_calls=21,
            dictionary_answer_transitions=21,missing_dictionary_cases_preserved=2,max_language_ce_delta_from_RAW=.03),
        evaluation='One candidate and #355 baseline on 24 fresh matched cases, plus original frozen/retention gates. Full Metal, 512 sampled tokens, 8 allowed calls. All counts/operands/answers and explicit end required; no supplied calls.',
        mask='Only policy CALL spans and final answer plus chat-end; every protected reply and prompt masked. Zero-call rows are local exact-copy references, not signed service captures.',
        policy_no_retry='One preregistered training run; no changed holdouts/scorers/ABI, outcome-driven retraining or automatic promotion.',promoted=False)
    D.save(out/'plan.json',plan);(out/'REGISTERED.sha256').write_text(file_hash(out/'plan.json')+'\n')
    verify(out);print(json.dumps(dict(train=48,heldout=24,registration=file_hash(out/'plan.json'))),flush=True)


def capture(out):
    plan=verify(out)
    for row in plan['rows']:
        if row['split']!='train' or row['call_count']==0: continue
        folder=Path(row['path'])
        if (folder/'guard.json').exists():
            g=D.read(folder/'guard.json');assert g['code']==0 and g['stop'] is None;continue
        assert not (folder/'execution.json').exists()
        cmd=[sys.executable,'-m','scripts.model_call_provider_episode_v3','--step',plan['source_checkpoint'],
            '--package',str(P.PACKAGE),'--service',str(P.SERVICE),'--profile',str(D.PROFILE/'provider'),
            '--out',str(folder),'--lock',str(P.STAGE/'exclusive_model.lock'),'--model-binary',plan['teacher'],
            '--service-binary',str(P.SERVICE/'native_skill_rpc'),'--mode','teacher']
        g=P.run_child(cmd,cwd=D.ROOT,env={**os.environ,**plan['env']},log=folder/'guard.log',seconds=180,cap_kib=12*1024*1024)
        D.save(folder/'guard.json',g);print(json.dumps(dict(case=row['id'],seconds=g['seconds'],code=g['code'],stop=g['stop'])),flush=True)
        assert g['code']==0 and g['stop'] is None
    verify(out)


def targets(tokens,prompt_end,call_spans,reply_spans,answer_span):
    origin=np.full(len(tokens),-1,np.int64)
    for a,b,k in [(0,prompt_end,0),*[(a,b,1) for a,b in call_spans],*[(a,b,2) for a,b in reply_spans],(*answer_span,3)]:
        assert 0<=a<=b<=len(tokens) and np.all(origin[a:b]==-1);origin[a:b]=k
    assert np.all(origin>=0) and tokens[-1]==4
    mask=np.isin(origin,[1,3]).astype(np.int64)
    assert mask[-1]==1 and mask[0]==0
    return origin,mask,np.where(mask[1:],np.asarray(tokens[1:],np.int64),-1)


def seal(out):
    plan=verify(out);data=out/'dataset';data.mkdir(exist_ok=False)
    tok=Tokenizer.from_file(str(P.PACKAGE/'tokenizer.json'));bases={t['kind']:t['lo'] for t in D.read(P.PACKAGE/'tools.json')['tools']}
    packet=WireGraph(D.PROFILE/'wire/packet');shards=[];audits=[];pins={};total=0
    for row in plan['rows']:
        if row['split']!='train':continue
        folder=Path(row['path']);case=folder/'case';prompt=np.r_[0,np.load(case/'prompt.npy')];a=np.load(case/'answer.npy')
        calls=[];replies=[];cursor=len(prompt);n=row['call_count'];bindings=[]
        if n:
            ex=D.read(folder/'execution.json');g=D.read(folder/'guard.json')
            assert ex['completed'] and ex['mode']=='teacher' and ex['supplied_call_tokens'] and not ex['fallback']
            assert ex['descriptor_id']==plan['source_identity']['descriptor_id'] and ex['model_sha256']==plan['source_identity']['checkpoint_sha256']
            assert ex['model_binary_sha256']==file_hash(TEACHER) and ex['provider_calls']==n and ex['physical_requests']==2*n
            assert g['code']==0 and g['stop'] is None and not g['leftover_owned_pids'] and not g['leftover_group_pids']
            log=(folder/'model.stderr.log').read_text();assert 'gpu: Apple' in log and 'gpu: kernel ' in log
            pos=np.load(folder/'model.positions.npy');assert pos[1]==0
            tokens=np.load(folder/'model.arena.npy')[:int(pos[0])];assert np.array_equal(tokens[:cursor],prompt)
            bindings=S.authenticated_calls(folder,tok,bases);assert len(bindings)==n
            assert len(D.read(folder/'authenticated_frames.json')['frames'])==n
            ledger=np.load(folder/'model.calls.npy');assert ledger[1]==n
            assert not any(s[1]==0 and s[5]==1 for s in ledger[3:51].reshape(8,6))
            for i,(binding,wanted) in enumerate(zip(bindings,expected(row))):
                call=np.load(case/f'call{i}.npy');end=cursor+len(call)
                assert np.array_equal(tokens[cursor:end],call) and end==binding['reply_start']
                assert binding['authenticated'] and binding['scope_valid'] and binding['ticket']==i+1
                cap,op,ids=C.native_tokens(wanted,bases)
                assert binding['capability']==cap and binding['operation']==op and binding['native_tokens']==ids and binding['reply']==wanted['reply']
                assert np.array_equal(packet.step(np.load(case/f'call{i}.packet_input.npy')),np.load(case/f'call{i}.packet.npy'))
                for j,token in enumerate(call):
                    t=np.load(case/f'call{i}.token{j}.trace.npy');assert t[[0,1,2,12,13,14,6]].tolist()==[0,int(token),0,0,1,0,cursor+j+1]
                calls.append((cursor,end));replies.append((end,binding['reply_end']));cursor=binding['reply_end']
            assert int(np.load(folder/'model.answer_start.npy')[0])==cursor and np.array_equal(tokens[cursor:],a)
            for j,token in enumerate(a):
                t=np.load(case/f'answer{j}.trace.npy');assert t[[0,1,2,12,13,14,6]].tolist()==[0,int(token),0,0,1,0,cursor+j+1]
            for name in ('execution.json','guard.json','requests.json','authenticated_frames.json'):pins[str(folder/name)]=file_hash(folder/name)
        else:tokens=np.r_[prompt,a]
        origin,mask,y=targets(tokens,len(prompt),calls,replies,(cursor,len(tokens)))
        for name,value in [('tokens',tokens),('origins',origin),('mask',mask)]:
            p=folder/f'document.{name}.npy';np.save(p,value);pins[str(p)]=file_hash(p)
        metadata=dict(row,family=f'signed.matched_call_count_{n}' if n else 'policy.copy_no_call',
            policy_call_spans=calls,protected_reply_spans=replies,policy_answer_span=[cursor,len(tokens)],supervised_chat_end=True,
            source_origin='Full Metal signed teacher capture' if n else 'Exact input-copy reference; no service execution claimed')
        dest=data/'native'/row['id'];dest.mkdir(parents=True)
        np.save(dest/'tokens.npy',tokens[:-1][None,:]);np.save(dest/'targets.npy',y[None,None,:])
        (dest/'records.jsonl').write_text(json.dumps(metadata,sort_keys=True)+'\n')
        count=int(mask.sum());total+=count
        shards.append(dict(path=str(dest.relative_to(data)),N=len(tokens)-1,S=1,K=0,supervised_targets=count,files={p.name:file_hash(p) for p in dest.iterdir()}))
        audits.append(dict(id=row['id'],calls=n,bindings=bindings,N=len(tokens)-1,targets=count,chat_end_supervised=True,protected_reply_targets=0))
    assert len(audits)==48 and sum(r['calls'] for r in audits)==64
    pools={p:dict(source_records=0,supervised_targets=0,shards=[]) for p in D.POOL_ORDER}
    pools['native']=dict(source_records=48,supervised_targets=total,shards=shards)
    manifest=dict(format='tern-stage1-individual-whole-problems-v2',split='train',records=48,pools=pools,supervised_targets=total,
        tokenizer_sha256=file_hash(P.PACKAGE/'tokenizer.json'),source_pins=pins,packing=False,padding=False,clipping=False,repeated_filler=False,
        plan_sha256=file_hash(out/'plan.json'),supervised_chat_end_targets=48,signed_requests=64,protected_replies=64)
    D.save(out/'teacher_audit.json',dict(rows=audits,records=48,signed_requests=64,all_reply_targets_masked=True))
    D.save(data/'manifest.json',manifest);(data/'SEALED.sha256').write_text(file_hash(data/'manifest.json')+'\n')
    print(json.dumps(dict(records=48,targets=total,signed_requests=64,min_N=min(r['N'] for r in audits),max_N=max(r['N'] for r in audits))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','capture','seal'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    globals()[a.action](a.out)
