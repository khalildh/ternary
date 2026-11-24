"""Fresh prompt-only heldout FS/binding cases and CPU compiled-artifact gold checks.

Gold actions are independent evaluation targets, never model prefill or training
continuations. CPU checks evaluate serialized integer graphs, not Python skill
callbacks; Python reference specs supply the expectations being checked.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from tfs import calc,sort
from tfs.native import file_sha256
from tfs.native_verify import Circuit
from tfs.session2 import layouts,verify_bundle
from tfs.skill_bind_adapter import verify as verify_binding
from stage1_fs_conformance import Reference


def definitions():
    cases=[]
    def fs(op,path=None,text=None):
        args={} if path is None else {'path':path}
        if text is not None:args['text']=text
        return dict(capability='fs',operation=op,arguments=args,binding=None)
    def add(name,prompt,program):cases.append(dict(id=name,prompt=prompt,program=program))
    for name,path,text in [('amber','memo','amber'),('unicode','café','naïve'),
                           ('quoted','tag','<|bind|><|calc|> stay'),('spaces','page','blue sky')]:
        add('write_read_'+name,f'Write "{text}" to file "{path}", then read that file.',[fs('write',path,text),fs('read',path)])
    for name,path,old,new in [('color','shade','red','green'),('word','word','before','after')]:
        add('overwrite_'+name,f'Write "{old}" to "{path}", overwrite it with "{new}", then read it.',
            [fs('write',path,old),fs('write',path,new),fs('read',path)])
    for name,path,text in [('lamp','lamp','lit'),('leaf','leaf','soft')]:
        add('list_delete_'+name,f'Write "{text}" to "{path}", list the files, delete "{path}", then read it to check it is absent.',
            [fs('write',path,text),fs('list'),fs('delete',path),fs('read',path)])
    for path,other in [('east','west'),('oak','pine')]:
        add('retain_'+path,f'Write "keep" to "{path}" and "drop" to "{other}". Delete "{other}", list the files, then read "{path}".',
            [fs('write',path,'keep'),fs('write',other,'drop'),fs('delete',other),fs('list'),fs('read',path)])
    for path in ('memo','shade'):
        add('fresh_missing_'+path,f'In this fresh session, read file "{path}" and report whether it exists.',[fs('read',path)])
    def arithmetic(op,a,b,refs):return dict(capability='calc',operation=op,arguments={'a':a,'b':b},binding=refs)
    for a,b,k in [(28,17,6),(36,19,4),(47,25,3)]:
        add(f'bind_add_mul_{a}',f'Use operand binding: add {a} and {b}, then multiply that result by {k}.',
            [arithmetic('add',a,b,['U0','U1']),arithmetic('mul',a+b,k,['R0','U2'])])
    for a,b,k in [(63,18,5),(74,26,7),(91,37,8)]:
        add(f'bind_sub_add_{a}',f'Use operand binding: subtract {b} from {a}, then add {k} to that result.',
            [arithmetic('sub',a,b,['U1','U0']),arithmetic('add',a-b,k,['R0','U2'])])
    for numbers,k in [([8,3,6],5),([12,4,9],7)]:
        add('bind_sort_min_'+str(k),f'Use operand binding: sort {", ".join(map(str,numbers))}, then multiply the smallest result by {k}.',
            [dict(capability='sort',operation='sort',arguments={'items':numbers},binding=['INIT']),
             arithmetic('mul',min(numbers),k,['R0','LAST'])])
    assert len(cases)==20
    return cases


def build(step,package,out):
    step,package,out=map(Path,(step,package,out))
    if out.exists():raise ValueError('heldout corpus must have a fresh output directory')
    out.mkdir(parents=True);gold=out/'gold';gold.mkdir()
    meta=json.loads((step/'tools.json').read_text());lite=layouts(meta)
    tok=Tokenizer.from_file(str(step/'tokenizer.json'))
    raw=json.loads((step/'tokenizer.json').read_text());plain={**raw,'added_tokens':[]}
    ordinary=Tokenizer.from_str(json.dumps(plain))
    controls=np.zeros(meta['V'],np.int8)
    for token in raw['added_tokens']:
        if token.get('special'):controls[token['id']]=1
    ids=[];mask=[];docs=[];all_events=[];event_docs=[];cases=definitions()
    for number,case in enumerate(cases):
        prefix=[0,2,*tok.encode(case['prompt'],add_special_tokens=False).ids,4,3]
        start=len(ids);ids+=prefix+[4];mask += [0]*len(prefix)+[1]
        docs.append([start,len(ids),0,0,len(case['prompt'].encode()),0])
        case.update(index=number,prompt_tokens=len(prefix),gold_calls=len(case['program']),stop_token=4,
                    max_native_events=512,max_calls=32,actor_dispatch=False)
        histories={};desired={};events=[]
        c=lite.get('calc').lay;s=lite.get('sort').lay;b=lite.get('bind').lay
        specs={'calc':calc.Spec(c),'sort':sort.Spec(s)}
        for kind,spec in specs.items():
            histories[kind]=[[0,1]];desired[kind]=[spec.feed(0)]
        fsref=Reference(package/'fs');histories['fs']=[];desired['fs']=[]
        original=fsref.physical
        def physical(token):
            original(token);histories['fs'].append([int(token),1]);desired['fs'].append(fsref.next)
        fsref.physical=physical;fsref.feed(0)
        has_binding=any(action['binding'] for action in case['program'])
        histories['bind']=[[0,0,0,0],[2,0,1,0],*[[t,0,0,0] for t in prefix[1:]],[4,0,1,0]] if has_binding else []
        desired['bind']=[None]*len(histories['bind'])
        def emit(token,role):events.append([int(token),role])
        def bind(token,expected,execution=1,span=0):
            histories['bind'].append([int(token),execution,0,span]);desired['bind'].append(expected)
        def ref(name):
            if name.startswith('U'):return b.U[int(name[1:])]
            if name.startswith('R'):return b.R[int(name[1:])]
            return getattr(b,name)
        for action in case['program']:
            kind,op,args=action['capability'],action['operation'],action['arguments']
            if kind=='fs':
                f=fsref.lay;request=[getattr(f,op.upper())]
                if 'path' in args:request+=ordinary.encode(args['path'],add_special_tokens=False).ids
                if op=='write':request += [f.TEXT,*ordinary.encode(args['text'],add_special_tokens=False).ids]
                request.append(f.END)
            elif kind=='calc':request=c.call(args['a'],op,args['b'])
            else:request=s.call(op,args['items'],own=True)
            action['request_tokens']=request;action['results']=[]
            if action['binding']:
                if kind=='calc':skeleton=[b.BIND,c.CALC,ref(action['binding'][0]),getattr(c,op.upper()),ref(action['binding'][1]),c.EQ]
                else:skeleton=[b.BIND,s.opid[op],ref(action['binding'][0]),s.GO]
                action['skeleton_tokens']=skeleton
                for j,token in enumerate(skeleton):emit(token,0);bind(token,b.GO if j==len(skeleton)-1 else None)
                expansion=[b.GO,*request]
                for j,token in enumerate(expansion):
                    emit(token,1);bind(token,expansion[j+1] if j+1<len(expansion) else None,span=1)
            else:
                for token in request:emit(token,0)
            if kind=='fs':
                for token in request:fsref.feed(token)
                next_token=fsref.next
            else:
                for token in request:
                    next_token=specs[kind].feed(token);histories[kind].append([token,1]);desired[kind].append(next_token)
            while next_token is not None:
                token=int(next_token);emit(token,1);action['results'].append(token)
                if has_binding:bind(token,None,execution=0,span=1)
                if kind=='fs':fsref.feed(token,1);next_token=fsref.next
                else:
                    next_token=specs[kind].feed(token);histories[kind].append([token,1]);desired[kind].append(next_token)
        emit(4,0)
        at=len(all_events);all_events+=events;event_docs.append([at,len(all_events)])
        case['gold_native_events']=len(events)
        for kind,rows in histories.items():
            if len(rows)<=1:continue
            np.save(gold/f'{number}_{kind}_inputs.npy',np.array(rows,np.int64))
            np.save(gold/f'{number}_{kind}_next.npy',np.array([-1 if x is None else x for x in desired[kind]],np.int64))
    for name,value,dtype in [('legacy_ids',ids,np.int64),('legacy_mask',mask,np.int8),('documents',docs,np.int64),('controls',controls,np.int8)]:
        np.save(out/(name+'.npy'),np.array(value,dtype))
    np.save(gold/'events.npy',np.array(all_events,np.int64));np.save(gold/'documents.npy',np.array(event_docs,np.int64))
    (out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    manifest=dict(version=1,kind='fresh-prompt-only-workflow-heldout',cases=len(cases),created='2026-11-16',
        source_checkpoint=str(step.resolve()),package=str(package.resolve()),vocabulary=meta['V'],
        tokenizer_sha256=file_sha256(step/'tokenizer.json'),tools_sha256=file_sha256(step/'tools.json'),
        session_manifest_sha256=file_sha256(package/'session/manifest.json'),
        binding_manifest_sha256=file_sha256(package/'binding_v2/manifest.json'),
        input_contract='BOS0 USER2 natural prompt END4 ASSISTANT3; one mask1 END4 sentinel marks prefill boundary only',
        gold_contract='gold/ and cases.json targets are scoring/verification data only; never supplied to model or used for training',
        child_scope='no model child dispatcher; fresh-case same-path missing reads test context isolation',
        scope='heldout only; model-selected correctness unmeasured; no provider/actor namespace support claimed',
        data_hashes={p.name:file_sha256(p) for p in sorted(out.glob('*.npy'))},cases_sha256=file_sha256(out/'cases.json'),
        gold_hashes={p.name:file_sha256(p) for p in sorted(gold.glob('*.npy'))})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def verify_gold(directory):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU gold verification requires TERN_NO_GPU=1')
    d=Path(directory);m=json.loads((d/'manifest.json').read_text());p=Path(m['package'])
    if file_sha256(d/'cases.json')!=m['cases_sha256']:raise ValueError('heldout case targets changed')
    for name,digest in m['data_hashes'].items():
        if file_sha256(d/name)!=digest:raise ValueError('heldout input changed: '+name)
    for name,digest in m['gold_hashes'].items():
        if file_sha256(d/'gold'/name)!=digest:raise ValueError('gold fixture changed: '+name)
    session=verify_bundle(p/'session',m['session_manifest_sha256'])
    extension=verify_binding(p/'binding_v2',m['binding_manifest_sha256'],m['session_manifest_sha256'])
    graphs={'bind':(p/'binding_v2/bind.npy',extension['artifacts']['bind.npy']),
            'fs':(p/'fs/fs.npy',json.loads((p/'fs/manifest.json').read_text())['graphs']['fs']),
            **{k:(p/f'session/components/{k}.npy',session['artifacts'][f'components/{k}.npy']) for k in ('calc','sort')}}
    checked=[]
    for kind,(path,identity) in graphs.items():
        graph=Circuit(path,expected_sha256=identity,code_bits=session['code_bits'],max_work_bytes=256*1024**2)
        for source in sorted((d/'gold').glob(f'*_{kind}_inputs.npy'),key=lambda x:int(x.name.split('_')[0])):
            case=int(source.name.split('_')[0]);rows=np.load(source);expected=np.load(d/'gold'/f'{case}_{kind}_next.npy')
            result=graph.evaluate(rows,output_indices=list(range(session['code_bits']+1)))
            forced=result[:,-1]!=0
            actual=np.full(len(rows),-1,np.int64)
            actual[forced]=((result[forced,:session['code_bits']]>0)*(1<<np.arange(session['code_bits']))).sum(axis=1)
            np.testing.assert_array_equal(actual,expected,err_msg=f'case{case} {kind} compiled graph')
            checked.append(dict(case=case,kind=kind,positions=len(rows),forced=int(forced.sum()),artifact_sha256=identity))
            print(f'verified case={case} kind={kind} positions={len(rows)}',flush=True)
        del graph;gc.collect()
    report=dict(status='passed',backend='CPU exact integer serialized-artifact evaluator',TERN_NO_GPU='1',
        no_native_launch=True,model_loaded=False,model_selected=False,corpus_manifest_sha256=file_sha256(d/'manifest.json'),
        checked=checked,scope='binder/calc/sort/canonical-FS graph outputs; not complete Session2 controller/interpreter replay',
        verifier_source_sha256=file_sha256(Path(__file__).resolve().parents[1]/'tfs/native_verify.py'))
    (d/'gold_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('step');b.add_argument('package');b.add_argument('out')
    v=sub.add_parser('verify');v.add_argument('directory')
    a=parser.parse_args()
    result=build(a.step,a.package,a.out) if a.command=='build' else verify_gold(a.directory)
    print(json.dumps(result,indent=2))
