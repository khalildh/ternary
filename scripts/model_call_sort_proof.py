"""Supplied-token calc/sort v2 conformance on the full Metal model.

Fixed teacher inputs are never counted as autonomous coordination or learning.
The host does not derive a later request from an earlier result.
"""
import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tokenizers import Tokenizer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from ternary.paths import ROOT,MAIN
from tfs.actor_artifact import WireGraph
from tfs.native_cases import OrdinaryEncoder
from tfs.native_capability import file_hash
from tfs.native_numeric_service import PROFILE
from tfs import signed_bytes as F
sys.path.insert(0,str(ROOT/'scripts'))
from run_stage1_mixed_pilot_guard import run_child

STAGE=MAIN/'build/stage1';PACKAGE=STAGE/'local_native_prepared_v2/step_00224'
RAW=MAIN/'runs/stage1-local-native-20261108-v3/step_00896';SERVICE=STAGE/'native_abi2_provider_v1'


def save(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def prepare(out):
    binary=STAGE/'model_call_sort_provider_v2/conformance'
    assert binary.exists() and (out/'provider/deployment_v2.json').exists()
    shutil.copy2(binary,out/'conformance')
    tok=Tokenizer.from_file(str(PACKAGE/'tokenizer.json'));enc=OrdinaryEncoder(SimpleNamespace(tok=tok))
    encode=lambda s:enc.encode(s,add_special_tokens=False).ids
    scenarios={
        'chain': [('sort',dict(a=9,b=2,c=5),'2,5,9'),('calc',dict(a=2,b=5,op='add'),'7'),('calc',dict(a=7,b=9,op='mul'),'63')],
        'widths': [('sort',dict(a=10,b=20,c=31),'10,20,31'),('sort',dict(a=999,b=100,c=555),'100,555,999')],
    }
    fixtures=[]
    for j,(name,items) in enumerate(scenarios.items()):
        folder=out/'episodes'/name;case=folder/'case';case.mkdir(parents=True,exist_ok=False)
        np.save(case/'nonce.npy',np.array([20261111,500,j,2],np.int64))
        np.save(case/'prompt.npy',np.array([0,*encode('Use the signed numeric provider. Supplied conformance only.')],np.int64))
        np.save(case/'continue.npy',np.array(encode('.'),np.int64));np.save(case/'calls.npy',np.array([len(items)],np.int64))
        rows=[]
        for i,(tool,args,expected) in enumerate(items):
            obj=dict(tool=tool,arguments=args);text=json.dumps(obj,separators=(',',':'))
            ids=[tok.token_to_id('<|act_call|>'),*encode(text),tok.token_to_id('<|act_end|>')]
            np.save(case/f'call{i}.npy',np.array(ids,np.int64));rows.append(dict(tool=tool,arguments=args,expected=expected))
        save(case/'expected.json',rows);fixtures.append(dict(name=name,path=str(folder),calls=rows))
    pins={str(p):file_hash(p) for p in out.rglob('*.npy')}
    for p in [out/'conformance',out/'provider/deployment_v2.json',Path(__file__),ROOT/'scripts/model_call_provider_episode_v2.py']:
        pins[str(p)]=file_hash(p)
    save(out/'conformance_plan.json',dict(version=2,fixtures=fixtures,pins=pins,model=str(RAW),
        scope='Supplied CALLs and fixed inter-call tokens; no learned routing or result-to-request conversion claim.',
        request_body_bound=256,compiled_reply_bound=64,combined_service_capabilities=[1,5]))


def run(out):
    plan=json.loads((out/'conformance_plan.json').read_text())
    for name,pin in plan['pins'].items():assert file_hash(name)==pin
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_NO_GPU':'0','TERN_GPU_LOG':'1','TERN_METAL_LOG':'1',
         'TERN_THREADS':'4','TERN_GPU_BATCH_MB':'1024','TERN_METAL_HEAP_WINDOW_MB':'32','TERN_GC_MAX_MB':'512',
         'TERN_GC_GROWTH':'2','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    for fixture in plan['fixtures']:
        folder=Path(fixture['path']);assert not (folder/'guard.json').exists()
        cmd=[sys.executable,'-m','scripts.model_call_provider_episode_v2','--step',str(RAW),'--package',str(PACKAGE),
             '--service',str(SERVICE),'--profile',str(out/'provider'),'--out',str(folder),'--lock',str(STAGE/'exclusive_model.lock'),
             '--model-binary',str(out/'conformance'),'--service-binary',str(SERVICE/'native_skill_rpc'),'--mode','teacher']
        guard=run_child(cmd,cwd=ROOT,env=env,log=folder/'guard.log',seconds=180,cap_kib=12*1024*1024)
        save(folder/'guard.json',guard);assert guard['code']==0 and guard['stop'] is None
        assert not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
        print(json.dumps(dict(episode=fixture['name'],seconds=guard['seconds'],code=guard['code'])),flush=True)


def audit(out):
    plan=json.loads((out/'conformance_plan.json').read_text())
    for name,pin in plan['pins'].items():assert file_hash(name)==pin
    tok=Tokenizer.from_file(str(PACKAGE/'tokenizer.json'));schema=json.loads((PACKAGE/'tools.json').read_text())
    bases={t['kind']:t['lo'] for t in schema['tools']}
    packet=WireGraph(out/'wire/packet');phase=WireGraph(out/'wire/phase')
    checks=[];episodes=[]
    def check(label,ok):assert ok,label;checks.append(label)
    for fixture in plan['fixtures']:
        folder=Path(fixture['path']);case=folder/'case';execution=json.loads((folder/'execution.json').read_text())
        check('supplied evidence only '+fixture['name'],execution['mode']=='teacher' and execution['supplied_call_tokens'])
        check('actual executions '+fixture['name'],execution['provider_calls']==len(fixture['calls']))
        frames=json.loads((folder/'authenticated_frames.json').read_text());peer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']));service=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
        check('frame count '+fixture['name'],len(frames['frames'])==len(fixture['calls']))
        arena=np.load(folder/'model.arena.npy');results=[];request_sizes=[];reply_sizes=[]
        for j,row in enumerate(fixture['calls']):
            x=np.load(case/f'call{j}.packet_input.npy');y=packet.step(x)
            check('packet parity '+fixture['name']+str(j),np.array_equal(y,np.load(case/f'call{j}.packet.npy')))
            raw=bytes(y[13:13+int(y[12])].tolist());request_sizes.append(len(raw))
            check('packet export '+fixture['name']+str(j),raw==np.load(case/f'{2*j}.exported.npy').tobytes())
            cap=1 if row['tool']=='calc' else 5;op=(2 if row['arguments'].get('op')=='mul' else 0)
            lo=bases[row['tool']];tokens=[lo];values=[row['arguments'][k] for k in ('a','b')+(('c',) if cap==5 else ())]
            for i,value in enumerate(values):
                if i:tokens.append(lo+1+op if cap==1 else lo+8)
                tokens.extend(lo+(6 if cap==1 else 11)+int(d) for d in str(value))
            tokens.append(lo+(5 if cap==1 else 10))
            words=struct.unpack('<'+'I'*(len(raw)//4),raw)
            check('request semantics '+fixture['name']+str(j),list(words)==[j+1,*np.load(case/'nonce.npy').tolist(),cap,len(tokens),*tokens])
            signed=frames['frames'][j]
            authenticated=F.decode(bytes.fromhex(signed['request_hex']),profile=PROFILE,sender_public_key=peer,recipient_public_key=service,max_body_bytes=256)
            reply=F.decode(bytes.fromhex(signed['reply_hex']),profile=PROFILE,sender_public_key=service,recipient_public_key=peer,max_body_bytes=64)
            check('authenticated request '+fixture['name']+str(j),authenticated==raw and reply[:20]==raw[:20])
            phase_id=2*j+1;check('actual reply '+fixture['name']+str(j),reply==np.load(case/f'{phase_id}.quarantine.npy').tobytes())
            ids=list(struct.unpack('<'+'I'*((len(reply)-20)//4),reply[20:]));text=tok.decode(ids,skip_special_tokens=False)
            check('compiled result '+fixture['name']+str(j),text==row['expected']);results.append(text);reply_sizes.append(len(reply))
            positions=np.load(case/f'{phase_id}.position.npy');end=int(positions[0]);start=end-len(ids)-2
            check('protected actor reply '+fixture['name']+str(j),positions[1]==0 and arena[start:end].tolist()==[tok.token_to_id('<|act_ret|>'),*ids,tok.token_to_id('<|act_end|>')])
            ledger=np.load(case/f'{phase_id}.ledger.npy');slots=ledger[3:27].reshape(4,6)
            check('one closed logical ticket '+fixture['name']+str(j),sum(np.array_equal(s,[j+1,0,1,cap,op,2]) for s in slots)==1)
            for part in (2*j,2*j+1):
                intent=np.load(case/f'{part}.admitted.npy')
                check('intent capability/reply bound '+fixture['name']+str(part),intent[5:8].tolist()==[cap,op,j+1] and intent[17]==64 and intent[20]==512)
        for f in sorted(case.glob('phase_input*.npy')):
            x=np.load(f);y=phase.step(x)
            check('phase parity '+fixture['name']+f.stem,np.array_equal(y,np.load(case/f.name.replace('input','output'))))
            if y[6]==1:
                cap=int(y[12]);op=int(y[13]);bad=x.copy();bad[-3]=x[4]+1;z=phase.step(bad)
                check('scoped expiration '+fixture['name']+f.stem,z[6]==0 and z[45]==3 and z[48:50].tolist()==[cap,op])
                bad=x.copy();bad[3]=16 if cap==5 else 80
                check('wrong phase route '+fixture['name']+f.stem,phase.step(bad)[6]==0)
        stderr=(folder/'model.stderr.log').read_text();check('fullmodel Metal '+fixture['name'],'gpu: Apple' in stderr and 'gpu: kernel ' in stderr)
        episodes.append(dict(name=fixture['name'],results=results,request_body_bytes=request_sizes,reply_body_bytes=reply_sizes,
                             execution_sha256=file_hash(folder/'execution.json'),guard_sha256=file_hash(folder/'guard.json')))
    check('width fixtures exercise old cap',episodes[1]['request_body_bytes']==[68,80])
    check('maximum reply retains cap',episodes[1]['reply_body_bytes'][-1]==64)
    result=dict(passed=True,checks=len(checks),episodes=episodes,source_model=str(RAW),learned_routing=False,
                autonomous_coordination=False,host_result_to_request_conversion=False,combined_service=True,
                scope=plan['scope'],plan_sha256=file_hash(out/'conformance_plan.json'),checks_detail=checks)
    save(out/'conformance_receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k!='checks_detail'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','audit'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    {'prepare':prepare,'run':run,'audit':audit}[a.action](a.out)
