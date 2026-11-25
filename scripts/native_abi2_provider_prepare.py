"""Build a fresh opt-in two-actor numeric proof profile; never edit the package."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from tfs.actor_artifact import normalize
from tfs.actor_ref import Config
from tfs.actor_stage1 import export_control
from tfs import sort,calc,native_abi2 as A,native_capability as NC
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);profile=out/'provider';wire=out/'wire';case=out/'case'
    for d in (profile,wire,case):d.mkdir()
    names=('context','validator','system','ledger','binding','grant','application_select','application_project','application_correlate','request')
    for name in names:(wire/name).mkdir()
    ids=a.package/'native_session/canonical_fs/codec/byte_token_ids.npy';byte_ids=np.load(ids)
    nonce=[32,42,53,64];np.save(case/'nonce.npy',np.array(nonce,np.int64));np.save(case/'prompt.npy',np.array([0,33],np.int64))
    schema=json.loads((a.step/'tools.json').read_text());sc=next(t for t in schema['tools'] if t['kind']=='sort');cc=next(t for t in schema['tools'] if t['kind']=='calc')
    sl=sort.Layout(sc['lo']);cl=calc.Layout(cc['lo']);call=sl.call('sort',[9,2,5]);table=np.zeros((3,2+len(call)),np.int64)
    for j,(cap,tokens) in enumerate([(5,call),(1,[cl.CALC,cl.own[0],cl.ADD,cl.own[0],cl.EQ]),(1,[cl.CALC,cl.own[0],cl.MUL,cl.own[0],cl.EQ])]):
        table[j,0:2]=len(tokens),cap;table[j,2:2+len(tokens)]=tokens
    np.save(case/'request_table.npy',table)
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_PATH':str(ROOT/'examples/wire'),'TERN_THREADS':'2'}
    for src,args in [('actor_provider_numeric_export.tern',[wire,ids]),('actor_provider_numeric_request.tern',[wire/'request',ids,case/'nonce.npy',case/'request_table.npy'])]:
        result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire'/src),*map(str,args)],env=env,cwd=ROOT,capture_output=True,text=True,timeout=120)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    (profile/'calls').mkdir()
    for name in names:
        if name=='system':continue
        dst=profile/'calls'/f'{name}.npy' if name in ('ledger','binding','grant') else profile/f'{name}.npy'
        normalize(wire/name,dst)
    for name in ('config.npy','application_config.npy'):np.save(profile/name,np.load(wire/name))
    np.save(profile/'calls/config.npy',np.array([1,18,4,2,27],np.int64))
    actor=json.loads((a.step/'actor_v2.json').read_text())
    export_control(profile/'actors',Config(actors=2,inbox=2,context=128,work=256,calls=4,quantum=8,turns=128),actor['v0'],byte_ids,
                   provider_capable=True,namespace_actors=actor['actors'],namespace_counts=actor['count_values'])
    from tfs.actor_external import INTENT as I
    plans=[]
    for phase in range(6):
        values=dict(version=1,valid=1,request_id=1,actor_id=1,actor_epoch=1,capability=5 if phase<2 else 1,operation=2 if phase>=4 else 0,ticket=phase//2+2,
            service_id=phase%2,peer_descriptor=2,target_descriptor=22,payload_space=0,payload_byte_offset=256,
            payload_byte_length=28+4*int(table[phase//2,0]) if phase%2==0 else 0,source_role=5,source_owner=1,
            reply_space=1,reply_byte_limit=64,wait_mode=1,deadline_tick=1000,transport_byte_budget=512,
            wire_protocol_id=1,wire_protocol_version=1,payload_codec_id=1)
        values.update({f'run_nonce{i}':v for i,v in enumerate(nonce)})
        row=np.zeros(32,np.int64)
        for k,v in values.items():row[I[k]]=v
        plans.append(row)
    np.save(case/'plans.npy',np.stack(plans))
    # Verify the exported request graph's exact bytes before any Metal work.
    from tfs.actor_artifact import WireGraph
    import struct
    request_graph=WireGraph(wire/'request');checks=[]
    for stage,previous,expected in [(0,[0]*5,call),
        (1,[int(byte_ids[50]),int(byte_ids[44]),int(byte_ids[53]),int(byte_ids[44]),int(byte_ids[57])],[cl.CALC,cl.own[2],cl.ADD,cl.own[5],cl.EQ]),
        (2,[int(byte_ids[55]),0,0,0,0],[cl.CALC,cl.own[7],cl.MUL,cl.own[7],cl.EQ]),
        (1,[int(byte_ids[51]),int(byte_ids[44]),int(byte_ids[54]),int(byte_ids[44]),int(byte_ids[57])],[cl.CALC,cl.own[3],cl.ADD,cl.own[6],cl.EQ]),
        (2,[int(byte_ids[56]),0,0,0,0],[cl.CALC,cl.own[8],cl.MUL,cl.own[8],cl.EQ])]:
        length=0 if stage==0 else 5 if stage==1 else 1
        emitted=request_graph.step(np.array([stage,*previous,length],np.int64));assert emitted[0]==1
        if stage>0:assert request_graph.step(np.array([stage,*previous,length+1],np.int64))[0]==0
        raw=bytes(emitted[2:2+int(emitted[1])].tolist());words=list(struct.unpack('<'+'I'*(len(raw)//4),raw))
        assert words==[stage+2,*nonce,5 if stage==0 else 1,len(expected),*expected],words
        checks.append(dict(stage=stage,prior=previous,words=words))
    assert request_graph.step(np.array([1,*[int(byte_ids[b]) for b in b'2,599'],5],np.int64))[0]==0
    (out/'request_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    pins={str(p.relative_to(profile)):NC.file_hash(p) for p in sorted(profile.rglob('*.npy'))}
    (out/'provider_pins.json').write_text(json.dumps(pins,indent=2)+'\n')
    print(json.dumps(dict(profile=str(profile),graphs=len(pins),supplied_actions=3,learned_routing=False)))
if __name__=='__main__':main()
