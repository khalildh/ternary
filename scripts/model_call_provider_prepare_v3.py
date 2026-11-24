"""Version 3 bounded calc/sort CALL profile; supplied fixtures are conformance only."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from types import SimpleNamespace
from tfs.native_cases import OrdinaryEncoder
from tfs.actor_artifact import normalize
from tfs.actor_ref import Config
from tfs.actor_stage1 import export_control
from tfs.actor_registry import export_common_parser,definition
from tfs.actor_common_profile import definitions
from tfs.native_capability import file_hash
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    for n in ('step','package','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    profile=out/'provider';wire=out/'wire';case=out/'case';producer=profile/'producer'
    for d in (profile,wire,case,producer,profile/'calls'):d.mkdir(parents=True,exist_ok=True)
    records=[x for x in definitions() if x['name']=='calc']
    records.append(definition('sort','ascending sort of 2..5 integers 0..999; optional c,d,e contiguous; reply digits and commas at most 11 tokens; signed numeric v3',{'a':'int','b':'int','c':'?int','d':'?int','e':'?int'},'str',5,0))
    parser=export_common_parser(records,wire/'parser',max_args=8,arena_bytes=512)
    normalize(wire/'parser',producer/'parser.npy')
    syms=parser['symbols'];keys=[syms.index(n) for n in ('a','b','op','c','d','e')];ops=[syms.index(n) for n in ('add','sub','mul','div')]
    codec=a.package/'native_session/canonical_fs/codec';byte_ids=np.load(codec/'byte_token_ids.npy')
    spans=np.load(codec/'token_piece_offsets.npy');pieces=np.load(codec/'token_piece_bytes.npy')
    schema=json.loads((a.step/'tools.json').read_text());lo=next(x['lo'] for x in schema['tools'] if x['kind']=='calc')
    sort_lo=next(x['lo'] for x in schema['tools'] if x['kind']=='sort')
    np.save(case/'params.npy',np.array([*keys,*ops,lo,sort_lo,len(pieces),int(spans[:,1].max())],np.int64))
    names=('context','validator','system','ledger','binding','grant','application_select','application_project','application_correlate',
           'adapter','piece','ingress','preview','admission','scope','adapter_input','profile','packet','phase')
    for n in names:(wire/n).mkdir()
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_PATH':str(ROOT/'examples/wire'),'TERN_THREADS':'2'}
    r=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_model_provider_export_v3.tern'),str(wire),str(codec/'byte_token_ids.npy'),str(case/'params.npy')],env=env,cwd=ROOT,capture_output=True,text=True,timeout=180)
    (out/'export.log').write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for i,n in enumerate(names):
        if n=='system':continue
        dst=profile/'calls'/f'{n}.npy' if n in ('ledger','binding','grant') else (producer if i>=9 else profile)/f'{n}.npy'
        normalize(wire/n,dst)
    for n in ('config.npy','application_config.npy'):np.save(profile/n,np.load(wire/n))
    np.save(profile/'calls/config.npy',np.array([1,18,8,2,51],np.int64))
    np.save(producer/'config.npy',np.array([3,2,18,51,64],np.int64))
    actor=json.loads((a.step/'actor_v2.json').read_text())
    ordinary=OrdinaryEncoder(SimpleNamespace(tok=Tokenizer.from_file(str(a.package/'tokenizer.json'))))
    encode=lambda t:ordinary.encode(t,add_special_tokens=False).ids
    listing='Signed numeric v3: calc(a,b,op) add/mul, integer operands 0..31; sort(a,b,c?,d?,e?) ascending, 2..5 integers 0..999, contiguous optional fields and at most eleven result digit/comma tokens. CALL JSON has tool and arguments fields. Replies are protected ordinary text.'
    descriptor=encode(listing)
    export_control(profile/'actors',Config(actors=2,inbox=2,context=1024,work=2048,calls=8,quantum=128,turns=1024),actor['v0'],byte_ids,
        descriptor_tokens=descriptor,descriptor_pages=((0,len(descriptor)),),provider_capable=True,
        namespace_actors=actor['actors'],namespace_counts=actor['count_values'])
    np.save(case/'nonce.npy',np.array([32,42,53,64],np.int64));np.save(case/'prompt.npy',np.array([0,*encode('Use remote calc.')],np.int64))
    rows=[]
    for j,(x,y,op,result) in enumerate([(12,31,'mul','372'),(1,9,'add','10')]):
        obj=dict(tool='calc',arguments=dict(a=x,b=y,op=op))
        ids=[actor['v0']+1,*encode(json.dumps(obj,separators=(',',':'))),actor['v0']+9]
        np.save(case/f'call{j}.npy',np.array(ids,np.int64));rows.append(dict(object=obj,expected=result,tokens=ids))
    np.save(case/'continue.npy',np.array(encode('.'),np.int64))
    (case/'expected.json').write_text(json.dumps(rows,indent=2)+'\n')
    (profile/'deployment_v3.json').write_text(json.dumps(dict(version=3,request_body_limit=256,reply_body_limit=64,transport_byte_budget=512,service_capabilities=[1,5],advertised_tools=['calc','sort'],sort_arguments=['a','b','c','d','e'],sort_min_items=2,sort_max_items=5,contiguous_optional=True,max_reply_tokens=11,scope='combined signed local service; no separated-discovery claim'),indent=2)+'\n')
    pins={str(p.relative_to(profile)):file_hash(p) for p in sorted(profile.rglob('*.npy'))}
    (out/'provider_pins.json').write_text(json.dumps(pins,indent=2)+'\n')
    print(json.dumps(dict(out=str(out),graphs=len(pins),call_lengths=[len(r['tokens']) for r in rows])))
if __name__=='__main__':main()
