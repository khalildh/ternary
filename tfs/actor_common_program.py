"""Offline preparation for the unpromoted FS64/calculator common program.

Python reads existing artifact/tokenizer exporters and spawns Tern compilation.
Production parsing, conversion, routing, accounting and publication are Tern
graphs; this module is never imported by the native execution entry.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from ternary.paths import ROOT
from .actor_artifact import normalize
from .actor_common_profile import definitions,public_listing
from .actor_ref import Config
from .actor_registry import export_common_parser
from .actor_stage1 import export_control
from .native import file_sha256
from .session2 import verify_bundle
from .skill_retirement import verify_calls,verify_extension
from . import tools


def _normalize(source, output, expected):
    """Refuse stale graph ABIs before packaging them for the native assembly."""
    source = Path(source)
    actual = tuple(len(np.load(source / (name + '.npy'), mmap_mode='r'))
                   for name in ('input_w', 'output_w'))
    if actual != expected:
        raise ValueError(f'{source.name} wire ABI {actual} differs from {expected}')
    return normalize(source, output)


def prepare(bundle,bundle_sha,calls,calls_sha,retirement,retirement_sha,out,*,
            context=2048,result_capacity=1024,microsteps=2048,arena_bytes=4096,max_raw_bytes=8192):
    """Heavy CPU staging: full source hashes and fresh control graph exports.

    Caller must hold the shared preparation lease. No LM weights are loaded,
    merged, grown or copied, and no live provider or public profile is enabled.
    """
    bundle,calls,retirement,out=map(Path,(bundle,calls,retirement,out))
    if out.exists():raise ValueError('common program requires a fresh versioned directory')
    if any(source.resolve() in out.resolve().parents for source in (bundle,calls,retirement)):
        raise ValueError('common program output must be outside sealed source assets')
    base=verify_bundle(bundle,bundle_sha)
    callmeta=verify_calls(calls,calls_sha,bundle_sha)
    ret=verify_extension(retirement,retirement_sha,bundle_sha,calls_sha)
    if [i for i,value in enumerate(base['available']) if value]!=[0,1,2,3,4,5,6,11,12,14]:
        raise ValueError('initial common program preserves the sealed native10 allowlist')
    if ret['enabled']!=callmeta['enabled'] or not all(callmeta['enabled'][i]==1 for i in (0,1)):
        raise ValueError('FS64/calculator backend is not actually enabled')
    if not 128<=context<=8192 or not 32<=result_capacity<context-2 or not 1<=microsteps<=4096:
        raise ValueError('common context/result/microstep bounds differ')
    step=Path(base['source_checkpoint'])
    actor=json.loads((step/'actor_v2.json').read_text())
    metadata=json.loads((step/'tools.json').read_text())
    fsmeta=json.loads((bundle/'canonical_fs/manifest.json').read_text())
    if fsmeta['vocabulary']!=base['vocabulary'] or fsmeta['payload_bytes']!=512 or fsmeta['path_bytes']!=64:
        raise ValueError('common program requires the pinned FS64/512-byte profile')
    byte_ids=np.load(bundle/'canonical_fs/codec/byte_token_ids.npy')
    spans=np.load(bundle/'canonical_fs/codec/token_piece_offsets.npy',mmap_mode='r')
    byte_values=np.load(bundle/'canonical_fs/codec/token_piece_bytes.npy',mmap_mode='r')
    if len(spans)!=base['vocabulary']:raise ValueError('common tokenizer vocabulary differs')
    calcrow=next(row for row in metadata['tools'] if row['kind']=='calc')
    calc=tools.CalcTool(calcrow['lo'],base['vocabulary'],digits=calcrow.get('digits'),minus=calcrow.get('minus')).lay
    actors,ncap,count=callmeta['actors'],len(base['available']),callmeta['max_calls']
    if actors!=actor['actors']:raise ValueError('common actor namespace cannot be silently narrowed')
    cfg=Config(actors=actors,inbox=actor['inbox'],context=context,work=4096,calls=count,quantum=8)
    records=definitions();out.mkdir(parents=True)
    parser=export_common_parser(records,out/'wire/parser',max_args=8,arena_bytes=arena_bytes)
    _normalize(out/'wire/parser',out/'parser.npy',(parser['state_size']+2,parser['state_size']+12))
    symbols=parser['symbols'];keys=[symbols.index(name) for name in ('path','text','a','b','op')]
    operations=[symbols.index(name) for name in ('add','sub','mul','div')]
    calc_ids=[*map(int,calc.digits),int(calc.minus),int(calc.DONE),int(calc.ERR)]
    sources={
        'piece':f'import actor_common_piece as A\nA.export(A.build({base["vocabulary"]},{len(byte_values)},{int(spans[:,1].max())},{max_raw_bytes}),args()[0])\n',
        'adapter':f'import actor_common_adapter as A\nA.export(A.build({keys},{operations},{fsmeta["token_lo"]},{calcrow["lo"]},{arena_bytes},512),args()[0])\n',
        'ticket':f'import actor_common_ticket as A\nA.export(A.build({actors},{ncap},{count},{microsteps},{context},{result_capacity}),args()[0])\n',
        'dispatch':f'import actor_common_dispatch as A\nA.export(A.build({actors},{ncap},{count},{arena_bytes},{base["vocabulary"]},[0,1]),args()[0])\n',
        'results':f'import actor_common_result as A\nA.export(A.build({fsmeta["token_lo"]},{calc_ids},{list(map(int,byte_ids))},{actor["v0"]},{result_capacity},{actors},{count},{context}),args()[0])\n',
    }
    helpers={'ingress':('ingress',str(actors)),'preview':('preview',''),'admission':('admission',str(ncap)),
             'scope':('scope',''),'adapter_input':('adapter',''),'accepted':('accepted',''),'result_open':('result_open',''),
             'after':('after_dispatch',''),'finish':('finish_ticket',''),'retirement':('retirement',str(ncap)),
             'ack':('acknowledgement',str(ncap)),'publication':('publication',f'{actors},{cfg.inbox},{count},{context},{result_capacity}')}
    ledger=3+6*count
    actor_state=8+actors*(15+3*cfg.inbox)+7*actors
    shapes=dict(piece=(6,4),adapter=(93,47),ticket=(ledger+24,33),dispatch=(36,12+2*ncap),results=(33,70),
                ingress=(23,6),preview=(56,58),admission=(68+ncap,12),scope=(17,12),adapter_input=(69,58),
                accepted=(20,6),result_open=(11,13),after=(50,15),finish=(82,9),retirement=(14,ncap),
                ack=(5+ncap,1),publication=(actor_state+25+ledger,6))
    for name,(function,args) in helpers.items():
        sources[name]=f'import actor_common_bind as A\nA.export(A.{function}({args}),args()[0])\n'
    env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples/wire')}
    for name,text in sources.items():
        directory=out/'wire'/name;directory.mkdir(parents=True)
        source=directory/'compile.tern';source.write_text(text)
        proc=subprocess.run([sys.executable,'-m','tern',str(source),str(directory)],cwd=ROOT,env=env,
                            capture_output=True,text=True,timeout=45)
        if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
        _normalize(directory,out/(name+'.npy'),shapes[name])
    raw=json.loads((step/'tokenizer.json').read_text());raw['added_tokens']=[]
    ordinary=Tokenizer.from_str(json.dumps(raw))
    listing=json.dumps(public_listing(records),ensure_ascii=False,separators=(',',':'))
    descriptor=ordinary.encode(listing,add_special_tokens=False).ids
    pages=[(i,min(256,len(descriptor)-i)) for i in range(0,len(descriptor),256)]
    if not pages:pages=[(0,0)]
    if len(pages)>=actor['count_values']:raise ValueError('common registry exceeds inherited page-count namespace')
    control=export_control(out/'actors',cfg,actor['v0'],byte_ids,descriptor,pages,
                           max_field=context-1,max_reply=result_capacity+3,result_capacity=result_capacity,
                           namespace_actors=actor['actors'],namespace_counts=actor['count_values'])
    np.save(out/'config.npy',np.array([1,actors,cfg.inbox,ncap,count,context,result_capacity,arena_bytes,
                                     microsteps,base['vocabulary'],actor['v0'],max_raw_bytes],np.int64))
    (out/'definitions.json').write_text(json.dumps(records,indent=2)+'\n')
    (out/'discovery.json').write_text(listing+'\n')
    runtime_sources=['actor_common_program','actor_common_tokens','actor_common','actor_common_session',
                     'actor_common_results','actor_common_fs','skill_session_v2','skill_calls','skill_runtime','skill_retirement_runtime']
    manifest=dict(version=1,kind='experimental-common-full-object-program',advertised=False,model_sampling_bound=False,
        source_bundle=dict(path=str(bundle.resolve()),sha256=bundle_sha),
        source_calls=dict(path=str(calls.resolve()),sha256=calls_sha),
        source_retirement=dict(path=str(retirement.resolve()),sha256=retirement_sha),
        vocabulary=base['vocabulary'],native_available=base['available'],native_components=base['components'],
        common_capabilities=[0,1],definitions=records,parser=parser,
        actor_profile_sha256=file_sha256(out/'actors/actor_stage1.json'),actor_profile_canonical_sha256=control['sha256'],
        scope='candidate component binding; requires native/controller/result conformance before any serving or learned claim',
        framing='one complete JSON object between ACT_CALL/ACT_END; raw ACT_ARGS unsupported; own marker text uses ordinary pieces or JSON escapes',
        result_codec='canonical ordinary byte token IDs, opaque actor reply; FS exact UTF8/no NFC; calc legacy decimal text/not_exact',
        sampling='frozen native10 mask preserved; actor/common availability is not demonstrated by supplied component actions',
        runtime_sources={name+'.tern':file_sha256(ROOT/f'examples/{name}.tern') for name in runtime_sources},
        artifact_abis={name:dict(inputs=shape[0],outputs=shape[1]) for name,shape in shapes.items()},
        artifacts={str(file.relative_to(out)):file_sha256(file) for file in sorted(out.rglob('*')) if file.is_file()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
