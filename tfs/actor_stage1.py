"""Offline ABI3 actor control/reply artifacts; no serving policy or scheduler."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from .actor_artifact import normalize

ERROR_NAMES={-1:'error',1:'actor_binding',2:'actor_limit',3:'call_budget',4:'not_a_child',5:'context_budget',
             6:'cache_binding',8:'unsupported_action',101:'reserved',102:'unexpected',103:'nested',104:'empty',
             105:'field_limit',110:'unsupported_latent',111:'latent_budget',112:'no_committed_token_or_stale_numeric_binding',
             113:'actor_binding',114:'work_budget',120:'unknown_tool',121:'arguments',122:'disabled_capability',
             123:'not_exact',124:'operand_range'}

def export_control(directory,cfg,actor_lo,byte_ids,descriptor_tokens=(),descriptor_pages=((0,0),),*,
                   max_field=64,max_reply=128,result_capacity=64):
    """Compile versioned control plus immutable discovery/error token tables.

    Advertising/serving is explicitly disabled until the caller binds and proves
    its controller/parser/ledger/Session2/numeric profile together.
    """
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()):raise ValueError('Stage1 actor artifact directory must be fresh')
    directory.mkdir(parents=True,exist_ok=True)
    byte_ids=np.asarray(byte_ids,np.int64)
    tokens=list(map(int,descriptor_tokens));pages=[tuple(map(int,p)) for p in descriptor_pages]
    if byte_ids.shape!=(256,) or len(set(map(int,byte_ids)))!=256 or np.any(byte_ids<0):raise ValueError('exact original byte IDs required')
    if not pages or any(s<0 or n<0 or s+n>len(tokens) or n+3>max_reply for s,n in pages):raise ValueError('descriptor page bound differs')
    if not 1<=max_field<=cfg.context or result_capacity<17:raise ValueError('actor field/result bounds differ')
    errors=[]
    for code,name in ERROR_NAMES.items():
        body=[int(byte_ids[b]) for b in name.encode('ascii')]
        if len(body)+2>max_reply:raise ValueError('named error exceeds reply capacity')
        errors.append((code,len(tokens),len(body)));tokens.extend(body)
    np.save(directory/'table.npy',np.array(tokens,np.int64))
    np.save(directory/'pages.npy',np.array(pages,np.int64))
    config={key:int(getattr(cfg,key)) for key in ('actors','inbox','depth','context','work','calls','quantum','turns')}
    cfg_text=', '.join(f'{k}:{v}' for k,v in config.items())
    starts=[s for s,n in pages];lengths=[n for s,n in pages]
    source=directory/'compile.tern'
    source.write_text('import actor_system as S\nimport actor_reply as R\nimport actor_bootstrap as B\n'+
        'from actor_control import Config\nlet a=args()\n'+f'let c=Config {{ {cfg_text} }}\n'+
        f'S.export(S.build_stage1(c,{int(actor_lo)},{max_field},{len(pages)}),a[0]+"/system_src")\n'+
        f'R.export(R.build_stage1_named(c,{int(actor_lo)},{starts},{lengths},{max_reply},{cfg.actors*result_capacity},{errors}),a[0]+"/reply_src")\n'+
        'B.export(B.build(c,0),a[0]+"/bootstrap_src")\n')
    for name in ('system','reply','bootstrap'):(directory/(name+'_src')).mkdir()
    proc=subprocess.run([sys.executable,'-m','tern',str(source.resolve()),str(directory.resolve())],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=120)
    if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
    for name in ('system','reply','bootstrap'):normalize(directory/(name+'_src'),directory/(name+'.npy'))
    n=cfg.size+7*cfg.actors
    profile=dict(version=3,kind='actor-native-stage1-control',advertised=False,runtime_bound=False,
        actor_token_namespace='inherited native-v2; no vocabulary growth',actor_lo=int(actor_lo),config=config,
        state_cells=n,input_tail=['event','actor','arg0','arg1','forced_if_model_token_or_application_error_if_result','current_actor_enable','exact_calls_before','common_bound','latent_refusal_code'],
        output_suffix_offset=n+11,output_suffix=['SUBJECT','pre_parser_kind','common_start','common_body','common_complete',
                                               'field0_span','field0_length','field1_span','field1_length','fields'],
        result_capacity=result_capacity,result_space=4,result_pointer_bias=cfg.actors*cfg.context,
        result_owner='source pointer must remain inside selected actor result bank; append/context bound precedes copy',
        errors={str(code):name for code,name in ERROR_NAMES.items()},error_codec='named ordinary-byte tokens from immutable table; legacy v2 count-bits unchanged',
        refusal='only refused idle THINK may commit raw THINK plus opaque error, spending work/context; successful THINK is intercepted before this token graph',
        common='full JSON frontend/adapters/result/provider binding is separate; NAME/ARGS spans are retained but adapter pending',
        accounting='exact logical ledger owns count; controller count is bounded mirror; common suspension mirrors one attempt',
        files={str(f.relative_to(directory)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(directory.rglob('*')) if f.is_file()})
    profile['sha256']=hashlib.sha256(json.dumps(profile,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (directory/'actor_stage1.json').write_text(json.dumps(profile,indent=2)+'\n')
    return profile
