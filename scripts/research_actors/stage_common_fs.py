"""Offline-only artifacts and supplied-call fixtures for native commonFS proof."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from tern.compiler import build
from ternary.paths import ROOT, BUILD
from tfs.actor_registry import definition, export_common_parser
from tfs.actor_artifact import normalize

p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/actor_common_fs_v1'
if (p/'verified.json').exists():raise RuntimeError('preserve certified evidence; pass a fresh output directory')
p.mkdir(parents=True,exist_ok=True)
profile=BUILD/'stage1/canonical_fs64_v2_retry'
records=[definition('fs.'+name,'canonical exact UTF8 bytes',schema,'str',0,operation=op)
         for op,name,schema in [(0,'write',{'path':'str','text':'str'}),(1,'read',{'path':'str'}),
                                (2,'list',{}),(3,'delete',{'path':'str'})]]
meta=export_common_parser(records,p/'parser_src')
normalize(p/'parser_src',p/'parser.npy')
symbols=meta['symbols'];lo=json.loads((profile/'manifest.json').read_text())['token_lo']
sources={
 'adapter':f'import actor_fs_adapter as A\nA.export(A.build(8,{symbols.index("path")},{symbols.index("text")},{lo},4096),args()[0])\n',
 'calls':'import actor_calls as A\nA.export(A.build(2,18,6,[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]),args()[0])\n',
 'clock':'import actor_backend_clock as A\nA.export(A.build(18),args()[0])\n',
}
env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')}
for name,text in sources.items():
    source=p/(name+'_export.tern');source.write_text(text)
    (p/(name+'_src')).mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(source),str(p/(name+'_src'))],cwd=ROOT,env=env,check=True)
    normalize(p/(name+'_src'),p/(name+'.npy'))
(p/'common_span_src').mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_common_span_export.tern'),
                str(p/'common_span_src'),str(lo),'64'],cwd=ROOT,check=True)
normalize(p/'common_span_src',p/'common_span.npy')
key='é';text='😀<|fs_end|><|act_spawn|><|calc|>'
fixtures=[('write',dict(path=key,text=text)),('read',dict(path=key)),('list',{}),('delete',dict(path=key)),
          ('read',dict(path=key)),('unknown',{}),('read',dict(path=key))]
for i,(name,args) in enumerate(fixtures):
    raw=json.dumps(dict(tool='fs.'+name,arguments=args),ensure_ascii=True).encode()
    np.save(p/f'case_{i}.bytes.npy',np.frombuffer(raw,np.uint8).astype(np.int64))
np.save(p/'index.npy',np.arange(len(fixtures),dtype=np.int64))
os.environ['TERN_PATH']=str(ROOT/'examples')
src=ROOT/'examples/actor_common_fs_probe.tern'
build(src.read_text(),p/'actor_common_fs_probe',src)
files={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.rglob('*'))
       if f.is_file() and (f.suffix in ('.npy','.json','.tern') or f.name=='actor_common_fs_probe')}
manifest=dict(version=1,scope='supplied JSON component conformance; no model/policy',parser=meta,
              profile=str(profile),profile_sha256=hashlib.sha256((profile/'manifest.json').read_bytes()).hexdigest(),
              fixtures=fixtures,files=files)
(p/'staging.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(p)
