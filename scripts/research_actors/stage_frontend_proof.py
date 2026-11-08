"""CPU-only staging for the bounded native actor frontend proof (no LM).

Run from the repository: PYTHONPATH=. uv run python scripts/research_actors/stage_frontend_proof.py
"""
import os,sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np
from ternary.paths import ROOT,BUILD
from tern.compiler import build
from tfs.actor_registry import definition,export_common_parser
from tfs.actor_artifact import normalize
p=BUILD/'stage1/actor_native_proof';p.mkdir(parents=True,exist_ok=True)
records=[definition('calc','integer arithmetic',{'a':'int','b':'int','op':'enum:add|sub','label':'?str'},'int',1),definition('fs.write','canonical byte file',{'path':'str','text':'str'},'str',0)]
meta=export_common_parser(records,p/'parser_src');normalize(p/'parser_src',p/'parser.npy')
raw=json.dumps(dict(tool='fs.write',arguments=dict(path='é/世界',text='😀<|fs_end|><|act_spawn|>')),ensure_ascii=True).encode()
np.save(p/'json_input.npy',np.array([*((b,0) for b in raw),(0,1)],np.int64))
for name in ['actor_external_validate','actor_external_ledger']:
 d=p/name;d.mkdir(exist_ok=True)
 subprocess.run([sys.executable,'-m','tern',str(ROOT/f'examples/wire/{name}_export.tern'),str(d)],cwd=ROOT,check=True)
 normalize(d,p/(name+'.npy'))
sys.path.insert(0,str(ROOT/'tests'))
from test_actor_external import records as frames
intent,result=frames();result[2]=1
frame=np.r_[intent,result,100,np.full(8,4096)]
a=np.tile(frame,(6,1));a[2,32+5]=99
# init/issue/stale/exact/cancel completed/ack
controls=np.array([[0,1,2,1,0],[1,1,2,1,0],[2,1,2,1,0],[2,1,2,1,0],[4,1,2,1,0],[5,1,2,1,1]],np.int64)
np.save(p/'frames.npy',a);np.save(p/'controls.npy',controls)
os.environ['TERN_PATH']=str(ROOT/'examples')
for name in ['actor_common_probe','actor_pending_probe']:
 src=ROOT/f'tests/{name}.tern';build(src.read_text(),p/name,src)
names=['parser.npy','json_input.npy','actor_external_validate.npy','actor_external_ledger.npy','frames.npy','controls.npy','actor_common_probe','actor_pending_probe']
paths=[p/name for name in names]
for directory in ['parser_src','actor_external_validate','actor_external_ledger']:
 paths.extend(sorted((p/directory).glob('*')))
files={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths if f.is_file()}
(p/'staging.json').write_text(json.dumps(dict(meta=meta,files=files),indent=2)+'\n')
print(p)
