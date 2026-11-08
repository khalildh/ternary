"""Fresh token-native version of the commonFS component proof; CPU staging."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from ternary.paths import BUILD,ROOT
from tern.compiler import build
from tfs.actor_artifact import normalize

p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/actor_common_fs_tokens_v1'
if (p/'verified.json').exists():raise RuntimeError('preserve certified token-native evidence; choose a fresh directory')
subprocess.run([sys.executable,str(ROOT/'scripts/research_actors/stage_common_fs.py'),str(p)],cwd=ROOT,check=True)
meta=json.loads((p/'staging.json').read_text());codec=Path(meta['profile'])/'codec'
embedding=json.loads((codec/'token_bytes.json').read_text())
tokenizer_file=BUILD/'stage1/unified/prepared/step_00224/tokenizer.json'
assert hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()==embedding['tokenizer_sha256']
tok=Tokenizer.from_file(str(tokenizer_file))
for i,(name,args) in enumerate(meta['fixtures']):
    raw=json.dumps(dict(tool='fs.'+name,arguments=args),ensure_ascii=False).encode()
    np.save(p/f'case_{i}.bytes.npy',np.frombuffer(raw,np.uint8).astype(np.int64))
    np.save(p/f'case_{i}.tokens.npy',np.array(tok.encode(raw.decode(),add_special_tokens=False).ids,np.int64))
source=p/'piece_export.tern';source.write_text('import actor_common_piece as P\n'+
    f'P.export(P.build({embedding["tokens"]},{embedding["bytes"]},{embedding["max_piece_bytes"]},8192),args()[0])\n')
(p/'piece_src').mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','tern',str(source),str(p/'piece_src')],cwd=ROOT,
               env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},check=True)
normalize(p/'piece_src',p/'piece.npy')
os.environ['TERN_PATH']=str(ROOT/'examples')
source=ROOT/'examples/actor_common_fs_tokens_probe.tern'
build(source.read_text(),p/'actor_common_fs_probe',source)
meta['ingress']=dict(version=1,kind='device ByteLevel token pieces; compiled span/outer/raw bounds',max_raw_bytes=8192,
                     codec=str(codec),tokenizer=str(tokenizer_file),embedding=embedding)
meta['files']={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.rglob('*'))
               if f.is_file() and f.name!='staging.json' and (f.suffix in ('.npy','.json','.tern') or f.name=='actor_common_fs_probe')}
(p/'staging.json').write_text(json.dumps(meta,indent=2)+'\n')
print(p)
