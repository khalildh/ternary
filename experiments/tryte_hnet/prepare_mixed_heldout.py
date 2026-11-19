"""Add byte/frontend inputs to a separately pinned prompt-only evaluation set.

The original four legacy arrays, cases and manifest remain byte-identical in the
new directory. Gold assistant actions are never loaded or added to model input.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from prepare_mixed import sha

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('manifest_sha256')
    p.add_argument('annotations',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();a.data=a.data.resolve();a.annotations=a.annotations.resolve();a.out=a.out.resolve()
    if sha(a.data/'manifest.json')!=a.manifest_sha256:raise ValueError('heldout manifest differs')
    source=json.loads((a.data/'manifest.json').read_text())
    for name,digest in source['data_hashes'].items():
        if sha(a.data/name)!=digest:raise ValueError('heldout source differs: '+name)
    if sha(a.data/'cases.json')!=source['cases_sha256']:raise ValueError('heldout gold metadata differs')
    ids=np.load(a.data/'legacy_ids.npy');mask=np.load(a.data/'legacy_mask.npy');docs=np.load(a.data/'documents.npy')
    roles=np.zeros(len(ids),np.int8);modes=np.ones(len(ids),np.int8);ends=[]
    for doc in docs:
        first,end=map(int,doc[:2]);prompt=end-1
        assert ids[first]==0 and ids[first+1]==2 and ids[prompt-2]==4 and ids[prompt-1]==3 and ids[prompt]==4
        assert np.all(mask[first:prompt]==0) and mask[prompt]==1
        roles[first+1:prompt]=3;modes[first+2:prompt-2]=0;ends.append(prompt)
    a.annotations.mkdir(parents=True,exist_ok=False)
    for name,x in [('role',roles),('mode',modes),('prompt_end',np.array(ends,np.int64))]:np.save(a.annotations/(name+'.npy'),x)
    step=Path(source['source_checkpoint'])
    annotation=dict(step=str(step),input_sha256=source['data_hashes'],
        package_sha256={name:sha(step/name) for name in ['tools.json','tokenizer.json']},
        output_sha256={path.name:sha(path) for path in a.annotations.glob('*.npy')},
        source_manifest_sha256=a.manifest_sha256,
        contract='BOS0 USER2 opaque payload END4 ASSISTANT3; exactly one END4 sentinel, never prefilled; no assistant/tool gold supplied')
    (a.annotations/'manifest.json').write_text(json.dumps(annotation,indent=2)+'\n')
    command=[sys.executable,str(ROOT/'experiments/tryte_hnet/prepare_mixed.py'),str(a.data),str(a.annotations),
             sha(a.annotations/'manifest.json'),str(a.out)]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=120,
                          env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'})
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    mixed=json.loads((a.out/'manifest.json').read_text())
    shutil.move(a.out/'documents.npy',a.out/'mixed_documents.npy')
    for name in [*source['data_hashes'],'cases.json','manifest.json']:
        shutil.copyfile(a.data/name,a.out/name)
    mixed['output_sha256']={path.name:sha(path) for path in sorted(a.out.glob('*.npy'))}
    mixed['original_heldout_manifest_sha256']=a.manifest_sha256
    mixed['documents_contract']='original legacy documents retained; converted byte intervals in mixed_documents.npy'
    (a.out/'mixed_manifest.json').write_text(json.dumps(mixed,indent=2)+'\n')
    for name,digest in source['data_hashes'].items():assert sha(a.out/name)==digest
    assert sha(a.out/'manifest.json')==a.manifest_sha256
    print(json.dumps(dict(out=str(a.out),cases=len(docs),byte_frontend=mixed['verification'],
                         original_manifest_preserved=True,mixed_manifest_sha256=sha(a.out/'mixed_manifest.json')),indent=2))


if __name__=='__main__':main()
