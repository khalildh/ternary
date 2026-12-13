"""Fingerprint local inputs without copying or publishing model weights/text."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8*1024**2): h.update(block)
    return h.hexdigest()


def record(out):
    local=Path(json.loads((out/'local_model_b.json').read_text())['path'])
    model={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(local.iterdir())
           if p.is_file() and p.suffix in ('.json','.safetensors')}
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(out.iterdir())
           if p.suffix=='.npy' or p.name in ('data.json','counterfact.json')}
    data=json.loads((out/'data.json').read_text())
    groups=data['groups']; titles={k:{r['title'] for r in g['rows']} for k,g in groups.items()}
    result=dict(model_b=model,inputs=files,dataset=data['dataset'],dataset_revision=data['revision'],
                groups={k:dict(passages=len(g['rows']),articles=len(titles[k]),states=sum(map(len,g['positions']))) for k,g in groups.items()},
                title_intersections={f'{a}/{b}':len(titles[a]&titles[b]) for a in titles for b in titles if a<b})
    (out/'provenance.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    record(p.parse_args().out)
