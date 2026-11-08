"""Process/metadata glue for complete TRAIN-source K0 conversion.

Run mode compiles and hashes full sources: explicit CPU lease required. Native
Tern emits all training arrays; Python is metadata and independent reference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def run(a):
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_GC_MAX_MB':'64','TERN_PATH':str(ROOT/'examples')}
    script=str(Path(__file__).resolve());telemetry=[]
    def process(command,log,timeout=90):
        start=time.monotonic()
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=timeout)
        (a.out/log).write_text(result.stdout+result.stderr)
        telemetry.append(dict(log=log,seconds=time.monotonic()-start,returncode=result.returncode))
        (a.out/'phases.json').write_text(json.dumps(telemetry,indent=2)+'\n')
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    process([sys.executable,script,'stage',str(a.skills),str(a.assistant),str(a.profile),str(a.decoder),str(a.out/'stage')],'stage.log')
    process([sys.executable,'-m','tern.compiler',str(ROOT/'examples/build_ordinary_k0.tern'),'-o',str(a.out/'writer')],'compile.log',15)
    collection=json.loads((a.out/'stage/collection.json').read_text())
    data=a.out/'buckets';data.mkdir()
    for i,entry in enumerate(collection['shards']):
        process([str(a.out/'writer'),str(a.out/'stage'/entry['stage']),str(data/entry['path']),entry['plan_sha256']],entry['id']+'.log',15)
        if (i+1)%25==0:print(json.dumps(dict(native_shards_completed=i+1,total=len(collection['shards']))),flush=True)
    process([sys.executable,script,'audit',str(a.out/'stage'),str(data),sha(a.out/'stage/collection.json'),str(a.out/'receipt.json')],'audit.log')
    evidence=json.loads((a.out/'receipt.json').read_text())
    index=dict(version=1,kind='complete-ordinary-k0-training-source',receipt_sha256=sha(a.out/'receipt.json'),
        collection_sha256=sha(a.out/'stage/collection.json'),buckets=[{**b,'path':'buckets/'+b['path']} for b in evidence['buckets']],
        producer_binary_sha256=sha(a.out/'writer'),process_source_sha256=sha(Path(__file__)),
        source_window_inventory=evidence['source_window_inventory'],full_source_inventory=True,trusted_admission=False,
        model_loaded=False,gpu_executed=False,learner_inventory='separately bound by later job; fixed4e dataset capture is not the learner',
        reserved_actor_buckets=16)
    (a.out/'index.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n')
    (a.out/'CONTENT.sha256').write_text(sha(a.out/'index.json')+'\n')
    print(json.dumps(dict(index_sha256=sha(a.out/'index.json'),buckets=len(index['buckets']),
                         selected_windows=evidence['selected_windows'],source_documents=evidence['source_documents'],trusted_admission=False)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for name in ('stage','run'):
        s=sub.add_parser(name)
        for field in ('skills','assistant','profile','decoder','out'):s.add_argument(field,type=Path)
    s=sub.add_parser('audit')
    for field in ('stage','data'):s.add_argument(field,type=Path)
    s.add_argument('collection_sha256');s.add_argument('receipt',type=Path)
    a=p.parse_args()
    if a.mode=='run':run(a);return
    from tfs import ordinary_k0 as R
    from tfs import ordinary_k0_complete as C
    if a.mode=='stage':
        pin=C.stage(a.skills,a.assistant,R.read(a.profile),R.read(a.decoder),a.out)
        print(json.dumps(dict(collection_sha256=pin,scope='metadata-only')),flush=True);return
    if a.receipt.exists():raise FileExistsError(a.receipt)
    evidence=C.audit_collection(a.stage,a.data,expected_collection_sha256=a.collection_sha256,
                               witness_path=a.receipt.with_suffix('.windows.jsonl'))
    a.receipt.write_text(json.dumps(evidence,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(receipt_sha256=sha(a.receipt),buckets=len(evidence['buckets']),
                         selected_windows=evidence['selected_windows'],trusted_admission=False)),flush=True)


if __name__=='__main__':main()
