"""Audit-only immutable reuse after a source-hash-domain fix.

No compiler/native producer/model/GPU executes. Python hardlinks existing files
(Tern has no hardlink builtin), orchestrates an independent audit, and seals a
fresh index only after full source/output checks. Admission remains separate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def inventory(root):
    rows=[]
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('producer tree symlink')
        if p.is_file():rows.append(dict(path=str(p.relative_to(root)),size=p.stat().st_size,sha256=sha(p)))
    return rows


def link_tree(source,dest):
    dest.mkdir()
    for p in sorted(source.rglob('*')):
        target=dest/p.relative_to(source)
        if p.is_symlink():raise ValueError('producer tree symlink')
        if p.is_dir():target.mkdir()
        elif p.is_file():os.link(p,target)
        else:raise ValueError('producer tree contains nonregular file')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path);p.add_argument('out',type=Path)
    p.add_argument('collection_pin');p.add_argument('binary_pin');p.add_argument('producer_source_pin')
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if sha(a.original/'stage/collection.json')!=a.collection_pin or sha(a.original/'writer')!=a.binary_pin:
        raise ValueError('independently expected original collection/binary differs')
    if sha(ROOT/'examples/build_ordinary_k0.tern')!=a.producer_source_pin:raise ValueError('producer source changed')
    spec=json.loads((a.original/'stage/collection.json').read_text())
    phases=json.loads((a.original/'phases.json').read_text())
    successful={row['log'] for row in phases if row['returncode']==0}
    required={'stage.log','compile.log',*(entry['id']+'.log' for entry in spec['shards'])}
    if not required<=successful:raise ValueError('original native completion trace incomplete')
    before=inventory(a.original)
    a.out.mkdir(parents=True)
    for name in ('stage','buckets'):link_tree(a.original/name,a.out/name)
    os.link(a.original/'writer',a.out/'writer')
    (a.out/'producer_inventory.json').write_text(json.dumps(before,sort_keys=True,indent=2)+'\n')
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'}
    result=subprocess.run([sys.executable,str(ROOT/'scripts/stage1_k0_complete.py'),'audit',str(a.out/'stage'),
        str(a.out/'buckets'),a.collection_pin,str(a.out/'receipt.json')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=100)
    (a.out/'audit.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    receipt=json.loads((a.out/'receipt.json').read_text());groups=receipt['families'].values()
    source_policy=sum(g['source_policy_targets'] for g in groups)
    unique_policy=sum(g['unique_policy_targets_covered'] for g in groups)
    uncovered=sum(g['uncovered_policy_targets'] for g in groups)
    if (source_policy,unique_policy,uncovered,receipt['source_documents'])!=(1744800,1744800,0,4552):
        raise ValueError('frozen source policy/document totals differ')
    if inventory(a.original)!=before:raise ValueError('original producer outputs changed during audit')
    index=dict(version=1,kind='complete-ordinary-k0-training-source',receipt_sha256=sha(a.out/'receipt.json'),
        collection_sha256=a.collection_pin,buckets=[{**b,'path':'buckets/'+b['path']} for b in receipt['buckets']],
        producer_source_sha256=a.producer_source_pin,producer_binary_sha256=a.binary_pin,
        producer_origin_commit='1f43274',producer_inventory_sha256=sha(a.out/'producer_inventory.json'),
        audit_source_sha256=sha(Path(__file__)),source_window_inventory=receipt['source_window_inventory'],
        full_source_inventory=True,trusted_admission=False,model_loaded=False,gpu_executed=False,
        native_regenerated=False,original_outputs_unchanged=True,array_reuse='immutable hardlinks',reserved_actor_buckets=16,
        unique_source_policy_targets=unique_policy,uncovered_policy_targets=uncovered,
        learner_inventory='separately bound by later job; fixed4e dataset capture is not the learner')
    (a.out/'index.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n')
    (a.out/'CONTENT.sha256').write_text(sha(a.out/'index.json')+'\n')
    print(json.dumps(dict(index_sha256=sha(a.out/'index.json'),buckets=len(index['buckets']),source_documents=4552,
        unique_policy_targets=unique_policy,uncovered_policy_targets=uncovered,selected_windows=receipt['selected_windows'],
        trusted_admission=False)),flush=True)


if __name__=='__main__':main()
