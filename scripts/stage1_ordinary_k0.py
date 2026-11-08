"""Metadata/process glue and independent audit for the native ordinary writer.

Stage is metadata-only. Audit hashes full original source files and needs a
resource lease; selected-audit is a diagnostic without full-source authority.
This script never loads model arrays or authorizes an external job.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tfs.ordinary_k0 import audit, coverage, prepare, read, sha, validate_parent_source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    s=sub.add_parser('stage')
    s.add_argument('recipe',choices=['native-skill-v1','assistant-replay-v1'])
    s.add_argument('source');s.add_argument('profile');s.add_argument('decoder');s.add_argument('out')
    s.add_argument('--N',type=int,choices=[64,128,256,512],required=True)
    s.add_argument('--records',type=int,default=1);s.add_argument('--documents',type=int,default=64)
    for mode in ('audit','selected-audit'):
        a=sub.add_parser(mode)
        a.add_argument('stage');a.add_argument('bucket');a.add_argument('plan_sha256');a.add_argument('source_sha256');a.add_argument('receipt')
    a=p.parse_args()
    if a.mode=='stage':
        pin=prepare(a.recipe,a.source,read(a.profile),read(a.decoder),a.out,n=a.N,records=a.records,documents=a.documents)
        print(json.dumps(dict(plan_sha256=pin,mode='metadata-only-no-source-token-scan',source_authority=False)),flush=True)
        return
    dest=Path(a.receipt)
    if dest.exists():raise FileExistsError(dest)
    plan=read(Path(a.stage)/'plan.json')
    # Verify explicit caller pins BEFORE potentially hashing the source inventory.
    if sha(Path(a.stage)/'plan.json')!=a.plan_sha256 or plan['source']['manifest_sha256']!=a.source_sha256:
        raise ValueError('external plan/source pin differs')
    parent=None
    if a.mode=='audit':parent=validate_parent_source(plan)
    receipt=audit(a.stage,a.bucket,expected_plan_sha256=a.plan_sha256,expected_source_sha256=a.source_sha256,
                  full_source_inventory=a.mode=='audit')
    receipt['parent_source_validation']=parent
    if parent is not None:receipt['coverage']=coverage(plan,receipt,parent)
    receipt['execution_scope']='selected-document-only-diagnostic' if parent is None else 'source-inventory-and-window-reference'
    receipt['process_glue_sha256']=sha(Path(__file__))
    dest.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(receipt_sha256=sha(dest),windows=receipt['windows'],trusted_admission=False,scope=receipt['execution_scope'])),flush=True)


if __name__=='__main__':main()
