"""Guard-owned sequential native component processes; no semantic conversion."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ternary.paths import ROOT
from tfs.native import file_sha256
from tfs.session2 import verify_bundle
from tfs.skill_retirement import verify_calls,verify_extension


def execute(directory, cases):
    p=Path(directory)
    meta=json.loads((p/'staging.json').read_text())
    receipt=p/('execution-'+ '-'.join(cases)+'.json')
    if receipt.exists():raise ValueError('preserve terminal execution; no implicit retry')
    if not cases or len(set(cases))!=len(cases) or any(name not in meta['commands'] for name in cases):
        raise ValueError('exact pinned fixture names required')
    for name,digest in meta['files'].items():
        if file_sha256(p/name)!=digest:raise ValueError('changed staged file: '+name)
    for name,digest in json.loads((p/'source_receipt.json').read_text()).items():
        if file_sha256(ROOT/name)!=digest:raise ValueError('changed source: '+name)
    verify_bundle(meta['bundle'],meta['bundle_sha256'])
    verify_calls(meta['calls'],meta['calls_sha256'],meta['bundle_sha256'])
    verify_extension(meta['retirement'],meta['retirement_sha256'],meta['bundle_sha256'],meta['calls_sha256'])
    rows=[]
    for name in cases:
        # Inherit the supervisor's process group: deadline/RSS/free-memory guard
        # covers these descendants too. No reconnect/retry or detached child.
        command=meta['commands'][name]
        log=p/(name+'.log')
        if log.exists():raise ValueError('preserve prior native output: '+name)
        started=time.monotonic()
        with log.open('w') as output:
            proc=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=os.environ)
        rows.append(dict(case=name,command=command,returncode=proc.returncode,seconds=time.monotonic()-started))
        report=dict(status='runtime-passed-awaiting-independent-certification' if proc.returncode==0 and len(rows)==len(cases) else 'incomplete',
                    staging_sha256=file_sha256(p/'staging.json'),cases=cases,runs=rows)
        receipt.write_text(json.dumps(report,indent=2)+'\n')
        if proc.returncode:raise RuntimeError('native component stopped: '+name)
        if 'gpu: kernel' not in log.read_text():raise RuntimeError('native Metal launch evidence missing')
    return report


if __name__=='__main__':
    print(json.dumps(execute(sys.argv[1],sys.argv[2:]),indent=2))
