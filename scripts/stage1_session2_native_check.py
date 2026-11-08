"""Bounded actual full-model GPU Session2 caller proof under a shared lease."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from tfs.native import file_sha256
from tfs.session2 import verify_bundle
from stage1_fs_native_check import free_percent,stop_group
from stage1_session2_conformance import check


def run(step,bundle,calls,conformance,binary,*,calls_identity,seconds=120):
    step,bundle,calls,directory,binary=map(Path,(step,bundle,calls,conformance,binary))
    oracle=json.loads((directory/'manifest.json').read_text())
    verify_bundle(bundle,oracle['bundle_manifest_sha256'])
    call_identity=calls_identity
    call_manifest=verify_bundle(calls,call_identity)
    if call_manifest['session2_manifest_sha256']!=oracle['bundle_manifest_sha256'] or call_manifest['max_calls']!=4:
        raise ValueError('call ledger/profile/budget differs from sealed conformance')
    for filename,key in [('tape.npy','tape_sha256'),('expected.npy','expected_sha256'),('expected_records.npy','expected_records_sha256')]:
        if file_sha256(directory/filename)!=oracle[key]:raise ValueError('conformance identity differs: '+filename)
    minimum=free_percent()
    if minimum<=25:raise RuntimeError('25% system memory floor before full-model launch')
    actual=directory/'actual.npy'
    if actual.exists() or (directory/'lease.json').exists():
        raise ValueError('native proof requires fresh output files; preserve previous attempts')
    command=[str(binary.resolve()),str(step.resolve()),str(bundle.resolve()),str(calls.resolve()),
             str((directory/'tape.npy').resolve()),str(actual.resolve())]
    started=time.monotonic();peak=0;reason=None
    with (directory/'native.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1'})
        try:
            while process.poll() is None:
                minimum=min(minimum,free_percent())
                ps=subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True,timeout=3)
                rss=sum(int(row.split()[1])*1024 for row in ps.stdout.splitlines()
                        if len(row.split())==2 and int(row.split()[0])==process.pid)
                peak=max(peak,rss)
                if time.monotonic()-started>seconds:reason='full-model processgroup deadline'
                if minimum<=25:reason='25% system memory floor'
                if rss>6*1024**3:reason='6GiB processgroup RSS ceiling'
                if reason:
                    stop_group(process)
                    break
                time.sleep(.2)
            code=process.wait()
        finally:stop_group(process)
    result=dict(returncode=code,stop_reason=reason,seconds=time.monotonic()-started,
                min_free_percent=minimum,peak_group_rss_bytes=peak,command=command,
                backend='actual D768/L12 model + native integer Tern/Metal; no CPU fallback',
                scope=oracle['scope'],bundle_manifest_sha256=oracle['bundle_manifest_sha256'],
                calls_manifest_sha256=call_identity,conformance_manifest_sha256=file_sha256(directory/'manifest.json'),
                binary_sha256=file_sha256(binary),source_cfg_sha256=file_sha256(step/'cfg.npy'))
    (directory/'lease.json').write_text(json.dumps(result,indent=2)+'\n')
    if code or reason:raise RuntimeError(json.dumps(result))
    if 'gpu: kernel' not in (directory/'native.log').read_text():raise RuntimeError('native Metal evidence absent')
    if (directory/'actual.npy.progress').read_text()!=str(oracle['positions']):raise RuntimeError('incomplete progress checkpoint')
    result['parity']=check(directory,actual)
    result['status']='passed'
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('step','bundle','calls','conformance','binary'):parser.add_argument(name)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--calls-identity',required=True)
    a=parser.parse_args()
    print(json.dumps(run(a.step,a.bundle,a.calls,a.conformance,a.binary,calls_identity=a.calls_identity,seconds=a.seconds),indent=2))


if __name__=='__main__':main()
