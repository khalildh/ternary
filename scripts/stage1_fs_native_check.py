"""Bounded native Metal conformance for an already staged canonical FS64 profile.

Run only under the shared GPU lease. Three independent episodes preserve all
cross-call state within each episode. No model or policy-success claim is made.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from stage1_fs_conformance import build_episodes


def free_percent():
    result=subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True,timeout=3)
    found=re.search(r'free percentage:\s*(\d+)%',result.stdout+result.stderr)
    if not found:
        raise RuntimeError('cannot verify the25% system memory floor')
    return int(found[1])


def stop_group(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()


def native_check(profile,tokenizer,out,binary):
    profile,tokenizer,out,binary=map(Path,(profile,tokenizer,out,binary))
    episodes=build_episodes(profile,tokenizer,out)
    started=time.monotonic()
    records=[]
    for episode in episodes:
        directory=out/f"episode{episode['episode']}"
        initial=free_percent()
        if initial<=25:
            raise RuntimeError('system memory floor before native launch')
        command=[str(binary.resolve()),str(profile.resolve()),str((directory/'tape.npy').resolve()),
                 str((directory/'actual.npy').resolve())]
        with (directory/'native.log').open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                     env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1'})
            phase=time.monotonic();minimum=initial;peak=0;reason=None
            try:
                while process.poll() is None:
                    minimum=min(minimum,free_percent())
                    status=subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True,timeout=3)
                    rss=sum(int(row.split()[1])*1024 for row in status.stdout.splitlines()
                            if len(row.split())==2 and int(row.split()[0])==process.pid)
                    peak=max(peak,rss)
                    if time.monotonic()-phase>45:reason='45s native processgroup deadline'
                    if time.monotonic()-started>150:reason='150s whole native lease deadline'
                    if minimum<=25:reason='25% system memory floor'
                    if rss>800*1024*1024:reason='800MiB processgroup RSS ceiling'
                    if reason:
                        stop_group(process)
                        break
                    time.sleep(.2)
                code=process.wait()
            finally:
                stop_group(process)
        record=dict(episode=episode['episode'],command=command,seconds=time.monotonic()-phase,
                    returncode=code,stop_reason=reason,min_free_percent=minimum,peak_group_rss_bytes=peak)
        records.append(record)
        (out/'lease.json').write_text(json.dumps(records,indent=2)+'\n')
        if code or reason:
            raise RuntimeError(f"episode{episode['episode']} stopped: {record}")
        if 'gpu: kernel' not in (directory/'native.log').read_text():
            raise RuntimeError('native Metal kernel evidence absent')
        from stage1_fs_conformance import check
        record['parity']=check(directory,directory/'actual.npy')
        record['actual_sha256']=hashlib.sha256((directory/'actual.npy').read_bytes()).hexdigest()
        record['expected_sha256']=episode['expected_sha256']
        (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    result=dict(status='passed',backend='native Tern/Metal; no model',
                profile_sha256=hashlib.sha256((profile/'manifest.json').read_bytes()).hexdigest(),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),seconds=time.monotonic()-started,episodes=records)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','tokenizer','out','binary'):parser.add_argument(name)
    args=parser.parse_args()
    print(json.dumps(native_check(args.profile,args.tokenizer,args.out,args.binary),indent=2))


if __name__=='__main__':main()
