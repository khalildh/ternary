"""Bounded CPU-only staging; use after acquiring the shared preparation lease."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from stage1_fs_native_check import free_percent,stop_group


def stage(step,base,fs,catalog,out):
    out=Path(out).resolve()
    if out.exists():raise ValueError('staging requires a fresh versioned output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(Path(__file__).with_name('stage1_session2_profile.py')),
             *map(str,(step,base,fs,catalog,out))]
    initial=free_percent()
    if initial<=25:raise RuntimeError('25% system memory floor before staging')
    start=time.monotonic();minimum=initial;peak=0;reason=None
    log_file=out.with_suffix('.staging.log')
    with log_file.open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                 env={**os.environ,'TERN_DEVICE':'cpu'})
        try:
            while process.poll() is None:
                minimum=min(minimum,free_percent())
                ps=subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True,timeout=3)
                rss=sum(int(row.split()[1])*1024 for row in ps.stdout.splitlines()
                        if len(row.split())==2 and int(row.split()[0])==process.pid)
                peak=max(peak,rss)
                if time.monotonic()-start>45:reason='45s staging processgroup deadline'
                if minimum<=25:reason='25% system memory floor'
                if rss>800*1024*1024:reason='800MiB processgroup RSS ceiling'
                if reason:
                    stop_group(process)
                    break
                time.sleep(.1)
            code=process.wait()
        finally:stop_group(process)
    result=dict(command=command,backend='offline Tern graph compilation/CPU artifact copying; no model/GPU',
                returncode=code,stop_reason=reason,seconds=time.monotonic()-start,
                peak_group_rss_bytes=peak,min_free_percent=minimum,log=str(log_file))
    out.with_suffix('.staging.json').write_text(json.dumps(result,indent=2)+'\n')
    if code or reason:raise RuntimeError(json.dumps(result))
    from tfs.native import file_sha256
    from tfs.session2 import verify_bundle
    result['staging_process_seconds']=result['seconds']
    result['manifest_sha256']=file_sha256(out/'manifest.json')
    manifest=verify_bundle(out,result['manifest_sha256'])
    result['dependencies']=len(manifest['artifacts'])
    result['artifact_bytes']=sum((out/name).stat().st_size for name in manifest['artifacts'])
    result['seconds']=time.monotonic()-start
    out.with_suffix('.staging.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('step','base','fs','catalog','out'):parser.add_argument(name)
    args=parser.parse_args()
    print(json.dumps(stage(args.step,args.base,args.fs,args.catalog,args.out),indent=2))


if __name__=='__main__':main()
