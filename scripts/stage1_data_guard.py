"""Run an explicitly leased offline data command under process-group limits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from stage1_fs_native_check import free_percent,stop_group


def run(command,report,*,seconds,mib):
    report=Path(report)
    if report.exists() or report.with_suffix('.log').exists():raise ValueError('guard needs fresh report/log paths')
    report.parent.mkdir(parents=True,exist_ok=True)
    minimum=free_percent()
    if minimum<=25:raise RuntimeError('25% free-memory floor before data command')
    start=time.monotonic();peak=0;reason=None
    with report.with_suffix('.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                 env={**os.environ,'TERN_DEVICE':'cpu'})
        try:
            while process.poll() is None:
                minimum=min(minimum,free_percent())
                ps=subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True,timeout=3)
                rss=sum(int(row.split()[1])*1024 for row in ps.stdout.splitlines()
                        if len(row.split())==2 and int(row.split()[0])==process.pid)
                peak=max(peak,rss)
                if time.monotonic()-start>seconds:reason='processgroup deadline'
                if rss>mib*1024**2:reason='processgroup RSS ceiling'
                if minimum<=25:reason='25% free-memory floor'
                if reason:stop_group(process);break
                time.sleep(.1)
            code=process.wait()
        finally:stop_group(process)
    result=dict(returncode=code,stop_reason=reason,seconds=time.monotonic()-start,
                peak_group_rss_bytes=peak,min_free_percent=minimum,command=command,
                requested_seconds=seconds,requested_rss_mib=mib,device='cpu',gpu_executed=False)
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if code or reason:raise SystemExit(1)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,required=True);p.add_argument('--mib',type=int,required=True)
    p.add_argument('--report',required=True);p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();command=a.command[1:] if a.command[:1]==['--'] else a.command
    if not command or a.seconds<=0 or a.mib<=0:p.error('positive limits and a command are required')
    run(command,a.report,seconds=a.seconds,mib=a.mib)
