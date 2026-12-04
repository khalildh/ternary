"""Owner-leased CPU guard for local archive preflight (45s) or copy (90s).

This does not obtain a lease. The resource owner must explicitly authorize each
invocation; a preflight grant never authorizes materialization or a retry.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def free_percent():
    if sys.platform == 'linux':
        return linux_free_percent()
    result=subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True,timeout=2)
    match=re.search(r'free percentage:\s*(\d+)%',result.stdout)
    if result.returncode or not match:raise RuntimeError('memory pressure observation unavailable')
    return int(match[1])


def linux_free_percent(proc=Path('/proc'), cgroups=Path('/sys/fs/cgroup')):
    """Use available host memory and the tightest visible container allowance.

    Container limits, including parent limits, must not be replaced by the
    usually much larger host's MemAvailable. Unknown readings fail closed.
    Supports unified v2 and the conventional v1 memory-controller mount.
    """
    try:
        info = {line.split(':', 1)[0]: int(line.split()[1]) * 1024
                for line in (proc / 'meminfo').read_text().splitlines()
                if line.startswith(('MemTotal:', 'MemAvailable:'))}
        total, available = info['MemTotal'], info['MemAvailable']
        if not 0 <= available <= total or total <= 0:
            raise ValueError('invalid host memory counters')
        percentages = [100 * available // total]
        for line in (proc / 'self/cgroup').read_text().splitlines():
            _, controllers, member = line.split(':', 2)
            if controllers == '':
                root, limit_name, usage_name = cgroups, 'memory.max', 'memory.current'
            elif 'memory' in controllers.split(','):
                root, limit_name, usage_name = cgroups / 'memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes'
            else:
                continue
            parts = Path(member).parts
            if '..' in parts:
                # A namespaced mount can expose a membership relative to an
                # ancestor outside this mount; its visible root still applies.
                directories = [root]
            else:
                leaf = root / member.lstrip('/')
                directories = [leaf, *list(leaf.parents)[:len(leaf.parts)-len(root.parts)]]
            for directory in dict.fromkeys(directories):
                limit_path = directory / limit_name
                if not limit_path.exists():
                    continue
                raw = limit_path.read_text().strip()
                if raw == 'max':
                    continue
                limit = int(raw)
                used = int((directory / usage_name).read_text())
                if limit <= 0 or used < 0:
                    raise ValueError('invalid cgroup memory counters')
                percentages.append(max(0, 100 * (limit - used) // limit))
        return min(percentages)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError('Linux memory pressure observation unavailable') from error


def processes(group):
    result={}
    output=subprocess.check_output(['ps','-axo','pid=,pgid=,rss=,lstart='],text=True,timeout=2)
    for line in output.splitlines():
        parts=line.split()
        if len(parts)==8 and int(parts[1])==group:
            result[int(parts[0])]=dict(rss_kib=int(parts[2]),identity=' '.join(parts[3:]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','materialize'))
    parser.add_argument('input');parser.add_argument('expected_raw_sha256')
    parser.add_argument('out');parser.add_argument('guard_out');parser.add_argument('--lease',required=True)
    a=parser.parse_args();out=Path(a.out).resolve();guard=Path(a.guard_out).resolve()
    if guard.exists() or Path(a.guard_out).is_symlink() or out==guard or out in guard.parents or guard in out.parents:
        raise ValueError('fresh disjoint guard output required')
    cap=45 if a.phase=='preflight' else 90
    command=[sys.executable,str(Path(__file__).with_name('local_native_archive.py')),
             a.phase,a.input,a.expected_raw_sha256,a.out]
    environment={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_THREADS':'1',
        'TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2','OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
    minimum=free_percent()
    if minimum<25:raise RuntimeError('free memory below 25%; child not started')
    guard.mkdir(parents=True)
    (guard/'command.json').write_text(json.dumps(dict(command=command,lease=a.lease,
        seconds=cap,group_rss_limit_kib=512*1024,minimum_free_percent=25,device='cpu'),indent=2)+'\n')
    stop=None;peak=0;owned={};started=time.monotonic();proc=None
    with (guard/'stdout.log').open('w') as stdout,(guard/'stderr.log').open('w') as stderr:
        try:
            proc=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=environment,start_new_session=True)
            while proc.poll() is None:
                current=processes(proc.pid);owned.update(current)
                peak=max(peak,sum(p['rss_kib'] for p in current.values()))
                minimum=min(minimum,free_percent())
                if minimum<25:stop='memory_floor'
                elif peak>512*1024:stop='group_rss_cap'
                elif time.monotonic()-started>=cap:stop='time_cap'
                if stop:break
                time.sleep(.1)
        except BaseException:
            stop='guard_observation_or_execution_error'
            raise
        finally:
            if proc is not None:
                # Ensure observation failure cannot bypass termination of the
                # still-live session leader we created ourselves.
                if proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                try:current=processes(proc.pid)
                except Exception:current={};stop=stop or 'cleanup_observation_error'
                owned.update(current)
                for pid,p in current.items():
                    if owned[pid]['identity']==p['identity']:
                        try:os.kill(pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=2)
                try:remaining=processes(proc.pid)
                except Exception:remaining={};stop=stop or 'cleanup_observation_error'
                for pid,p in remaining.items():
                    if pid in owned and owned[pid]['identity']==p['identity']:
                        try:os.kill(pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                try:leftovers=processes(proc.pid)
                except Exception:leftovers={'unverified':{}};stop=stop or 'cleanup_observation_error'
                receipt=dict(returncode=proc.returncode,seconds=time.monotonic()-started,
                    min_free_percent=minimum,peak_group_rss_kib=peak,stop_reason=stop,
                    leftover_owned_pids=list(leftovers),observed_processes=owned,phase=a.phase)
                (guard/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    return 0 if proc.returncode==0 and stop is None and not leftovers else 1


if __name__=='__main__':sys.exit(main())
