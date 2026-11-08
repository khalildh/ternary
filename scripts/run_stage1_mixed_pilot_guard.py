"""One separately leased local-pilot phase. No implicit next job or retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    root=Path(__file__).resolve().parents[1];pilot=a.pilot.resolve();job=a.job.resolve();repo=a.repo.resolve()
    assert sha(pilot/'pilot.json')==a.pilot_sha256
    spec=json.loads((pilot/'pilot.json').read_text());assert spec['selected_source'] is not None
    source=Path(spec['selected_source']['step']);run_source=Path(spec['selected_source']['run'])
    def snapshots():
        paths=list(source.iterdir())+[run_source/name for name in ['cfg.npy','rope.npy','qlevels.npy','tokenizer.json','groups.npy','window.npy'] if (run_source/name).exists()]
        return {str(p):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for p in paths if p.is_file()}
    before=snapshots()
    phases={
        'base':['python3','scripts/stage1_mixed_input_view.py','base',str(pilot),'--pilot-sha256',a.pilot_sha256,'--out',str(job),'--repo',str(repo)],
        'join':['python3','scripts/stage1_mixed_input_view.py','join',str(pilot),'--pilot-sha256',a.pilot_sha256,'--out',str(job)],
        'compile':['uv','run','python','-m','tern.compiler','examples/latent_mixed_train.tern','-o','build/latent_mixed_pilot'],
    }
    if a.stage in ['init','train']:
        phases[a.stage]=json.loads((job/('init.command.json' if a.stage=='init' else 'train.command.json')).read_text())
    pins=dict(pilot=a.pilot_sha256,materializer=sha(root/'scripts/stage1_mixed_input_view.py'),
              trainer_source=sha(root/'examples/latent_mixed_train.tern'),guard=sha(Path(__file__)))
    if a.stage=='train':
        assert a.binary_sha256 and sha(root/'build/latent_mixed_pilot')==a.binary_sha256
        pins['binary']=a.binary_sha256
        assert not (job/'train').exists()
    # Logs/telemetry are siblings, so the fresh base job itself need not exist.
    log=job.parent/(job.name+'.'+a.stage+'.log');record=job.parent/(job.name+'.'+a.stage+'.telemetry.json')
    assert not record.exists()
    limit=120 if a.stage=='train' else 60
    cap_kib=(8 if a.stage=='train' else 1)*1024*1024
    env={**os.environ,'TERN_DEVICE':'gpu' if a.stage=='train' else 'cpu','TERN_PATH':str(root/'examples'),
        'TERN_GC_MAX_MB':'512','TERN_THREADS':'4','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    start=time.monotonic();samples=[];stop=None;command=phases[a.stage]
    with log.open('x') as stream:
        child=subprocess.Popen(command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        while child.poll() is None:
            m=re.search(r'free percentage: (\d+)%',subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True).stdout)
            free=int(m.group(1)) if m else -1;rss=0
            for line in subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True).stdout.splitlines():
                f=line.split()
                if len(f)==2 and int(f[0])==child.pid:rss+=int(f[1])
            elapsed=time.monotonic()-start;samples.append([elapsed,free,rss])
            if elapsed>limit:stop='whole-phase time cap'
            if free<25:stop='25% free floor'
            if rss>cap_kib:stop='process-group RSS cap'
            if stop:os.killpg(child.pid,signal.SIGTERM);break
            time.sleep(.1)
        code=child.wait(timeout=5)
    if code==0 and a.stage=='compile':pins['binary']=sha(root/'build/latent_mixed_pilot')
    unchanged=before==snapshots()
    evidence=dict(stage=a.stage,command=command,pins=pins,code=code,stop=stop,seconds=time.monotonic()-start,
        min_free_percent=min(x[1] for x in samples),peak_group_rss_kib=max(x[2] for x in samples),
        raw_STEP_RUN_sizes_mtime_inode_unchanged=unchanged,serving_authority=False,
        scope='provisional local fresh ordinary-K0 research pilot; no actor/donor/quality promotion')
    record.write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence));print(log.read_text()[-5000:])
    return code or int(stop is not None or not unchanged)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['base','init','join','compile','train'])
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--pilot-sha256',required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--binary-sha256')
    raise SystemExit(run(p.parse_args()))
