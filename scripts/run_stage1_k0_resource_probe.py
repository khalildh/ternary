"""Run ONE separately leased initializer/compiler/GPU resource phase.

No phase is implicitly followed by another; N512 requires its own input plan
and grant after inspecting N256. Model bytes are never hashed or copied here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def sha(path):
    assert path.stat().st_size <= 16*2**20, 'only small code/metadata/delta hashes'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    root=Path(__file__).resolve().parents[1]
    assert sha(a.plan)==a.plan_sha256
    plan=json.loads(a.plan.read_text());source=Path(plan['base']);out=a.plan.parent
    assert plan['N'] in [256,512] and plan['no_new_binding'] and plan['no_base_checkpoint_writes']
    assert not plan['ordinary_producer_admission']
    inventory=json.loads((out/'source_inventory.json').read_text())
    def snapshot():
        result={}
        for name in inventory:
            s=(source/name).stat();result[name]=[s.st_size,s.st_mtime_ns,s.st_ino]
        return result
    before=snapshot()
    env={**os.environ,'TERN_DEVICE':'gpu' if a.stage=='gpu' else 'cpu',
        'TERN_PATH':str(root/'examples'),'TERN_GC_MAX_MB':'512','TERN_THREADS':'4',
        'OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}
    commands={stage:plan[key] for stage,key in [('init','initializer_command'),('compile','compiler_command'),('gpu','gpu_command')]}
    command=commands[a.stage]
    pins={'plan':a.plan_sha256,'resource_source':sha(root/'tests/latent_fresh_k0_resource.tern'),
          'initializer_binary':sha(Path(plan['initializer_command'][0]))}
    if a.stage=='gpu':
        assert a.binary_sha256 and sha(root/command[0])==a.binary_sha256
        pins['resource_binary']=a.binary_sha256
        receipt=json.loads((out/'delta/native_init.json').read_text())
        assert receipt['source_inventory_sha256']==plan['source_inventory_sha256']
        assert receipt['request_sha256']==plan['request_sha256']
        pins['initializer_receipt']=sha(out/'delta/native_init.json')
    log_path=out/(a.stage+'.log');telemetry_path=out/(a.stage+'.telemetry.json')
    assert not telemetry_path.exists()
    start=time.monotonic();samples=[];stop=None
    cap_kib=(8 if a.stage=='gpu' else 1)*1024*1024
    with log_path.open('x') as log:
        child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while child.poll() is None:
            pressure=subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True).stdout
            m=re.search(r'free percentage: (\d+)%',pressure);free=int(m.group(1)) if m else -1
            rss=0
            for line in subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True).stdout.splitlines():
                fields=line.split()
                if len(fields)==2 and int(fields[0])==child.pid:rss+=int(fields[1])
            elapsed=time.monotonic()-start;samples.append([elapsed,free,rss])
            if elapsed>60:stop='60s cap'
            if free<25:stop='25% free floor'
            if rss>cap_kib:stop='process-group RSS cap'
            if stop:os.killpg(child.pid,signal.SIGTERM);break
            time.sleep(.1)
        code=child.wait(timeout=5)
    unchanged=snapshot()==before
    if code==0 and a.stage=='compile':pins['resource_binary']=sha(root/plan['gpu_command'][0])
    if code==0 and a.stage=='init':
        pins['initializer_receipt']=sha(out/'delta/native_init.json')
        receipt=json.loads((out/'delta/native_init.json').read_text())
        for entry in receipt['output_inventory']:
            p=out/'delta'/entry['path'];assert p.stat().st_size==entry['size'] and sha(p)==entry['sha256']
        pins['delta_output_inventory']=receipt['output_inventory_sha256']
    result=dict(stage=a.stage,N=plan['N'],command=command,pins=pins,code=code,stop=stop,
        seconds=time.monotonic()-start,min_free_percent=min(s[1] for s in samples),peak_group_rss_kib=max(s[2] for s in samples),
        source_sizes_mtime_inode_unchanged=unchanged,source_full_rehash=False,
        no_binding_created=True,no_base_checkpoint_written=True,ordinary_producer_admission=False)
    telemetry_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));print(log_path.read_text()[-4000:])
    return code or int(stop is not None or not unchanged)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['init','compile','gpu'],required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--binary-sha256')
    raise SystemExit(run(p.parse_args()))
