"""One leased diagnostic phase: compiler, offline reference, or native GPU.

All23 original assets remain loaded. This is not a model generation run.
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


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(a):
    root=Path(__file__).resolve().parents[1];directory=a.directory.resolve()
    assert sha(directory/'plan.json')==a.plan_sha256
    plan=json.loads((directory/'plan.json').read_text())
    commands={
        'compile':['uv','run','python','-m','tern.compiler','tests/skill_session2_gold_probe.tern','-o','build/skill_session2_gold_probe'],
        'oracle':['uv','run','python','scripts/stage1_native_gold_diagnostic.py','oracle',str(directory)],
        'gpu':[str(root/'build/skill_session2_gold_probe'),plan['bundle'],plan['calls'],str(directory/'cases.tsv'),str(directory)],
    }
    pins=dict(plan=a.plan_sha256,probe_source=sha(root/'tests/skill_session2_gold_probe.tern'),
              oracle_source=sha(root/'scripts/stage1_native_gold_diagnostic.py'))
    if a.stage=='gpu':
        assert a.binary_sha256 and sha(root/'build/skill_session2_gold_probe')==a.binary_sha256
        pins['binary']=a.binary_sha256
        assert sha(directory/'cases.tsv')==plan['cases_tsv_sha256']
        for row in plan['cases']:
            p=directory/f"case{row['case_id']}";proof=json.loads((p/'oracle.json').read_text())
            assert sha(p/'tape.npy')==row['tape_sha256'] and sha(p/'expected.npy')==proof['expected_sha256']
    source=Path(plan['base'])
    binding=json.loads((source/'native_binding.json').read_text())
    assert sha(source/'native_binding.json')==plan['package_sha256']
    assert sha(Path(plan['bundle'])/'manifest.json')==plan['runtime_sha256']
    assert sha(Path(plan['calls'])/'manifest.json')==plan['calls_sha256']
    def snapshot():
        result={}
        for name in binding['files']:
            st=(source/name).stat();result[name]=(st.st_size,st.st_mtime_ns,st.st_ino)
        return result
    before=snapshot();command=commands[a.stage]
    env={**os.environ,'TERN_DEVICE':'gpu' if a.stage=='gpu' else 'cpu','TERN_THREADS':'4',
        'TERN_PATH':str(root/'examples'),'TERN_GC_MAX_MB':'512','OMP_NUM_THREADS':'4',
        'VECLIB_MAXIMUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONPATH':str(root)}
    cap=(1 if a.stage=='compile' else 3)*1024*1024
    start=time.monotonic();samples=[];stop=None;log=directory/(a.stage+'.log')
    assert not (directory/(a.stage+'.telemetry.json')).exists()
    with log.open('x') as stream:
        child=subprocess.Popen(command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        while child.poll() is None:
            m=re.search(r'free percentage: (\d+)%',subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True).stdout)
            free=int(m.group(1)) if m else -1
            rss=0
            for line in subprocess.run(['ps','-axo','pgid=,rss='],capture_output=True,text=True).stdout.splitlines():
                fields=line.split()
                if len(fields)==2 and int(fields[0])==child.pid:rss+=int(fields[1])
            elapsed=time.monotonic()-start;samples.append([elapsed,free,rss])
            if elapsed>60:stop='60s cap'
            if free<25:stop='25% free floor'
            if rss>cap:stop='process-group RSS cap'
            if stop:os.killpg(child.pid,signal.SIGTERM);break
            time.sleep(.1)
        code=child.wait(timeout=5)
    if code==0 and a.stage=='compile':pins['binary']=sha(root/'build/skill_session2_gold_probe')
    result=dict(stage=a.stage,command=command,pins=pins,code=code,stop=stop,seconds=time.monotonic()-start,
        min_free_percent=min(x[1] for x in samples),peak_group_rss_kib=max(x[2] for x in samples),
        source_stat_unchanged=before==snapshot(),full_artifact_rehash=False,model_loaded=False,
        scope='supplied frozen VALID actions; component/runtime-mask diagnostic, not learned policy')
    (directory/(a.stage+'.telemetry.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));print(log.read_text()[-4000:]);return code or int(stop is not None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['compile','oracle','gpu']);p.add_argument('directory',type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--binary-sha256');raise SystemExit(run(p.parse_args()))
