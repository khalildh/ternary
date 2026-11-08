"""One selected sealed assistant document; no full source hash/compile/model/GPU.

Only diagnostic evidence. Strict mixed-bucket admission remains separately gated.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv)!=3:raise ValueError('ASSISTANT_SOURCE FRESH_OUT')
    source,out=map(Path,sys.argv[1:])
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    profile=dict(version=1,kind='exact-phase-mixed-data-profile',
        renderer_sha256=hashlib.sha256((ROOT/'ternary/tokens.py').read_bytes()).hexdigest(),
        tokenizer_sha256='010108602544f60adcd8ae2fad24fa3a62d4770ca588f54b5acb3f6c50527077',
        package_sha256='4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6',
        runtime_sha256='7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76',
        operator_sha256='4ba50f2c770026d762997af8a71bfff759af77f8a3871f2b60e54467117be25f',latent_think_id=178363)
    decoder=dict(query_levels=4,rope_int=1,trained_T0=1024,yarn_length=8192,probability_bits=15,KVQ=4)
    for name,obj in [('profile.json',profile),('decoder.json',decoder)]:
        (out/name).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
    env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')}
    def run(command,name):
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=10)
        (out/(name+'.log')).write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    glue=str(ROOT/'scripts/stage1_ordinary_k0.py')
    run([sys.executable,glue,'stage','assistant-replay-v1',str(source),str(out/'profile.json'),str(out/'decoder.json'),
         str(out/'stage'),'--N','256','--records','1','--documents','1'],'stage')
    planpath=out/'stage/plan.json';plan=json.loads(planpath.read_text());desc=plan['documents'][0]
    if (desc['token_offset'],desc['length'],desc['document_sha256'])!=(0,1419,'447f296dddc7713a4b9382c94c5e4a801a96e5b922c3797e9563afe0914d9068'):
        raise ValueError('selected first source document differs')
    planpin=hashlib.sha256(planpath.read_bytes()).hexdigest()
    run([sys.executable,'-m','tern',str(ROOT/'examples/build_ordinary_k0.tern'),str(out/'stage'),str(out/'bucket'),planpin],'writer')
    run([sys.executable,glue,'selected-audit',str(out/'stage'),str(out/'bucket'),planpin,
         '6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921',str(out/'receipt.json')],'audit')
    print((out/'audit.log').read_text(),flush=True)


if __name__=='__main__':main()
