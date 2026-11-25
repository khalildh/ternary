"""Sequential process glue for four bounded native source buckets.

This DOES hash full frozen TRAIN sources in independent auditors. Run only with
an explicit CPU lease. Produces no training schedule or admission authorization.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('skills','assistant','profile','decoder','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    for name,source in [('profile.json',a.profile),('decoder.json',a.decoder)]:
        (a.out/name).write_bytes(source.read_bytes())
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_GC_MAX_MB':'64','TERN_PATH':str(ROOT/'examples')}
    def run(command,log,timeout=15):
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=timeout)
        (a.out/log).write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    run([sys.executable,'-m','tern.compiler',str(ROOT/'examples/build_ordinary_k0.tern'),'-o',str(a.out/'writer')],'compile.log')
    entries=[]
    cases=[('skill64','native-skill-v1',a.skills,64),('skill128','native-skill-v1',a.skills,128),
           ('language256','assistant-replay-v1',a.assistant,256),('language512','assistant-replay-v1',a.assistant,512)]
    for name,recipe,source,n in cases:
        stage=a.out/(name+'.stage');bucket=a.out/name;receipt=a.out/(name+'.receipt.json')
        glue=str(ROOT/'scripts/stage1_ordinary_k0.py')
        run([sys.executable,glue,'stage',recipe,str(source),str(a.out/'profile.json'),str(a.out/'decoder.json'),str(stage),
             '--N',str(n),'--records','32','--documents','512'],name+'.stage.log')
        plan=json.loads((stage/'plan.json').read_text());planpin=sha(stage/'plan.json')
        run([str(a.out/'writer'),str(stage),str(bucket),planpin],name+'.writer.log')
        run([sys.executable,glue,'audit',str(stage),str(bucket),planpin,plan['source']['manifest_sha256'],str(receipt)],name+'.audit.log')
        evidence=json.loads(receipt.read_text());manifest=json.loads((bucket/'sft_manifest.json').read_text())
        if not evidence['full_source_inventory'] or evidence['trusted_admission'] or evidence['parent_source_validation'] is None:
            raise ValueError('full source audit scope differs')
        entries.append(dict(id=name,**{'class':plan['class']},N=n,K=0,S=manifest['S'],path=name,
            state_encoding='implicit_zero',pin=evidence['output_bucket_pin'],receipt_sha256=sha(receipt),
            source_manifest_sha256=plan['source']['manifest_sha256'],source_framing=plan['source']['framing'],
            supervised_targets=evidence['supervised_targets'],masked_targets=evidence['masked_targets'],
            coverage=evidence['coverage']))
        print(json.dumps(dict(bucket=name,S=manifest['S'],supervised=evidence['supervised_targets'],masked=evidence['masked_targets'])),flush=True)
    index=dict(version=1,kind='ordinary-k0-source-bucket-inventory',buckets=entries,
        profile_sha256=sha(a.out/'profile.json'),decoder_profile_sha256=sha(a.out/'decoder.json'),
        producer_source_sha256=sha(ROOT/'examples/build_ordinary_k0.tern'),producer_binary_sha256=sha(a.out/'writer'),
        format_source_sha256=sha(ROOT/'examples/ordinary_k0_format.tern'),
        verifier_source_sha256=sha(ROOT/'tfs/ordinary_k0.py'),process_source_sha256=sha(Path(__file__)),
        full_source_audits_complete=True,trusted_admission=False,model_loaded=False,gpu_executed=False,
        learner_source_inventory='separately bound by the later job; dataset package pin is the fixed capture baseline',
        limitations=['bounded source-order selected TRAIN windows, not full-corpus conversion',
            'inspect family counts/shortfalls/tails; catalogue-wide capability coverage is not claimed',
            'root/external gate must independently pin producer/source/receipt before admission',
            'no general plaintext, actor phase data or training schedule emitted'])
    (a.out/'index.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n')
    (a.out/'CONTENT.sha256').write_text(sha(a.out/'index.json')+'\n')
    print(json.dumps(dict(index_sha256=sha(a.out/'index.json'),trusted_admission=False)),flush=True)


if __name__=='__main__':main()
