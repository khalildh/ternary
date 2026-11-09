"""One explicitly leased full-forward diagnostic phase. No updates or automatic retry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from run_stage1_mixed_pilot_guard import authenticate_input, environment, run_child
from stage1_mixed_input_view import FIXED


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()


def verify(plan_dir,pin,full=False):
    assert sha(plan_dir/'plan.json')==pin
    p=json.loads((plan_dir/'plan.json').read_text());source=Path(p['source'])
    assert sha(plan_dir/'fixed_inventory.json')==p['fixed_inventory_sha256']
    fixed=json.loads((plan_dir/'fixed_inventory.json').read_text())
    for name,e in fixed.items():
        assert name in FIXED and Path(e['path'])==source.parent/name
        assert (source.parent/name).stat().st_size==e['size'] and sha(source.parent/name)==e['sha256']
    for name,key in [('cases.npy','cases_sha256'),('case_paths.tsv','case_paths_sha256')]:assert sha(plan_dir/name)==p[key]
    assert (plan_dir/'case_paths.tsv').read_text().splitlines()==[str(plan_dir/c['id']) for c in p['cases']]
    for c in p['cases']:
        assert c['id'].replace('_','').isalnum()
        for name,key in [('tokens.npy','tokens_sha256'),('gold.json','gold_sha256')]:assert sha(plan_dir/c['id']/name)==c[key]
    auth=None
    if full:auth=authenticate_input(source,plan_dir/'raw_inventory.json',p['raw_inventory_sha256'])
    return p,auth


def run(a):
    root=Path(__file__).resolve().parents[1];directory=a.directory.resolve();p,_=verify(directory,a.plan_sha256)
    binary=a.binary_path.resolve() if a.binary_path else root/'build/full_forward_parity_probe'
    if a.stage=='compile':assert not binary.exists(),'preserve previous compiled binary'
    if a.stage=='gpu':
        assert a.binary_sha256 and sha(binary)==a.binary_sha256
        assert all(not (directory/c['id']/'dec.layers.npy').exists() for c in p['cases']),'fresh evidence directory required'
    prefix=directory/('phase_'+a.stage);log=prefix.with_suffix('.log');receipt=prefix.with_suffix('.json')
    assert not receipt.exists()
    native=[str(binary),'forward-parity',p['source'],str(directory)]
    commands={'compile':[sys.executable,'-m','tern.compiler','tests/full_forward_parity_probe.tern','-o',str(binary)],
        'gpu':[sys.executable,str(Path(__file__).resolve()),'_authenticate_exec',str(directory),a.plan_sha256,str(directory/'input_auth.json'),*native],
        'check':[sys.executable,'scripts/stage1_forward_parity.py','check',str(directory)]}
    source=Path(p['source'])
    def snapshot():
        paths=list(source.iterdir())+[source.parent/name for name in FIXED if (source.parent/name).is_file()]
        return {str(x):(x.stat().st_size,x.stat().st_mtime_ns,x.stat().st_ino) for x in paths if x.is_file()}
    before=snapshot();env,controls=environment('train' if a.stage=='gpu' else a.stage,root)
    if a.stage == 'check':
        env['PYTHONPATH'] = str(root)
        controls['PYTHONPATH'] = str(root)
    evidence=run_child(commands[a.stage],cwd=root,env=env,log=log,seconds=60 if a.stage!='check' else 30,
        cap_kib=(4 if a.stage=='gpu' else 1)*1024*1024,require_metal=a.stage=='gpu')
    evidence.update(version=1,stage=a.stage,command=commands[a.stage],effective_environment=controls,
        inherited_gpu_controls={k:os.environ.get(k) for k in ['TERN_NO_GPU','TERN_DEVICE','TERN_GPU_LOG','TERN_METAL_LOG']},
        source_stats_unchanged=before==snapshot(),scope=p['scope'],pins=dict(plan=a.plan_sha256,probe=sha(root/'tests/full_forward_parity_probe.tern'),
        guard=sha(Path(__file__)),stager=sha(root/'scripts/stage1_forward_parity.py'),shared_guard=sha(root/'scripts/run_stage1_mixed_pilot_guard.py'),model=sha(root/'examples/hybrid_int_model.tern'),decoder=sha(root/'examples/hybrid_int_decode.tern'),runtime_mapping=sha(root/'tern/rt_metal.m'),runtime_binding=sha(root/'tern/rt_gpu_lang.m')))
    if evidence['code']==0 and a.stage in ('compile','gpu'):evidence['pins']['binary']=sha(binary)
    receipt.write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k!='samples'},indent=2))
    with log.open('rb') as f:f.seek(max(0,log.stat().st_size-2500));print(f.read().decode(errors='replace'))
    return int(evidence['code']!=0 or evidence['stop'] is not None or not evidence['source_stats_unchanged'])


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_authenticate_exec':
        _,auth=verify(Path(sys.argv[2]),sys.argv[3],full=True)
        with Path(sys.argv[4]).open('x') as f:json.dump(auth,f,indent=2)
        os.execvpe(sys.argv[5],sys.argv[5:],os.environ)
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['compile','gpu','check']);parser.add_argument('directory',type=Path)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--binary-sha256');parser.add_argument('--binary-path',type=Path)
    raise SystemExit(run(parser.parse_args()))
