"""CPU-only full composition/router/Bind-mask audit for the fresh gold corpus.

This is a bounded compositional mask proof, not full Session2 state replay.
The separate pinned CPU component proof establishes the gold force schedule.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from ternary.paths import ROOT
from tfs.native import file_sha256
from tfs.native_verify import Circuit
from tfs.session2 import layouts,verify_bundle
from tfs.skill_bind_adapter import verify


def dependencies(graph,outputs):
    """Exact input dependency overapproximation of this headless ReGLU graph."""
    a=graph.a
    assert int(a[3])==0
    deps={int(w):{i} for i,w in enumerate(graph.input_w)}
    ops=a[a[10]:a[10]+6*a[4]].reshape(-1,6)
    for _,wire,lp,nl,gp,ng in sorted(ops.tolist()):
        source=[int(w) for w in a[lp:lp+2*nl:2]]+[int(w) for w in a[gp:gp+2*ng:2]]
        deps[wire]=set().union(*(deps.get(w,set()) for w in source))
    return set().union(*(deps.get(int(graph.output_w[i]),set()) for i in outputs))


def audit(data,out):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('mask audit requires TERN_NO_GPU=1')
    d,out=Path(data),Path(out)
    if out.exists():raise ValueError('audit requires fresh output directory')
    out.mkdir(parents=True)
    manifest=json.loads((d/'manifest.json').read_text());package=Path(manifest['package'])
    m=verify_bundle(package/'session',manifest['session_manifest_sha256'])
    verify(package/'binding_v2',manifest['binding_manifest_sha256'],manifest['session_manifest_sha256'])
    assert file_sha256(d/'cases.json')==manifest['cases_sha256']
    assert file_sha256(Path(manifest['source_checkpoint'])/'tools.json')==manifest['tools_sha256']
    assert file_sha256(package/'base/manifest.json')==m['source_native_manifest_sha256']
    proof=json.loads((d/'gold_verification.json').read_text())
    assert proof['status']=='passed' and proof['TERN_NO_GPU']=='1' and proof['corpus_manifest_sha256']==file_sha256(d/'manifest.json')
    for name,digest in manifest['gold_hashes'].items():
        if file_sha256(d/'gold'/name)!=digest:raise ValueError('gold changed: '+name)
    events=np.load(d/'gold/events.npy');bounds=np.load(d/'gold/documents.npy');cases=json.loads((d/'cases.json').read_text())
    model_tokens=np.unique(events[events[:,1]==0,0]);all_tokens=np.unique(events[:,0])
    meta=json.loads((Path(manifest['source_checkpoint'])/'tools.json').read_text());lite=layouts(meta)
    base=json.loads((package/'base/manifest.json').read_text())
    assert [c['kind'] for c in base['circuits']]==m['components']
    mask_components=[i for i,c in enumerate(base['circuits']) if c['mode']=='mask']
    allowed_owners={0,1,5};caps=m['component_caps'];ncap=len(m['available']);ncomp=len(caps)
    assert all(c['capability'] in ('fs','calc','sort') for case in cases for c in case['program'])
    assert not allowed_owners.intersection(caps[i] for i in mask_components)
    # Overapproximate all native ownership/mode/source/grant/outer conditions
    # relevant to these programs, including idle and bound role5 expansion.
    route=Circuit(package/'session/router/route.npy',expected_sha256=m['artifacts']['router/route.npy'])
    rows=[]
    states=[(-1,0)]+list(itertools.product(sorted(allowed_owners),(1,2,3)))
    for token,(owner,mode),role,outer,grant in itertools.product(all_tokens,states,(0,1,5),(0,1),(0,1)):
        row=np.zeros(len(route.input_w),np.int64)
        component=caps.index(owner) if owner>=0 else -1
        row[:8]=[owner,mode,1 if owner>=0 else -1,owner if role==1 else -1,component if role==1 else -1,int(token),role,outer]
        row[8:8+ncap]=grant;row[8+ncap:8+2*ncap]=1;row[8+2*ncap:8+3*ncap]=1024;row[8+3*ncap:]=1
        rows.append(row)
    router_condition_count=len(rows)
    offsets=[3*ncap+4+ncomp+i for i in mask_components]
    eligible=route.evaluate(np.array(rows,np.int64),output_indices=offsets)
    if np.any(eligible):raise AssertionError('a grammar/mask component can be output-eligible in gold path overapproximation')
    composition=Circuit(package/'session/composition.npy',expected_sha256=m['artifacts']['composition.npy'])
    fields=np.zeros((1,len(composition.input_w)),np.int64)
    native=composition.evaluate(fields)[0][:m['vocabulary']+2+ncomp]
    assert native[0]==0
    np.save(out/'native_control.npy',native)
    # With mask components ineligible and force-free MODEL positions, the
    # remaining non-mask code values cannot affect any relevant deny cell.
    fire_cells=set();mask_cells=set();at=0
    for i,width in enumerate(m['core_widths']):
        fire_cells.add(at+m['code_bits'])
        if i in mask_components:mask_cells.update(range(at,at+width))
        at+=width
    leaves=dependencies(composition,[2+int(t) for t in model_tokens])
    assert leaves <= fire_cells|mask_cells,sorted(leaves-(fire_cells|mask_cells))
    command=[sys.executable,'-m','tern',str(ROOT/'tests/skill_bind_mask_probe.tern'),str(out/'native_control.npy'),
             str(package/'binding_v2/config.npy'),str(out/'wrapper')]
    process=subprocess.run(command,cwd=ROOT,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu',
        'TERN_PATH':str(ROOT/'examples'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},capture_output=True,text=True,timeout=180)
    if process.returncode:raise RuntimeError(process.stdout+process.stderr)
    for phase in (0,1):
        control=np.load(out/f'wrapper_{phase}.npy')
        blocked=model_tokens[control[2+model_tokens]!=0]
        assert not len(blocked),blocked.tolist()
    control=np.load(out/'wrapper_0.npy')
    b,c,f=lite.get('bind').lay,lite.get('calc').lay,lite.get('fs').lay
    negative=[b.GO,b.ERR,c.DONE,c.ERR,f.NONE,f.ERR]
    assert np.all(control[2+np.array(negative)]!=0)
    checked=[]
    for case,(start,end) in zip(cases,bounds):
        rows=events[start:end];tokens=rows[rows[:,1]==0,0]
        checked.append(dict(case=case['index'],id=case['id'],model_positions=len(tokens),blocked=[]))
    quoted=next(c for c in cases if c['id']=='write_read_quoted')
    request=quoted['program'][0]['request_tokens'];body=request[request.index(f.TEXT)+1:-1]
    assert all(0<=t<meta['v0'] for t in body)
    result=dict(status='passed',corpus_manifest_sha256=file_sha256(d/'manifest.json'),
        package_manifest_sha256=manifest['session_manifest_sha256'],binding_manifest_sha256=manifest['binding_manifest_sha256'],
        cpu_gold_proof_sha256=file_sha256(d/'gold_verification.json'),TERN_NO_GPU='1',backend='CPU exact artifact evaluator plus Python Tern kernel interpreter',
        no_native_launch_binary=True,no_model_loaded=True,router_conditions=router_condition_count,
        mask_components=[m['components'][i] for i in mask_components],mask_output_eligibility_nonzero=0,
        model_positions=int(np.count_nonzero(events[:,1]==0)),distinct_model_tokens=len(model_tokens),blocked_model_tokens=[],
        denied_negative_controls=negative,quoted_payload_model_tokens=body,quoted_payload_all_base_bpe=True,
        wrapper_phases_checked=['idle','binding skeleton'],cases=checked,
        argument='Only fs/calc/sort may own these gold calls. Exact router enumeration excludes every mask component; core_fields therefore zeros their outputs. At MODEL positions the separately verified component histories are force-free. Relevant composition deny outputs depend only on zero mask cells and fire bits. The actual Bind.finish interpreter admits all model tokens, including references and final END.',
        limitation='Compositional deny-mask compatibility proof; not a full sequential Session2/controller/admission replay or model-selected success score.',
        interpreter_command=command,source_hashes={f:file_sha256(ROOT/f) for f in ['examples/skill_session_v2.tern','examples/skill_bind_session.tern','tests/skill_bind_mask_probe.tern','scripts/stage1_audit_gold_masks.py']},
        artifacts={name:file_sha256(out/name) for name in ['native_control.npy','wrapper_0.npy','wrapper_1.npy']})
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data');p.add_argument('out');a=p.parse_args()
    print(json.dumps(audit(a.data,a.out),indent=2))
