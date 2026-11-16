"""Offline binding extension; actual operands still come from the saved bind net."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from ternary.paths import ROOT
from .actor_artifact import normalize
from .artifact_control import guard_artifact
from .native import file_sha256
from .session2 import layouts,verify_bundle
from .actor_registry import CAPABILITY_ID


def prepare(bundle,identity,base,source,out):
    bundle,base,source,out=map(Path,(bundle,base,source,out))
    manifest=verify_bundle(bundle,identity)
    metadata=json.loads((source/'tools.json').read_text())
    if file_sha256(source/'tools.json')!=manifest['source_tools_sha256']:
        raise ValueError('binder source schema differs')
    if out.exists() and any(out.iterdir()):raise ValueError('binder extension needs empty directory')
    out.mkdir(parents=True,exist_ok=True)
    lite=layouts(metadata);tool=lite.get('bind');decl=json.loads((source/'bind/bind.json').read_text())
    names=(source/'bind/feat.txt').read_text().split()
    span=[n for n in names if n=='CCL' or (n[0] in 'OCX' and n[1:].isdigit())]
    permissions={**{n:2 for n in ('USER','END')},**{n:3 for n in span}}
    original=json.loads((base/'manifest.json').read_text())
    entry=next(x for x in original['circuits'] if x['kind']=='bind')
    graph=guard_artifact(base/'bind.npy',out/'bind.npy',names,expected_sha256=entry['sha256'],
                         code_bits=manifest['code_bits'],observation_features=('DIG','DVAL'),feature_permissions=permissions)
    features=np.zeros((lite.V,8),np.int64);features[:,0]=-1
    raw=np.load(base/'bind.npy',mmap_mode='r');tab=raw[raw[14]:raw[14]+raw[7]*raw[5]].reshape(raw[7],raw[5])
    for i,n in enumerate(('SKEL','BIND','GO','ERR'),1):features[:,i]=tab[:,names.index(n)]
    features[0,5]=1
    features[[*tool.lay.R,tool.lay.RALL],6]=1
    features[[token for row in tool.lay.C for token in row],7]=1
    destcaps=[]
    for dst in decl['dst']:
        cap=CAPABILITY_ID['vm.execute' if dst['kind']=='vm' else dst['kind']]
        if not manifest['available'][cap]:continue
        features[dst['openers'],0]=cap;destcaps.append(cap)
    ctl=compile_control(out,features)
    np.save(out/'config.npy',np.array([2,manifest['vocabulary'],manifest['code_bits'],tool.lo,tool.S,tool.user,tool.end],np.int64))
    np.save(out/'destination_caps.npy',np.array(destcaps,np.int64))
    result=dict(version=2,session2_manifest_sha256=identity,source_bind_sha256=entry['sha256'],
                source_bind_declaration_sha256=file_sha256(source/'bind/bind.json'),destination_caps=destcaps,
                artifacts={n:file_sha256(out/n) for n in ('bind.npy','adapter.npy','config.npy','destination_caps.npy')},
                accounting='one MODEL destination skeleton opener admission; same ticket on forced role5 expansion; normal consumed result terminal',
                user_input='explicit trusted begin/end; payload DIG/DVAL observation only, executable/control/span features gated off',
                prior_results='unsupported admitted result sources invalidate latest and call-index references; supported result restores latest only; trusted user boundary resets call-index validity',
                scope='compiled stage-separated binder adapter; conformance and model-selected policy evidence tracked separately')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def compile_control(out,features):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    wire=out/'wire';wire.mkdir()
    proc=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_bind_adapter_export.tern'),str(wire)],
                        cwd=ROOT,capture_output=True,text=True,timeout=30)
    if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
    return normalize(wire,out/'adapter.npy',feature_wires=np.load(wire/'feature_w.npy'),features=features,token_input=3)


def verify(directory,identity,session_identity):
    directory=Path(directory).resolve()
    if file_sha256(directory/'manifest.json')!=identity:
        raise ValueError('binder manifest identity differs')
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['session2_manifest_sha256']!=session_identity:
        raise ValueError('binder Session2 identity differs')
    for name,digest in manifest['artifacts'].items():
        path=(directory/name).resolve()
        if directory not in path.parents or file_sha256(path)!=digest:
            raise ValueError('binder dependency path/hash differs: '+name)
    return manifest
