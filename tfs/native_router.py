"""Offline catalogue embeddings and compilation for the native ABI2 router."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from .actor_artifact import normalize
from .skill_control import CAPABILITY,local_config
from .skill_manifest import DECLARATIONS
from .flow import readers


def start_features(toolset,catalog):
    """No token parsing at runtime: approved opener IDs are immutable weights."""
    features=np.zeros((toolset.V,4),np.int64)
    features[:,:2]=-1
    features[:,2]=(toolset.M<0).astype(np.int64)
    features[:,3]=-1
    def bind(token,capability,op):
        cap=catalog['capability_ids'][capability]
        if features[token,0]>=0 and tuple(features[token,:2])!=(cap,op):
            raise ValueError('ambiguous native start token')
        features[token,:2]=cap,op
    for tool in toolset.tools:
        kind,lay=tool.kind,tool.lay
        if kind=='fs':
            for op,token in enumerate((lay.WRITE,lay.READ,lay.LIST,lay.DELETE)):bind(token,'fs',op)
        elif kind in CAPABILITY:
            name=CAPABILITY[kind]
            cfg=local_config(tool,catalog['capability_ids'][name],list(catalog['operations'][name]))
            for token,op in cfg['opens']:bind(token,name,op)
            features[cfg['close'],3]=catalog['capability_ids'][name]
        elif kind=='echo':bind(lay.RES,'echo',0)
        elif kind=='fetch':bind(lay.FETCH,'web.fetch',0)
        elif kind=='fetch3':bind(lay.FOLLOW,'web.fetch',1)
        elif kind=='ask':
            for token in lay.OPEN.values():bind(token,'ask',0)
        elif kind=='msg':bind(lay.OPEN,'msg',-1)
        if kind=='fs':features[lay.END,3]=catalog['capability_ids']['fs']
    return features


def boundary_readers(toolset,catalog):
    """Offline constants; observers never acquire another logical capability."""
    order=catalog['capability_order']
    matrix=np.zeros((len(order),len(toolset.tools)),np.int64)
    for cap,name in enumerate(order):
        owners=[tool.kind for tool in toolset.tools if catalog['component_capability'][tool.kind]==cap]
        for index,target in enumerate(toolset.tools):
            if catalog['component_capability'][target.kind]!=cap:
                matrix[cap,index]=int(any(readers(owner,target.kind) for owner in owners))
    return matrix


def compile_router(out,component_caps,available,features,*,boundary_map=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    component_caps=np.asarray(component_caps,np.int64)
    available=np.asarray(available,np.int64)
    features=np.asarray(features,np.int64)
    if component_caps.ndim!=1 or available.ndim!=1 or features.ndim!=2 or features.shape[1]!=4:
        raise ValueError('router catalogue/feature shape differs')
    if not np.isin(available,[0,1]).all() or (component_caps<0).any() or (component_caps>=len(available)).any():
        raise ValueError('invalid native router capability mapping')
    np.save(out/'component_caps.npy',component_caps);np.save(out/'available.npy',available)
    boundary_map=np.zeros((len(available),len(component_caps)),np.int64) if boundary_map is None else np.asarray(boundary_map,np.int64)
    if boundary_map.shape!=(len(available),len(component_caps)) or not np.isin(boundary_map,[0,1]).all():
        raise ValueError('router boundary reader map differs')
    np.save(out/'boundary_readers.npy',boundary_map.reshape(-1))
    wire=out/'wire';wire.mkdir(exist_ok=True)
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_route_export.tern'),str(wire),
                           str(out/'component_caps.npy'),str(out/'available.npy'),str(out/'boundary_readers.npy')],cwd=ROOT,capture_output=True,text=True,timeout=30)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    meta=normalize(wire,out/'route.npy',feature_wires=np.load(wire/'feature_w.npy'),features=features,token_input=5)
    n,c=len(available),len(component_caps)
    manifest=dict(version=3,artifact_sha256=meta['sha256'],capabilities=n,components=c,vocabulary=len(features),
                  inputs=dict(state=[0,5],token=5,role=6,outer=7,grant=8,ticket=8+n,history_left=8+2*n,source_routes=8+3*n),
                  outputs=dict(request=0,op_hint=n,current_owner=2*n,selected_target=2*n+1,
                               current_actor_enable=2*n+2,update_control=2*n+3,
                               front_enable=2*n+4,clock_routes=3*n+4,
                               output_eligible=3*n+4+c,abort_error=3*n+4+2*c),
                  token_features=['start_cap','op_hint','reserved','declared_close_cap'],
                  boundary_reader_map=boundary_map.tolist(),
                  scope='native request/source/field routing; explicit ARGS-close observers; no public advertisement')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
