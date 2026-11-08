"""Offline pinning/serialization for the explicit Session2 retirement extension.

Python reads existing serialized exporter formats and spawns the Tern compiler;
all retirement, routing, ledger and sampler decisions are compiled Tern graphs.
No component/model tensor is copied or modified, and no runtime callback is built.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from .actor_artifact import normalize
from .native import file_sha256
from .session2 import verify_bundle


FORMAT = 'session2-retirement-v1'


def _header(path):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.dtype != np.int64 or a.ndim != 1 or len(a) < 32 or a[0] not in (1, 2):
        raise ValueError('retirement source artifact header differs')
    return a


def _inside(directory, name):
    path = (directory/name).resolve()
    if directory.resolve() not in path.parents:
        raise ValueError('retirement dependency escapes profile')
    return path


def _verify_calls(directory, identity, session_identity):
    directory = Path(directory)
    if file_sha256(directory/'manifest.json') != identity:
        raise ValueError('retirement source call manifest identity differs')
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['version'] != 1 or manifest['session2_manifest_sha256'] != session_identity:
        raise ValueError('retirement source call profile differs')
    for name, digest in manifest['artifacts'].items():
        if file_sha256(_inside(directory, name)) != digest:
            raise ValueError('retirement source call dependency differs: '+name)
    return manifest


def prepare(bundle, bundle_identity, calls, calls_identity, out):
    """Create fresh control weights; source components and allowlist are retained.

    This verifies the entire source bundle and compiles five control graphs.
    It is staging work, not a low-cost metadata probe: schedule it with the shared
    memory/GPU queue even though no model or Metal execution is involved.
    """
    bundle, calls, out = map(Path, (bundle, calls, out))
    if any(source.resolve() == out.resolve() or source.resolve() in out.resolve().parents for source in (bundle,calls)):
        raise ValueError('retirement output must be outside sealed source profiles')
    base = verify_bundle(bundle, bundle_identity)
    ledger = _verify_calls(calls, calls_identity, bundle_identity)
    if out.exists() and any(out.iterdir()):
        raise ValueError('retirement preparation requires a fresh versioned directory')
    n, components, vocabulary = len(base['available']), len(base['components']), int(base['vocabulary'])
    route, composition = _header(bundle/'router/route.npy'), _header(bundle/'composition.npy')
    binding, old_ledger = _header(calls/'binding.npy'), _header(calls/'ledger.npy')
    available = np.asarray(base['available'], np.int64)
    enabled = np.asarray(ledger['enabled'], np.int64)
    component_caps = np.asarray(base['component_caps'], np.int64)
    readers = np.asarray(base['router']['boundary_reader_map'], np.int64)
    count, actors = int(ledger['max_calls']), int(ledger['actors'])
    state_size = 3+6*count
    if not 1 <= count <= 1024 or not 1 <= actors <= 64:
        raise ValueError('retirement actor/call bounds differ')
    if (not 0 < n <= 64 or component_caps.shape != (components,) or
            readers.shape != (n, components) or enabled.shape != (n,) or
            not np.isin(available, [0,1]).all() or not np.isin(enabled, [0,1]).all() or
            not np.isin(readers, [0,1]).all() or (enabled > available).any() or
            (component_caps < 0).any() or (component_caps >= n).any()):
        raise ValueError('retirement source capability descriptors differ')
    if (route[5] != 4 or route[6] != 0 or route[7] != vocabulary or route[24] != 6 or
            route[17] != 8+3*n+components or route[19] != 4*n+4+2*components or
            composition[3] != 0 or composition[5] != 0 or composition[6] != 0 or
            composition[19] != vocabulary+3+components or
            binding[17] != state_size+2*n+19 or old_ledger[17] != state_size+10):
        raise ValueError('retirement source control interface differs')
    features = np.asarray(route[int(route[14]):int(route[14])+4*vocabulary]).reshape(vocabulary,4)
    opener_ids = np.flatnonzero(features[:,0] >= 0)
    starts = np.column_stack((features[opener_ids,0], opener_ids)).astype(np.int64)
    if (starts[:,0] >= n).any():
        raise ValueError('retirement opener capability outside catalog')
    cfg = np.array([1,n,components,vocabulary,route[17],route[19],composition[17],composition[19],
                    state_size,binding[17],count,len(starts)], np.int64)
    out.mkdir(parents=True, exist_ok=True)
    arrays = dict(config=cfg,starts=starts,component_caps=component_caps,available=available,
                  enabled=enabled,boundary_readers=readers.reshape(-1))
    for name, values in arrays.items(): np.save(out/(name+'.npy'), values)
    (out/'actors.txt').write_text(str(actors))
    artifacts = {name+'.npy':file_sha256(out/(name+'.npy')) for name in arrays}
    artifacts['actors.txt'] = file_sha256(out/'actors.txt')
    exporter = ROOT/'examples/wire/skill_retirement_export.tern'
    shapes = dict(route=(int(route[17])+n,int(route[19])+5+n),
                  composition=(int(composition[17])+n,int(composition[19])),
                  reset=(3*n+19+components+len(starts),3*n+20+components+len(starts)),
                  binding=(int(binding[17])+n,int(binding[19])),
                  ledger=(int(old_ledger[17]),int(old_ledger[19])))
    for name in ('route','composition','reset','binding','ledger'):
        directory = out/'wire'/name
        directory.mkdir(parents=True)
        proc = subprocess.run([sys.executable,'-m','tern',str(exporter),str(directory),str(out),name,
                               str(bundle/'composition.npy')], cwd=ROOT,
                              env={**os.environ,'TERN_NO_GPU':'1'}, capture_output=True,text=True,timeout=45)
        if proc.returncode: raise RuntimeError(proc.stdout+proc.stderr)
        kwargs = dict(feature_wires=np.load(directory/'feature_w.npy'),features=features,token_input=5) if name=='route' else {}
        meta = normalize(directory,out/(name+'.npy'),**kwargs)
        if (meta['inputs'],meta['outputs']) != shapes[name]:
            raise ValueError('retirement compiled interface differs: '+name)
        artifacts[name+'.npy'] = meta['sha256']
    sources = ['skill_route','skill_retired_composition','skill_retirement','skill_call_binding','actor_calls',
               'native_graph','skill_retirement_export']
    manifest = dict(format=FORMAT,version=1,session2_manifest_sha256=bundle_identity,
                    calls_manifest_sha256=calls_identity,vocabulary=vocabulary,capabilities=n,components=components,
                    available=available.tolist(),enabled=enabled.tolist(),max_calls=count,actors=actors,
                    artifacts=artifacts,sources={name+'.tern':file_sha256(ROOT/f'examples/wire/{name}.tern') for name in sources},
                    scope='unpromoted retirement controls; zero-retire equivalence and native adverse proof required',
                    histories='shared immutable components; private histories retained and never reset',
                    attempt='supplied retired MODEL opener remains observable and charged denied once; generated opener masked')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def verify_extension(directory, identity, bundle_identity, calls_identity):
    directory = Path(directory)
    if file_sha256(directory/'manifest.json') != identity:
        raise ValueError('retirement extension manifest identity differs')
    manifest = json.loads((directory/'manifest.json').read_text())
    if (manifest['format'] != FORMAT or manifest['version'] != 1 or
            manifest['session2_manifest_sha256'] != bundle_identity or manifest['calls_manifest_sha256'] != calls_identity):
        raise ValueError('retirement extension source profile differs')
    for name, digest in manifest['artifacts'].items():
        if file_sha256(_inside(directory, name)) != digest:
            raise ValueError('retirement extension dependency differs: '+name)
    return manifest
