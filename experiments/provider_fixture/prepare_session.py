"""Build a fresh, unadvertised DNS/HTTP fixture profile with exact source IDs.

Only web.fetch(fetch) and FIND are admitted. Internal DNS belongs to the same
web ticket. This is an explicit revision, never a mutation/enablement of the
ordinary local-tool package. Serving requires the protected-page lifecycle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs.actor_artifact import normalize
from tfs.artifact_control import composition_owner
from tfs.native import file_sha256
from tfs.native_router import compile_router,start_features,boundary_readers
from tfs.provider_capture import export as capture_export
from tfs.session2 import prepare,layouts,unbound_namespace_ranges,verify_bundle
from tfs.skill_calls import prepare as prepare_calls
from tfs.skill_control import export_config


def build(source, original, output):
    if os.environ.get('TERN_NO_GPU')!='1':
        raise ValueError('fixture preparation requires explicit GPU prohibition')
    source,original,output=map(Path,(source,original,output))
    if output.exists():raise ValueError('fixture package requires a fresh directory')
    plan=json.loads((source/'plan.json').read_text())
    if not plan['fixture_only'] or plan['origin']!='http://fixture.test':
        raise ValueError('undeclared provider fixture origin')
    metadata=json.loads((source/'weights/tools.json').read_text())
    catalog=json.loads((original/'catalog.json').read_text())
    web=catalog['capability_ids']['web.fetch']
    catalog['component_capability']['dns']=web
    catalog.pop('sha256',None)
    catalog['sha256']=hashlib.sha256(json.dumps(catalog,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    output.mkdir(parents=True)
    (output/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
    session=output/'session'
    record=prepare(source/'weights',source/'base',original/'fs',output/'catalog.json',session,
                   enabled_native=('find',),weight_source=source/'weights')
    lite=layouts(metadata)
    fetch=lite.get('fetch');http=lite.get('fetch3');dns=lite.get('dns')
    if not http.lay.compact:raise ValueError('fixture terminal requires compact pages')
    available=np.array(record['available'],np.int64);available[web]=1
    caps=np.array(record['component_caps'],np.int64)
    features=start_features(lite,catalog)
    # This bounded profile implements fetch only. No invented FOLLOW/NEXT
    # lifecycle; their MODEL proposals remain explicitly denied.
    features[http.lay.FOLLOW,:2]=-1
    features[fetch.lay.END,3]=web
    shutil.rmtree(session/'router')
    route=compile_router(session/'router',caps,available,features,
                         boundary_map=boundary_readers(lite,catalog))
    denied=unbound_namespace_ranges(metadata,caps,available)
    denied.extend((int(t),int(t)+1) for t in (http.lay.FOLLOW,http.lay.NEXT))
    base=json.loads((source/'base/manifest.json').read_text())
    composition=composition_owner(source/'base/composition.npy',session/'composition.npy',record['core_widths'],
        vocabulary=metadata['V'],code_bits=record['code_bits'],
        expected_sha256=base['composition']['sha256'],unavailable_ranges=denied)
    cfg=dict(lo=fetch.lo,size=fetch.S,capability_id=web,close=fetch.lay.END,mode=1,
             opens=[(fetch.lay.FETCH,0)],operators=[],errors=[fetch.lay.FAIL,fetch.lay.CUT])
    directory=session/'controllers'/str(web);directory.mkdir(parents=True)
    export_config(cfg,directory/'config.npy')
    wire=directory/'wire';wire.mkdir()
    command=[sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_provider_control_export.tern'),
             str(wire),str(directory/'config.npy'),str(http.lay.PCE)]
    subprocess.run(command,cwd=ROOT,env=os.environ,capture_output=True,text=True,check=True,timeout=60)
    front=normalize(wire,directory/'control.npy')
    files=(session/'controller_files.txt').read_text().split()
    files[web]=f'controllers/{web}/control.npy'
    (session/'controller_files.txt').write_text('\n'.join(files)+'\n')
    components=np.load(session/'controller_components.npy')
    components[web]=record['components'].index('fetch3')
    np.save(session/'controller_components.npy',components)
    np.save(session/'available.npy',available)
    record['artifacts'][files[web]]=front['sha256']
    for relative in ('router/route.npy','composition.npy','controller_files.txt','controller_components.npy','available.npy'):
        record['artifacts'][relative]=file_sha256(session/relative)
    record.update(available=available.tolist(),enabled_native=['web.fetch','find'],router=route,composition=composition,
                  unavailable_namespace_ranges=denied,
                  scope='unadvertised deterministic HTTP fixture; no model policy or real network proof',
                  provider_fixture=dict(origin=plan['origin'],source_plan_sha256=file_sha256(source/'plan.json'),
                    internal_dns_capability=web,standalone_dns=False,operations={'web.fetch':['fetch'],'find':['find']},
                    physical_transport='pinned opaque byte fixtures; protected actor/ticket/epoch ingress',
                    terminal_token=http.lay.PCE,unexpected_force_gap_error=108,available_for_serving=False))
    record['unsupported_native'].pop('web.fetch',None)
    (session/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    identity=file_sha256(session/'manifest.json')
    verify_bundle(session,identity)
    prepare_calls(session,identity,output/'calls',max_calls=8,actors=2)
    capture_export(output/'capture',dns.lay,http.lay,metadata['V'],web,maximum=512)
    physical=output/'physical';physical.mkdir()
    names=('context','validator','system','target','finish')
    for name in names:(physical/name).mkdir()
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_provider_fixture_export.tern'),
        str(physical),str(http.lay.PCE)],cwd=ROOT,env=os.environ,capture_output=True,text=True,check=True,timeout=120)
    physical_meta=dict(format='native-http-fixture-physical-v1',session_sha256=identity,
        calls_sha256=file_sha256(output/'calls/manifest.json'),artifacts={},
        fixture_only=True,network_requests=0,crypto_transport_verified=False,
        scope='actual compiled RunContext/actor controller; fixture supplies validated Result24 records')
    for name in names:
        physical_meta['artifacts'][name+'.npy']=normalize(physical/name,physical/(name+'.npy'))['sha256']
    physical_meta['artifacts']['config.npy']=file_sha256(physical/'config.npy')
    (physical/'manifest.json').write_text(json.dumps(physical_meta,indent=2)+'\n')
    return dict(session_sha256=identity,calls_sha256=file_sha256(output/'calls/manifest.json'),
                capture_sha256=file_sha256(output/'capture/manifest.json'),
                physical_sha256=file_sha256(physical/'manifest.json'),fixture_only=True,
                enabled_for_proof=['web.fetch(fetch)','find'],advertised_capabilities=[])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','original','output'):p.add_argument(name)
    a=p.parse_args();print(json.dumps(build(a.source,a.original,a.output)),flush=True)
