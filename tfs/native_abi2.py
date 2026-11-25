"""Opt-in, deployment-verified guarded Session2 service (descriptor version 2).

This binds the full checkpoint/runtime identity but executes only the explicitly
admitted component. It does not claim model-selected routing or model execution.
Whole-package hashes are checked at deployment. Request checks reject changes to
any deployed file and rehash the executed operands. Execution uses private copies,
so a source replacement between checking and launch cannot change the operands.
The trust boundary is the owning OS user, not an adversary controlling that user.
"""
import copy
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from . import native_capability as NC
from . import native_result

SEMANTICS = 'guarded-session2-rpc-v1'
PERMISSION = 'authenticated-selected-component/v1'
EXPECTED = {'calc': (5, 1), 'sort': (9, 5)}


def validate_abi(d):
    a=d['abi']
    if a.get('fixture_only') or a.get('composition_semantics') != SEMANTICS or a.get('permission') != PERMISSION:
        raise ValueError('unsupported guarded service ABI')
    if a.get('permission_input') != 1 or a.get('input_cells') != 2 or a.get('core_outputs') != 20:
        raise ValueError('guarded permission contract differs')
    names={s['name'] for s in d['skills']}
    if set(a.get('component_bindings',{})) != names or set(a.get('result_projections',{})) != names:
        raise ValueError('guarded selected component/projection differs')
    for name in names:
        if a['component_bindings'][name] != list(EXPECTED.get(name,())):
            raise ValueError('guarded component/capability binding differs')
        p=a['result_projections'][name]
        if p.get('format')!='safe-base-result-v1' or Path(p['file']).name!=p['file']:
            raise ValueError('unsafe guarded result projection')


def _json(path): return json.loads(Path(path).read_text())
def _relative(name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts or str(p)!=name:
        raise ValueError('package path must be canonical and relative')
    return p


def export_projections(step, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    projections=native_result.export(step,output,standalone=True)
    (output/'projections.json').write_text(json.dumps(projections,sort_keys=True,indent=2)+'\n')
    return projections


def build_descriptor(step, package, artifacts, *, binary):
    step,package,artifacts=map(Path,(step,package,artifacts))
    schema=_json(step/'tools.json');runtime=schema['native_runtime']
    if _json(package/'tools.json')!=schema or runtime.get('required')!='skill-session-v2' or runtime.get('version')!=2:
        raise ValueError('checkpoint/package Session2 schema differs')
    bundle=package/_relative(runtime['bundle_dir']);calls=package/_relative(runtime['call_profile_dir'])
    if NC.file_hash(bundle/'manifest.json')!=runtime['bundle_manifest_sha256'] or NC.file_hash(calls/'manifest.json')!=runtime['call_manifest_sha256']:
        raise ValueError('pinned Session2/call manifest differs')
    manifest=_json(bundle/'manifest.json');cm=_json(calls/'manifest.json')
    if manifest['version']!=2 or manifest['vocabulary']!=schema['V'] or manifest['code_bits']!=18 or cm['session2_manifest_sha256']!=runtime['bundle_manifest_sha256']:
        raise ValueError('Session2 graph profile differs')
    files=[]
    def pin(scope,name,path,expected=None):
        hashed=NC.file_hash(path)
        if expected is not None and hashed!=expected:raise ValueError('deployed file hash differs: '+name)
        files.append(dict(scope=scope,name=name,sha256=hashed))
    for path in sorted(step.iterdir()):
        if path.is_file():pin('checkpoint',path.name,path)
    if not any(p['name'].endswith('.npy') for p in files):raise ValueError('checkpoint has no tensors')
    for name in ('cfg.npy','tokenizer.json','groups.npy','members.npy','padding.npy','window.npy','qlevels.npy','rope.npy','ropeint.npy','rope_glob.npy'):
        if not (step/name).is_file() and (step.parent/name).is_file():pin('checkpoint-parent',name,step.parent/name)
    for name in ('tools.json','tokenizer.json'):
        pin('package',name,package/name)
    if NC.file_hash(package/'tokenizer.json')!=runtime['tokenizer_sha256']:raise ValueError('tokenizer pin differs')
    for directory,m in ((bundle,manifest),(calls,cm)):
        pin('package',str((directory/'manifest.json').relative_to(package)),directory/'manifest.json')
        for name,expected in m['artifacts'].items():
            path=directory/_relative(name);pin('package',str(path.relative_to(package)),path,expected)
    projections=_json(artifacts/'projections.json');pin('service','projections.json',artifacts/'projections.json')
    if set(projections)!=set(EXPECTED):raise ValueError('both selected projections required')
    capacities=[];circuit_files={}
    for name,(component,capability) in EXPECTED.items():
        if manifest['components'][component]!=name or manifest['component_caps'][component]!=capability or manifest['core_widths'][component]!=20:
            raise ValueError('selected component identity differs')
        rel=f"{runtime['bundle_dir']}/components/{name}.npy";circuit_files[name]=rel
        graph=np.load(package/rel,mmap_mode='r',allow_pickle=False)
        if graph.dtype!=np.int64 or graph.ndim!=1 or tuple(graph[[0,7,17,19]])!=(2,schema['V'],2,20):
            raise ValueError('guarded graph ABI differs')
        capacities.append(int(graph[8]))
        projection=projections[name];filename=_relative(projection['file'])
        if filename.name!=str(filename):raise ValueError('projection must be local')
        pin('service',str(filename),artifacts/filename,projection['sha256'])
    root=Path(__file__).resolve().parent.parent
    for name in ('examples/skill_runtime.tern','examples/native_skill_rpc.tern','tfs/native_result.py','tfs/native_abi2.py','tfs/native_ttl.py','tfs/native_capability.py','tfs/native_numeric_service.py','tfs/actor_signed_provider.py','tfs/signed_bytes.py'):
        pin('runtime',name,root/name)
    pin('executable','native_skill_rpc',binary)
    files.sort(key=lambda p:(p['scope'],p['name']))
    scoped=lambda scope:[f for f in files if f['scope'] in scope]
    pins=dict(checkpoint_sha256=NC.digest(scoped(('checkpoint','checkpoint-parent'))),
        tokenizer_sha256=runtime['tokenizer_sha256'],schema_sha256=NC.file_hash(step/'tools.json'),
        circuits_sha256=NC.digest(scoped(('package','service'))),composition_sha256=manifest['artifacts']['composition.npy'],
        runtime_sha256=NC.digest(scoped(('runtime',))),executable_sha256=NC.file_hash(binary),
        bundle_manifest_sha256=runtime['bundle_manifest_sha256'],call_manifest_sha256=runtime['call_manifest_sha256'])
    abi=dict(artifact_version=2,composition_semantics=SEMANTICS,schema_sha256=pins['schema_sha256'],
        vocabulary=schema['V'],base_vocabulary=schema['v0'],components=list(EXPECTED),capacity=min(capacities),
        circuit_files=circuit_files,service_kind='explicit-single-circuit',provisional=True,
        ticket_layer='typed-rpc-host-transport',wire_protocol='ttl/0.1',payload_codec='native-token-ids/v1',
        external_actor_abi_sha256=None,external_actor_target_abi_sha256=NC.EXTERNAL_ACTOR_TARGET_ABI,
        external_actor_binding='explicit-provider-profile-required',result_projections=projections,
        permission=PERMISSION,permission_input=1,input_cells=2,core_outputs=20,
        component_bindings={k:list(v) for k,v in EXPECTED.items()})
    d=dict(protocol='native-skill',version=2,engine='compiled-skill-rpc',learned_delegation=False,
        abi=abi,abi_sha256=NC.digest(abi),pins=pins,tokenizer_sha256=pins['tokenizer_sha256'],
        identity_sha256=NC.digest(dict(pins=pins,abi=abi)),files=files,
        skills=[dict(name=k,evidence=[],certified=False) for k in EXPECTED])
    return NC.verify_descriptor(dict(d,descriptor_id=NC.digest(d)))


class Deployment:
    def __init__(self,descriptor,step,package,artifacts,binary):
        NC.verify_descriptor(descriptor)
        self.descriptor=copy.deepcopy(descriptor)
        root=Path(__file__).resolve().parent.parent
        bases={'checkpoint':Path(step),'checkpoint-parent':Path(step).parent,'package':Path(package),'service':Path(artifacts),'runtime':root}
        self.paths={ (f['scope'],f['name']):Path(binary) if f['scope']=='executable' else bases[f['scope']]/f['name'] for f in descriptor['files'] }
        self.stamps={k:self._stamp(p) for k,p in self.paths.items()}
        self.checkpoint=Path(step);self.names=sorted(p.name for p in self.checkpoint.iterdir() if p.is_file())
        expected=build_descriptor(step,package,artifacts,binary=binary)
        if descriptor!=expected:raise ValueError('deployment differs from descriptor')
        if any(self._stamp(p)!=self.stamps[k] for k,p in self.paths.items()):
            raise ValueError('deployment changed during verification')
        self.private=tempfile.TemporaryDirectory(prefix='tern-abi2-deployment-')
        self.copies={}
        selected={('executable','native_skill_rpc')}
        selected|={('package',f) for f in descriptor['abi']['circuit_files'].values()}
        selected|={('service',p['file']) for p in descriptor['abi']['result_projections'].values()}
        hashes={(f['scope'],f['name']):f['sha256'] for f in descriptor['files']}
        for i,key in enumerate(sorted(selected)):
            dst=Path(self.private.name)/str(i)
            dst.write_bytes(self.paths[key].read_bytes())
            if NC.file_hash(dst)!=hashes[key]:raise ValueError('operand changed while snapshotting')
            dst.chmod(0o500 if key[0]=='executable' else 0o400)
            self.copies[key]=(dst,hashes[key])
        self.check()

    @staticmethod
    def _stamp(p):
        s=p.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def check(self):
        if sorted(p.name for p in self.checkpoint.iterdir() if p.is_file())!=self.names:
            raise ValueError('checkpoint inventory changed')
        for key,p in self.paths.items():
            if self._stamp(p)!=self.stamps[key]:raise ValueError('deployed file changed: '+key[1])
        for key,(path,hashed) in self.copies.items():
            if NC.file_hash(path)!=hashed or NC.file_hash(self.paths[key])!=hashed:
                raise ValueError('executed operand changed')

    def operand(self,scope,name):return self.copies[(scope,name)][0]
    def close(self):self.private.cleanup()
