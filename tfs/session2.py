"""Offline native Session2 bundle preparation with bounded artifact copying.

Model weights and checkpoint metadata are never mutated here. Existing compiled
feature tables are reused; no full-toolset Python callback tables are loaded.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import os
from types import SimpleNamespace

import numpy as np

from ternary.paths import ROOT
from . import tools as T
from .actor_artifact import normalize
from .artifact_control import composition_owner,guard_artifact,deny_namespaces
from .native import file_sha256,write_artifact
from .native_router import compile_router,start_features,boundary_readers
from .skill_control import CAPABILITY,compile_local,local_config
from .skill_abi import schema_sha256

LOCAL_NATIVE=('fs','calc','json','spell','big','sort','vm.execute','echo','sha','find','dictionary.lookup')


def layouts(metadata):
    """No Mk matrices, model weights or feature callbacks are instantiated."""
    tools=[T.KINDS[row['kind']](row['lo'],metadata['V'],**T._cfg(row),v0=metadata['v0']) for row in metadata['tools']]
    reserved=np.zeros(metadata['V'],np.int64)
    for tool in tools:reserved[list(tool.reserved())]=-1
    reserved[metadata.get('padding',[])]=-1
    result=SimpleNamespace(V=metadata['V'],nb=(metadata['V']-1).bit_length(),v0=metadata['v0'],tools=tools,M=reserved)
    result.get=lambda kind:next((tool for tool in tools if tool.kind==kind),None)
    for tool in tools:
        if hasattr(tool,'bind'):tool.bind(result)
    return result


def compile_wire(module,out,args=()):
    directory=Path(out).with_suffix('');directory.mkdir(parents=True,exist_ok=True)
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/f'examples/wire/{module}_export.tern'),
                           str(directory),*map(str,args)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    return normalize(directory,out)


def null_frontend(path):
    # Zero,-1,one constants followed by11 explicit inputs. Never enabled by router.
    event=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
    values=[0,-1,0,0,1,-1,0,-1,*event,-1]
    wire={0:0,-1:1,1:2}
    return write_artifact(path,wires=14,constants=[(0,0),(1,-1),(2,1)],inputs=list(range(3,14)),
                          outputs=[wire[value] for value in values],capacity=1,kind='disabled-native-frontend')


def verify_fs_profile(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    required={name+'.npy':digest for name,digest in manifest['graphs'].items()}
    required['config.npy']=manifest['config_sha256']
    required['codec/manifest.json']=manifest['codec_manifest_sha256']
    codec=json.loads((directory/'codec/manifest.json').read_text())
    required.update({'codec/'+name:digest for name,digest in codec['tables'].items()})
    for name,digest in required.items():
        if file_sha256(directory/name)!=digest:raise ValueError('canonical FS dependency hash differs: '+name)
    return required


def verify_bundle(directory,expected_manifest_sha256):
    """Check the caller's sealed identity and every runtime-loaded dependency."""
    directory=Path(directory).resolve()
    if file_sha256(directory/'manifest.json')!=expected_manifest_sha256:
        raise ValueError('Session2 manifest identity differs')
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        dependency=(directory/name).resolve()
        if directory not in dependency.parents or file_sha256(dependency)!=digest:
            raise ValueError('Session2 dependency hash/path differs: '+name)
    return manifest


def prepare(step,base_artifacts,fs_profile,catalog_file,out,*,enabled_native=LOCAL_NATIVE,plan_only=False,weight_source=None):
    step,base,fs,catalog_file,out=map(Path,(step,base_artifacts,fs_profile,catalog_file,out))
    metadata=json.loads((step/'tools.json').read_text())
    catalog=json.loads(catalog_file.read_text())
    canonical={key:value for key,value in catalog.items() if key!='sha256'}
    if hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=catalog['sha256']:
        raise ValueError('Session2 registry catalogue hash differs')
    fsmeta=json.loads((fs/'manifest.json').read_text());basemeta=json.loads((base/'manifest.json').read_text())
    names=(base/'components.txt').read_text().split()
    if names!=[row['kind'] for row in metadata['tools']] or basemeta['vocabulary']!=metadata['V']:
        raise ValueError('Session2 base component order/vocabulary differs')
    fsindex=names.index('fs')
    if fsmeta['vocabulary']!=metadata['V'] or fsmeta['component_id']!=fsindex or fsmeta['token_lo']!=metadata['tools'][fsindex]['lo']:
        raise ValueError('Session2 canonical FS replacement differs')
    if fsmeta['interface_sha256']!=schema_sha256():raise ValueError('Session2 FS interface differs')
    unknown=set(enabled_native)-set(LOCAL_NATIVE)
    if unknown:raise ValueError(f'provider/native frontends not implemented: {sorted(unknown)}')
    order=catalog['capability_order'];ncap=len(order)
    available=np.array([int(name in enabled_native) for name in order],np.int64)
    caps=np.array([catalog['component_capability'][name] for name in names],np.int64)
    source=T.weight_source(step,metadata) if weight_source is None else Path(weight_source).resolve()
    if json.loads((source/"tools.json").read_text()) != metadata:
        raise ValueError("Session2 explicit weight source schema differs from checkpoint")
    widths=[];components=[];unavailable=[]
    declared={row['kind']:row for row in basemeta['circuits']}
    for index,(name,row) in enumerate(zip(names,metadata['tools'])):
        artifact=base/(name+'.npy');head=np.load(artifact,mmap_mode='r')[:32]
        if head[7]!=metadata['V'] or head[17]!=1 or head[24]!=1:
            raise ValueError('Session2 component token feature interface differs: '+name)
        width=int(head[19]);widths.append(width)
        feature_file=source/row['dir']/'feat.txt'
        feature_names=feature_file.read_text().split()
        if len(feature_names)!=head[5]:raise ValueError('Session2 feature names differ: '+name)
        literal={}
        if name=='echo':
            labels=(source/row['dir']/'names.txt').read_text().split()
            wires=np.load(source/row['dir']/'names_w.npy')
            mapping=dict(zip(labels,map(int,wires)))
            if 'c_copy' not in mapping:raise ValueError('echo literal-copy signal missing')
            literal={'c_copy':mapping['c_copy']}
        if not available[caps[index]] and row['S']:
            unavailable.append((row['lo'],row['lo']+row['S']))
        components.append(dict(kind=name,source_sha256=declared[name]['sha256'],core_outputs=width,
                               feature_names_sha256=file_sha256(feature_file),literal_outputs=literal,
                               source_file=str(artifact),feature_names=feature_names))
    plan=dict(version=2,vocabulary=metadata['V'],code_bits=(metadata['V']-1).bit_length(),components=names,
              component_caps=caps.tolist(),enabled_native=list(enabled_native),available=available.tolist(),
              core_widths=widths,fs_component=fsindex,registry_sha256=catalog['sha256'],
              source_checkpoint=str(step.resolve()),source_weight_directory=str(source.resolve()),source_tools_sha256=file_sha256(step/'tools.json'),
              source_native_manifest_sha256=file_sha256(base/'manifest.json'),
              canonical_fs_profile_sha256=file_sha256(fs/'manifest.json'),
              unavailable_namespace_ranges=unavailable,interface_sha256=schema_sha256(),
              unsupported_native={name: ('operand observation/destination ownership adapter not installed' if name=='bind' else 'native lifecycle adapter not installed')
                                  for name in order if not available[catalog['capability_ids'][name]]},
              source_components=components,
              advertisement='separate proof-bound public allowlist; backend presence is not a capability claim')
    if plan_only:return plan
    if out.exists() and any(out.iterdir()):raise ValueError('Session2 preparation needs an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    verified_fs=verify_fs_profile(fs)
    # Keep the already-proven normal FS profile immutable; common span is a
    # separately pinned extension and does not rewrite its descriptor artifact.
    shutil.copytree(fs,out/'canonical_fs')
    component_files=[];copy_offsets=[];hashes={'canonical_fs/'+name:digest for name,digest in verified_fs.items()}
    for index,description in enumerate(components):
        if index==fsindex:
            component_files.append('canonical_fs/fs.npy');copy_offsets.append(widths[index])
            hashes['canonical_fs/fs.npy']=fsmeta['graphs']['fs']
            continue
        relative=f"components/{description['kind']}.npy"
        meta=guard_artifact(description['source_file'],out/relative,description['feature_names'],
                            expected_sha256=description['source_sha256'],code_bits=plan['code_bits'],
                            extra_outputs=description['literal_outputs'])
        hashes[relative]=meta['sha256'];component_files.append(relative)
        copy_offsets.append(next(iter(meta['interface']['extra_outputs'].values()),-1))
    comp=composition_owner(base/'composition.npy',out/'composition.npy',widths,vocabulary=metadata['V'],
                           code_bits=plan['code_bits'],expected_sha256=basemeta['composition']['sha256'],
                           unavailable_ranges=unavailable)
    hashes['composition.npy']=comp['sha256']
    lite=layouts(metadata)
    route=compile_router(out/'router',caps,available,start_features(lite,catalog),boundary_map=boundary_readers(lite,catalog))
    hashes['router/route.npy']=route['artifact_sha256']
    hashes['commit.npy']=compile_wire('skill_route_commit',out/'commit.npy')['sha256']
    hashes['common_span.npy']=compile_wire('skill_common_span',out/'common_span.npy',[fsmeta['token_lo'],64])['sha256']
    hashes['null.npy']=null_frontend(out/'null.npy')['sha256']
    controller_files=['null.npy']*ncap
    controller_components=[fsindex]*ncap
    for tool in lite.tools:
        name='fs' if tool.kind=='fs' else CAPABILITY.get(tool.kind)
        if name is None:continue
        cap=catalog['capability_ids'][name]
        if not available[cap]:continue
        component=names.index(tool.kind);controller_components[cap]=component
        if name=='fs':controller_files[cap]='canonical_fs/frontend.npy';continue
        config=local_config(tool,cap,list(catalog['operations'][name]))
        directory=out/f'controllers/{cap}'
        compiled=compile_local(config,directory)
        controller_files[cap]=f'controllers/{cap}/control.npy'
        hashes[controller_files[cap]]=compiled['artifact_sha256']
    np.save(out/'config.npy',np.array([2,metadata['V'],plan['code_bits'],len(names),ncap,fsindex],np.int64))
    arrays={'component_caps':caps,'core_widths':widths,'copy_outputs':copy_offsets,
            'controller_components':controller_components,'available':available}
    for name,values in arrays.items():np.save(out/(name+'.npy'),np.array(values,np.int64))
    (out/'component_files.txt').write_text('\n'.join(component_files)+'\n')
    (out/'controller_files.txt').write_text('\n'.join(controller_files)+'\n')
    (out/'components.txt').write_text('\n'.join(names)+'\n')
    for name in ['config.npy','component_files.txt','controller_files.txt','components.txt',
                 *(key+'.npy' for key in arrays)]:hashes[name]=file_sha256(out/name)
    plan.update(artifacts=hashes,router=route,composition=comp,
                scope='Session2 runtime bundle; combined native/full-model proofs required before promotion',
                common_span='atomic space4 int64 mirror; exact live actor/epoch/cap/op/ticket witness; no concurrent mutation',
                bos='one explicit MODEL BOS0/outer1 bootstrap before opaque actor task replay',
                model_advance='exactly once per external raw token; no LM advance on internal common replay')
    (out/'manifest.json').write_text(json.dumps(plan,indent=2)+'\n')
    return plan


def unbound_namespace_ranges(metadata,component_caps,enabled):
    """Deny every post-base ID not owned by an enabled native token protocol."""
    owned=np.zeros(metadata['V'],np.int8)
    if len(component_caps)!=len(metadata['tools']):raise ValueError('namespace component map differs')
    for row,cap in zip(metadata['tools'],component_caps):
        if not 0<=row['lo']<=row['lo']+row['S']<=metadata['V']:raise ValueError('namespace outside vocabulary')
        if enabled[cap]:owned[row['lo']:row['lo']+row['S']]=1
    denied=1-owned;denied[:metadata['v0']]=0
    delta=np.diff(np.r_[np.int8(0),denied,np.int8(0)])
    return list(zip(map(int,np.flatnonzero(delta==1)),map(int,np.flatnonzero(delta==-1))))


def refresh_router(bundle,identity,catalog_file,out,*,enabled=None,mask_unbound=False):
    """Create an immutable router revision, sharing unchanged files by hard link.

    Only the fresh router directory and top manifest are written. No linked
    dependency is mutated. Source and destination must share a filesystem.
    """
    bundle,out,catalog_file=map(Path,(bundle,out,catalog_file))
    old=verify_bundle(bundle,identity)
    if out.exists():raise ValueError('router revision requires a fresh directory')
    metadata_file=Path(old['source_checkpoint'])/'tools.json'
    if file_sha256(metadata_file)!=old['source_tools_sha256']:
        raise ValueError('router source layout metadata changed')
    catalog=json.loads(catalog_file.read_text())
    unsigned={key:value for key,value in catalog.items() if key!='sha256'}
    catalog_hash=hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if catalog_hash!=old['registry_sha256'] or catalog.get('sha256')!=catalog_hash:
        raise ValueError('router revision registry differs')
    available=np.array(old['available'],np.int64)
    restricted=available if enabled is None else np.array(enabled,np.int64)
    if restricted.shape!=available.shape or not np.isin(restricted,[0,1]).all() or (restricted>available).any():
        raise ValueError('router revision can restrict but cannot silently enable a capability')
    changed=bool((restricted!=available).any())
    metadata=json.loads(metadata_file.read_text())
    ranges=[(row['lo'],row['lo']+row['S']) for row,cap in zip(metadata['tools'],old['component_caps'])
            if row['S'] and available[cap] and not restricted[cap]]
    if mask_unbound:
        ranges=unbound_namespace_ranges(metadata,old['component_caps'],restricted)
        changed=True
    out.mkdir(parents=True)
    for source in bundle.rglob('*'):
        relative=source.relative_to(bundle)
        if not source.is_file() or relative.parts[0]=='router' or relative==Path('manifest.json'):continue
        if changed and relative in (Path('composition.npy'),Path('available.npy')):continue
        target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
        os.link(source,target)
    lite=layouts(metadata)
    route=compile_router(out/'router',old['component_caps'],restricted,start_features(lite,catalog),
                         boundary_map=boundary_readers(lite,catalog))
    updated={**old,'router':route,'artifacts':{**old['artifacts'],'router/route.npy':route['artifact_sha256']},
             'previous_router_profile_sha256':identity,
             'passive_boundary_routing':'explicit owner ARGS close to declared readers; no literal/opaque or output ownership',
             'scope':'router revision; inherited conformance stays historical until this profile is independently replayed'}
    if changed:
        composition=deny_namespaces(bundle/'composition.npy',out/'composition.npy',vocabulary=old['vocabulary'],
                                    expected_sha256=old['artifacts']['composition.npy'],ranges=ranges)
        np.save(out/'available.npy',restricted)
        updated.update(available=restricted.tolist(),composition=composition,
                       enabled_native=[name for name,bit in zip(catalog['capability_order'],restricted) if bit],
                       additional_restricted_namespaces=ranges,unbound_control_namespaces_masked=bool(mask_unbound))
        updated['artifacts']['composition.npy']=composition['sha256']
        updated['artifacts']['available.npy']=file_sha256(out/'available.npy')
        np.save(out/'blocked_ranges.npy',np.array(ranges,np.int64).reshape(-1,2))
        updated['artifacts']['blocked_ranges.npy']=file_sha256(out/'blocked_ranges.npy')
    (out/'manifest.json').write_text(json.dumps(updated,indent=2)+'\n')
    return updated
