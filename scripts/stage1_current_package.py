"""Rebuild every current component from an explicit, schema-identical source.

Sequential graph loading bounds CPU memory. Canonical FS is an explicit new
profile. The model checkpoint and original compiled directories stay immutable.
"""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

from tfs import tools
from tfs.actor_registry import catalog
from tfs.native import export_net, export_composition, file_sha256
from tfs.session2 import layouts, prepare, refresh_router
from tfs.skill_calls import prepare as calls
from stage1_fs_profile import prepare as filesystem
from tfs.skill_bind_adapter import prepare as binding


def export_components(step, source, out, capacity=1024):
    step, source, out = map(Path, (step, source, out))
    metadata = json.loads((step / 'tools.json').read_text())
    if json.loads((source / 'tools.json').read_text()) != metadata:
        raise ValueError('explicit compiled source differs from checkpoint tools schema')
    if out.exists() and any(out.iterdir()):
        raise ValueError('component export needs an empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    lite = layouts(metadata)
    records = []
    for tool, row in zip(lite.tools, metadata['tools']):
        print('exporting', tool.kind, flush=True)
        tool.load(source / row['dir'])
        identity = {p.name: file_sha256(p) for p in sorted((source / row['dir']).iterdir()) if p.is_file()}
        record = export_net(tool.net, out / (tool.kind + '.npy'), capacity=capacity, device_token=True)
        record.update(kind=tool.kind, file=tool.kind+'.npy', source_directory=str((source/row['dir']).resolve()),
                      source_files=identity, priority=tool.priority, mode=tools.mode(tool))
        records.append(record)
        stub = SimpleNamespace(deny_w=getattr(tool.net, 'deny_w', []))
        if hasattr(tool.net, 'active_w'): stub.active_w=tool.net.active_w
        tool.net = stub
        gc.collect()
    # Toolset construction sorts by priority, but checkpoint order is the sealed
    # artifact order: retain it explicitly (M5c appended bind after the old rows).
    ts = tools.Toolset(metadata['v0'], lite.tools, V=metadata['V'], padding=metadata.get('padding', []))
    ts.tools = lite.tools
    composition = export_composition(ts, out/'composition.npy', capacity)
    (out/'components.txt').write_text(''.join(row['kind']+'\n' for row in records))
    manifest = dict(version=2, vocabulary=metadata['V'], capacity=capacity, circuits=records,
                    composition=composition, checkpoint=str(step.resolve()), weight_source=str(source.resolve()),
                    source_tools_sha256=file_sha256(step/'tools.json'),
                    composition_semantics='source-isolated-v1',
                    scope='all current compiled artifacts; export is not workflow or model-policy evidence')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def build(step, source, out, capacity=1024):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    export_components(step,source,out/'base',capacity)
    filesystem(step,out/'fs',capacity=capacity,payload_limit=min(512,capacity-4))
    registry=out/'catalog.json';registry.write_text(json.dumps(catalog(),indent=2)+'\n')
    prepare(step,out/'base',out/'fs',registry,out/'session_unrestricted',weight_source=source)
    bundle=out/'session'
    refresh_router(out/'session_unrestricted',file_sha256(out/'session_unrestricted/manifest.json'),
                   registry,bundle,mask_unbound=True)
    calls(bundle,file_sha256(bundle/'manifest.json'),out/'calls',max_calls=32,actors=8)
    binding(bundle,file_sha256(bundle/'manifest.json'),out/'base',source,out/'binding')
    return dict(bundle=str(bundle.resolve()),bundle_sha256=file_sha256(bundle/'manifest.json'),
                calls=str((out/'calls').resolve()),calls_sha256=file_sha256(out/'calls/manifest.json'),
                binding=str((out/'binding').resolve()),binding_sha256=file_sha256(out/'binding/manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step');p.add_argument('source');p.add_argument('out')
    p.add_argument('--capacity',type=int,default=1024)
    a=p.parse_args()
    print(json.dumps(build(a.step,a.source,a.out,a.capacity),indent=2))
