"""Prepare an isolated HTTP fixture source with original token IDs.

Offline graph compilation only; no sockets, model execution or availability flip.
Each component can be compiled in a separate process to bound resident memory.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil

from tfs import tools
from tfs.native import export_net, export_virtual_projector, file_sha256

NETWORK = ('fetch', 'fetch2', 'fetch3', 'fetch3_mask', 'dns')
ORIGIN = 'http://fixture.test'


def initialize(checkpoint, package, out):
    checkpoint, package, out = map(Path, (checkpoint, package, out))
    if out.exists():
        raise ValueError('fixture source requires a fresh directory')
    manifest = json.loads((package/'session/manifest.json').read_text())
    source = Path(manifest['source_weight_directory'])
    original = json.loads((checkpoint/'tools.json').read_text())
    if file_sha256(checkpoint/'tools.json') != manifest['source_tools_sha256']:
        raise ValueError('source checkpoint differs from package')
    metadata = copy.deepcopy(original)
    for row in metadata['tools']:
        if row['kind'] in NETWORK:
            row['allow'] = [ORIGIN]
            if row['kind'].startswith('fetch3'):
                row['starts'] = [ORIGIN+'/']
    out.mkdir(parents=True)
    weights = out/'weights'
    weights.mkdir()
    (weights/'tools.json').write_text(json.dumps(metadata, sort_keys=True)+'\n')
    shutil.copy2(checkpoint/'tokenizer.json', weights/'tokenizer.json')
    for row in original['tools']:
        if row['kind'] not in NETWORK:
            shutil.copytree(source/row['dir'], weights/row['dir'], copy_function=os.link)
    base = out/'base'
    base.mkdir()
    for path in (package/'base').iterdir():
        if path.is_file() and path.stem not in NETWORK and path.name != 'manifest.json':
            os.link(path, base/path.name)
    (out/'source_base_manifest.json').write_text((package/'base/manifest.json').read_text())
    plan = dict(format='native-http-fixture-source-v1', source_checkpoint=str(checkpoint.resolve()),
                source_package=str(package.resolve()), source_tools_sha256=file_sha256(checkpoint/'tools.json'),
                modified_tools_sha256=file_sha256(weights/'tools.json'),
                tokenizer_sha256=file_sha256(checkpoint/'tokenizer.json'),
                origin=ORIGIN, fixture_only=True, network_requests=0, enabled_capabilities=[],
                changed_components=list(NETWORK), vocabulary=metadata['V'], token_ids_unchanged=True,
                scope='unadvertised source operands; lifecycle/session validation still required')
    (out/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    return plan


def component(out, kind, history=1024, payload=512):
    if kind not in NETWORK:
        raise ValueError('only the declared provider components may be recompiled')
    out = Path(out)
    metadata = json.loads((out/'weights/tools.json').read_text())
    row = next(r for r in metadata['tools'] if r['kind']==kind)
    tool = tools.KINDS[kind](row['lo'], metadata['V'], **tools._cfg(row), v0=metadata['v0'])
    directory = out/'weights'/row['dir']
    if directory.exists():
        raise ValueError('component source already exists; inspect/quarantine partial output explicitly')
    log = tool.export(directory)
    (out/(kind+'.export.log')).write_text(log)
    tool.load(directory)
    record = export_net(tool.net, out/'base'/f'{kind}.npy', capacity=history,
                        device_token=True, virtual_capacity=payload+2)
    record.update(kind=kind, file=kind+'.npy', source_directory=str(directory.resolve()),
                  source_files={p.name:file_sha256(p) for p in directory.iterdir() if p.is_file()},
                  priority=tool.priority, mode=tools.mode(tool))
    (out/(kind+'.record.json')).write_text(json.dumps(record, indent=2)+'\n')
    projection = export_virtual_projector(tool.net, out/'projectors'/f'{kind}.npy')
    # Only source preparation; no Session2 provider availability can be inferred.
    return dict(kind=kind, artifact_sha256=record['sha256'],
                projector_sha256=projection['sha256'] if projection else None,
                history_capacity=history, virtual_payload_capacity=payload)


def seal(out):
    out = Path(out)
    old = json.loads((out/'source_base_manifest.json').read_text())
    rows = {kind:json.loads((out/(kind+'.record.json')).read_text()) for kind in NETWORK}
    old['circuits'] = [rows.get(r['kind'], r) for r in old['circuits']]
    old.update(checkpoint=str((out/'weights').resolve()), weight_source=str((out/'weights').resolve()),
               source_tools_sha256=file_sha256(out/'weights/tools.json'),
               scope='HTTP-only fixed-response fixture source; no provider lifecycle enabled')
    (out/'base/manifest.json').write_text(json.dumps(old, indent=2)+'\n')
    return file_sha256(out/'base/manifest.json')


def main():
    if os.environ.get('TERN_NO_GPU') != '1':
        raise ValueError('offline provider source preparation requires explicit GPU prohibition')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init')
    for name in ('checkpoint', 'package', 'out'):
        init.add_argument(name)
    build = sub.add_parser('component')
    build.add_argument('out');build.add_argument('kind', choices=NETWORK)
    end = sub.add_parser('seal');end.add_argument('out')
    args = parser.parse_args()
    if args.command == 'init':
        result = initialize(args.checkpoint, args.package, args.out)
    elif args.command == 'component':
        result = component(args.out, args.kind)
    else:
        result = seal(args.out)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
