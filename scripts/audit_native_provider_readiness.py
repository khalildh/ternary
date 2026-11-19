"""Read-only provider/actor/latent readiness inventory. Never enables a tool."""
import argparse
import json
from pathlib import Path

import numpy as np

from tfs.native import file_sha256


def audit(root, checkpoint, package):
    root, checkpoint, package = map(Path, (root, checkpoint, package))
    source = json.loads((checkpoint/'tools.json').read_text())
    components = []
    for name in ('fetch', 'fetch2', 'fetch3', 'dns', 'ask', 'msg'):
        path = package/'base'/f'{name}.npy'
        artifact = np.load(path, mmap_mode='r', allow_pickle=False)
        offset, heads = int(artifact[28]), int(artifact[3])
        virtual = artifact[offset:offset+heads].tolist() if offset > 0 else [0]*heads
        declared = next(row for row in source['tools'] if row['kind']==name)
        components.append(dict(kind=name, path=str(path), history_capacity=int(artifact[8]),
                               allow=declared.get('allow'), starts=declared.get('starts'),
                               virtual_page_capacities=virtual,
                               source_sha256=json.loads(path.with_suffix('.json').read_text())['sha256'],
                               ready_for_external_pages=bool(any(virtual))))
    config_path = checkpoint/'cfg.npy'
    if not config_path.exists():
        config_path = checkpoint.parent/'cfg.npy'
    cfg = np.load(config_path, allow_pickle=False)
    candidates = []
    # Explicit recursive scan includes ignored run/build artifacts.
    for search in (root/'runs', root/'build/stage1'):
        for path in sorted(search.rglob('latent/meta.npy')):
            directory = path.parent
            meta = np.load(path, allow_pickle=False)
            master = np.load(directory/'lat.npy', mmap_mode='r', allow_pickle=False)
            profile_path = directory.parent.parent/'dataset.profile.json'
            profile = json.loads(profile_path.read_text()) if profile_path.exists() else None
            record = dict(directory=str(directory), metadata=meta.tolist(), matrix_shape=list(master.shape),
                          nonzero_weights=int(np.count_nonzero(master)), matrix_values=np.unique(master).tolist(),
                          dimensions_compatible=bool(meta[4]==cfg[1] and 0<=meta[1]<cfg[2]),
                          exact_source_checkpoint_binding='not established by surviving cache metadata',
                          benefit='unestablished', files={p.name:file_sha256(p) for p in sorted(directory.glob('*')) if p.is_file()},
                          dataset_profile=profile)
            if profile:
                record['dataset_tokenizer_matches_current'] = profile['tokenizer_sha256']==file_sha256(checkpoint/'tokenizer.json')
            candidates.append(record)
    return dict(format='native-provider-readiness-v1', checkpoint=str(checkpoint), package=str(package),
                tokenizer_sha256=file_sha256(checkpoint/'tokenizer.json'), tools_sha256=file_sha256(checkpoint/'tools.json'),
                session_manifest_sha256=file_sha256(package/'session/manifest.json'), vocabulary=source['V'],
                provider_components=components, latent_candidates=candidates,
                checkpoint_has_latent=(checkpoint/'latent/meta.npy').exists(),
                enabled_by_audit=[], network_requests=0, model_calls=0,
                gaps=dict(web='Provider lifecycle, request capture, page repack/projector, DNS address handoff and same-ticket resume missing from current Session2.',
                          find='Local FIND enabled; provider-backed history needs exact source routing/observer proof.',
                          ask_msg='Actor bank/controller exists; legacy ask/msg needs compiled lifecycle mapping and actual child decoding, not supplied teacher replies.',
                          reason_more='Real trained D768 caches exist, but source checkpoint compatibility and benefit are unestablished; no current module attached.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.checkpoint, args.package)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(provider_pages=[(r['kind'],sum(r['virtual_page_capacities'])) for r in result['provider_components']],
                          latent_candidates=[(r['directory'],r['metadata'],r.get('dataset_tokenizer_matches_current')) for r in result['latent_candidates']])))


if __name__ == '__main__':
    main()
