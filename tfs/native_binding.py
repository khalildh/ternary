"""Offline checkpoint packaging; inference and circuit execution remain in Tern.

This module only hashes, materializes and binds already-qualified assets. It
never changes a learned tensor, tokenizer, vocabulary or optimizer value.
"""
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil

from .native import file_sha256


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate JSON key: ' + key)
        out[key] = value
    return out


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_pairs)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def relative(name):
    if (not isinstance(name, str) or not name or '\\' in name or
            any(ord(c) < 32 for c in name) or
            any(p in ('', '.', '..') for p in name.split('/')) or
            PurePosixPath(name).is_absolute()):
        raise ValueError('unsafe relative package path: ' + repr(name))
    return name


def regular(root, name):
    path = Path(root)
    if path.is_symlink():
        raise ValueError('symlink package root')
    for part in relative(name).split('/'):
        path = path / part
        if path.is_symlink():
            raise ValueError('symlink package asset: ' + name)
    if not path.is_file():
        raise ValueError('missing regular package asset: ' + name)
    return path


def inventory(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('package root must be a real directory')
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('symlink in package: ' + str(path))
        if path.is_file():
            name = relative(path.relative_to(root).as_posix())
            result[name] = file_sha256(path)
        elif not path.is_dir():
            raise ValueError('nonregular package asset')
    return result


def materialize(source, target):
    """Hardlink immutable assets when possible; never chmod or edit their inode."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def copy_inventory(source, target, files):
    for name, expected in files.items():
        src = regular(source, name)
        if file_sha256(src) != expected:
            raise ValueError('source asset hash differs: ' + name)
        dst = Path(target) / name
        materialize(src, dst)
        if file_sha256(dst) != expected:
            raise ValueError('copied asset hash differs: ' + name)


def _json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def _bundle(root, expected):
    if file_sha256(regular(root, 'manifest.json')) != expected:
        raise ValueError('bundle manifest pin differs')
    value = read_json(Path(root) / 'manifest.json')
    files = value['artifacts']
    if not isinstance(files, dict) or not files:
        raise ValueError('empty bundle inventory')
    for name, pin in files.items():
        if file_sha256(regular(root, name)) != pin:
            raise ValueError('bundle asset pin differs: ' + name)
    return value, {**files, 'manifest.json': expected}


def check_fs_source(source, row, vocabulary, output, expected):
    """Bind raw FS weights to the actual proved normalized GPU graph."""
    from . import tools as TL
    from .feature_control import filesystem_controls
    from .native import export_net
    tool = TL.FsTool(row['lo'], vocabulary, path_slots=64, field_codec=TL.FS_CANONICAL_BYTES)
    tool.load(source)
    export_net(tool.net, output, capacity=1024, device_token=True,
               control_features=filesystem_controls(tool.net), extra_outputs=['d_copy'])
    if file_sha256(output) != expected:
        raise ValueError('raw FS source does not reproduce the pinned native graph')


def check_model_headers(source, profile):
    import numpy as np
    from grow import core as G
    from tern import intref_hybrid as H
    cfg = G.load_cfg(str(source))
    if (cfg.V != profile['vocabulary'] or cfg.D != profile['model']['D'] or
            cfg.NL != profile['model']['layers']):
        raise ValueError('model configuration differs from operator profile')
    expected = [(name + '.npy', (rows, cols), np.dtype('int16'))
                for name, rows, cols in H.mat_names(cfg)]
    expected += [(name + '.e.npy', (rows,), np.dtype('int64'))
                 for name, rows, _ in H.mat_names(cfg)]
    expected += [(name + '.npy', (cfg.D,), np.dtype('int64')) for name in H.gain_names(cfg)]
    if cfg.NG:
        expected.append(('groups.npy', (cfg.V,), np.dtype('int64')))
    for name, shape, dtype in expected:
        value = np.load(regular(source, name), mmap_mode='r', allow_pickle=False)
        if value.shape != shape or value.dtype != dtype:
            raise ValueError('model array header differs: ' + name)


def bind(source, runtime, calls, operator, canonical_fs, output, *, operator_sha256):
    """Create a fresh flat checkpoint with relative, fully inventoried assets.

    The independently reviewed operator file is the trust root. A failed
    materialization stays unsealed for inspection; an existing output is refused.
    """
    from . import tools as TL
    source, runtime, calls, operator, canonical_fs, output = map(
        Path, (source, runtime, calls, operator, canonical_fs, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for root in (source, runtime, calls, canonical_fs):
        if output.resolve().is_relative_to(root.resolve()):
            raise ValueError('output must be outside every input tree')
    if operator.is_symlink():
        raise ValueError('symlink operator profile')
    if file_sha256(operator) != operator_sha256:
        raise ValueError('operator profile raw pin differs')
    profile = read_json(operator)
    if (profile.get('profile') != 'local-native-v3' or profile.get('version') != 1 or
            digest({k: v for k, v in profile.items() if k != 'profile_sha256'}) != profile['profile_sha256']):
        raise ValueError('operator profile identity differs')
    pr = profile['runtime']
    if pr['required'] != 'skill-session-v2' or any(pr[k] is not False for k in
            ('actor_executor', 'latent_executor', 'common_adapter', 'live_io')):
        raise ValueError('unsupported operator execution profile')
    metadata = read_json(regular(source, 'tools.json'))
    for name, pin in (('cfg.npy', profile['model_config_sha256']),
                      ('tokenizer.json', profile['tokenizer_sha256']),
                      ('tools.json', profile['provenance']['parent_tools_sha256'])):
        if file_sha256(regular(source, name)) != pin:
            raise ValueError('parent identity differs: ' + name)
    if metadata['V'] != profile['vocabulary'] or metadata['v0'] != profile['base_vocabulary']:
        raise ValueError('parent vocabulary differs')
    check_model_headers(source, profile)
    rt, rt_files = _bundle(runtime, pr['bundle_manifest_sha256'])
    ca, ca_files = _bundle(calls, pr['call_manifest_sha256'])
    for name in ('interface_sha256', 'registry_sha256'):
        if rt[name] != profile[name]:
            raise ValueError('runtime interface or registry differs')
    if (rt['vocabulary'] != metadata['V'] or rt['components'] != profile['component_order'] or
            rt['enabled_native'] != profile['enabled_capabilities'] or
            rt['additional_restricted_namespaces'] != profile['blocked_token_ranges'] or
            ca['session2_manifest_sha256'] != pr['bundle_manifest_sha256'] or
            ca['max_calls'] != pr['call_budget'] or ca['enabled'] != rt['available']):
        raise ValueError('runtime/call/operator binding differs')
    fs_pin = profile['provenance']['canonical_fs_profile_sha256']
    if (file_sha256(regular(canonical_fs, 'manifest.json')) != fs_pin or
            rt['canonical_fs_profile_sha256'] != fs_pin):
        raise ValueError('canonical FS profile differs')
    fs = read_json(canonical_fs / 'manifest.json')
    if (fs['field_codec'] != 'utf8-bytes-v2' or fs['path_bytes'] != 64 or
            fs['capacity'] != pr['private_tool_history'] or fs['tokenizer_sha256'] != profile['tokenizer_sha256'] or
            fs['graphs']['fs'] != rt['artifacts']['canonical_fs/fs.npy']):
        raise ValueError('canonical FS graph/profile differs')
    rows = [(i, r) for i, r in enumerate(metadata['tools']) if r['kind'] == 'fs']
    if len(rows) != 1:
        raise ValueError('exactly one filesystem required')
    index, row = rows[0]
    if (index != rt['fs_component'] or row['lo'] != fs['token_lo'] or row['S'] != fs['token_count'] or
            fs['vocabulary'] != metadata['V']):
        raise ValueError('FS token/component layout differs')
    old_files = inventory(source)
    raw = TL.weight_source(source, metadata)
    raw_sources = {}
    for entry in metadata['tools']:
        name = relative(entry['dir'])
        if name in raw_sources:
            raise ValueError('duplicate raw component directory')
        root = canonical_fs / 'source' if entry['kind'] == 'fs' else raw / name
        files = inventory(root)
        if not files:
            raise ValueError('empty raw component source: ' + name)
        raw_sources[name] = (root, files)
    reserved = {'native_session', 'native_calls', 'tool_sources', 'operator_profile.json', 'canonical_fs_profile.json',
                'native_binding.json', 'BOUND.sha256'}
    if any(p.split('/')[0] in reserved for p in old_files):
        raise ValueError('source is already bound or uses reserved package paths')
    output.mkdir(parents=True)
    # Keep every root state/metadata file unchanged except the explicit tool binding.
    root_files = {n: h for n, h in old_files.items() if '/' not in n and n not in ('tools.json', 'native_bundle.json')}
    copy_inventory(source, output, root_files)
    tool_dirs = {r['dir'] for r in metadata['tools']}
    auxiliary = {n: h for n, h in old_files.items() if '/' in n and n.split('/')[0] not in tool_dirs}
    copy_inventory(source, output, auxiliary)
    copy_inventory(runtime, output / 'native_session', rt_files)
    copy_inventory(calls, output / 'native_calls', ca_files)
    materialize(operator, output / 'operator_profile.json')
    materialize(canonical_fs / 'manifest.json', output / 'canonical_fs_profile.json')
    materialize(canonical_fs / 'manifest.json', output / 'native_session/canonical_fs/manifest.json')
    for name, (root, files) in raw_sources.items():
        copy_inventory(root, output / 'tool_sources' / name, files)
    proposed = copy.deepcopy(metadata)
    proposed['tools'][index].update(path_slots=64, field_codec='utf8-bytes-v2')
    proposed['native_runtime'] = dict(version=2, required='skill-session-v2', profile='local-native-v3',
        bundle_dir='native_session', bundle_manifest_sha256=pr['bundle_manifest_sha256'],
        interface_sha256=profile['interface_sha256'], registry_sha256=profile['registry_sha256'],
        tokenizer_sha256=profile['tokenizer_sha256'], capability_profile_sha256=profile['profile_sha256'],
        capability_profile_file='operator_profile.json', call_profile_dir='native_calls',
        call_manifest_sha256=pr['call_manifest_sha256'], canonical_fs_profile_sha256=fs_pin)
    _json(output / 'tools.json', proposed)
    _json(output / 'tool_sources/tools.json', proposed)
    _json(output / 'native_bundle.json', dict(version=1, tool_weights='tool_sources'))
    check_fs_source(output / 'tool_sources' / row['dir'], row, metadata['V'],
                    output / 'fs_source_reexport.npy', fs['graphs']['fs'])
    (output / 'fs_source_reexport.npy').unlink()
    (output / 'fs_source_reexport.json').unlink(missing_ok=True)
    if TL.weight_source(output, proposed) != (output / 'tool_sources').resolve():
        raise ValueError('materialized raw sources do not resolve locally')
    if inventory(source) != old_files:
        raise ValueError('source changed during binding')
    files = inventory(output)
    for name, pin in {**root_files, **auxiliary}.items():
        if files[name] != pin:
            raise ValueError('preserved checkpoint bytes differ')
    receipt = dict(version=1, kind='self-contained-local-native-v3-checkpoint',
        source_checkpoint=str(source.resolve()), source_inventory_sha256=digest(old_files),
        source_tools_sha256=old_files['tools.json'], operator_file_sha256=operator_sha256,
        operator_profile_sha256=profile['profile_sha256'], files=files,
        preserved_files={**root_files, **auxiliary},
        raw_components={name: digest(files) for name, (_, files) in raw_sources.items()},
        fs_transition=dict(old=row, new=proposed['tools'][index], raw_native_graph_exact=True),
        learned_weights_modified=False, optimizer_modified=False, token_ids_unchanged=True,
        trained=False, promoted=False, actors=False, latent_serving=False, common=False, live_io=False)
    _json(output / 'native_binding.json', receipt)
    (output / 'BOUND.sha256').write_text(file_sha256(output / 'native_binding.json') + '\n')
    return receipt


def verify(output):
    """Verify the sealed self-contained inventory without loading model tensors."""
    output = Path(output)
    pin = regular(output, 'BOUND.sha256').read_text().strip()
    if file_sha256(regular(output, 'native_binding.json')) != pin:
        raise ValueError('package seal differs')
    value = read_json(output / 'native_binding.json')
    files = inventory(output)
    del files['native_binding.json'], files['BOUND.sha256']
    if files != value['files']:
        raise ValueError('package inventory differs')
    return value
