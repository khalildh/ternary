import json
from pathlib import Path

import pytest

from tfs import native_binding as B
from tfs import tools as TL
from tfs.native import file_sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return file_sha256(path)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source, rt, calls, fs = [tmp_path / name for name in ('source', 'runtime', 'calls', 'fs')]
    for d in (source, rt, calls, fs / 'source', source / 'tfs', source / 'calc', source / 'actor_descriptors'):
        d.mkdir(parents=True)
    for name in ('cfg.npy', 'tokenizer.json', 'E.npy', 'E.e.npy', 'E.u.npy', '0.qkv.ct.npy'):
        (source / name).write_bytes(('immutable:' + name).encode())
    for d in (fs / 'source', source / 'tfs', source / 'calc', source / 'actor_descriptors'):
        (d / 'weights.npy').write_bytes(str(d).encode())
    metadata = dict(v0=10, V=20, padding=[19], tools=[dict(kind='fs', lo=10, S=4, dir='tfs'),
                                                  dict(kind='calc', lo=14, S=5, dir='calc')])
    tools_pin = write(source / 'tools.json', metadata)
    fs_pin = write(fs / 'manifest.json', dict(field_codec='utf8-bytes-v2', path_bytes=64, capacity=1024,
        tokenizer_sha256=file_sha256(source / 'tokenizer.json'), graphs={'fs': 'fs-graph-pin'},
        token_lo=10, token_count=4, vocabulary=20))
    (rt / 'graph.npy').write_bytes(b'actual normalized graph')
    rt_pin = write(rt / 'manifest.json', dict(artifacts={'graph.npy': file_sha256(rt / 'graph.npy'),
        'canonical_fs/fs.npy': 'fs-graph-pin'}, vocabulary=20, components=['fs', 'calc'],
        enabled_native=['fs', 'calc'], additional_restricted_namespaces=[[19, 20]], available=[1, 1],
        interface_sha256='interface', registry_sha256='registry', canonical_fs_profile_sha256=fs_pin,
        fs_component=0))
    # Tiny test assets use their actual byte hash everywhere, as real packages do.
    (rt / 'canonical_fs').mkdir()
    (rt / 'canonical_fs/fs.npy').write_bytes(b'canonical graph')
    f = B.read_json(fs / 'manifest.json')
    f['graphs']['fs'] = file_sha256(rt / 'canonical_fs/fs.npy')
    fs_pin = write(fs / 'manifest.json', f)
    r = B.read_json(rt / 'manifest.json')
    r['canonical_fs_profile_sha256'] = fs_pin
    r['artifacts']['canonical_fs/fs.npy'] = f['graphs']['fs']
    rt_pin = write(rt / 'manifest.json', r)
    (calls / 'ledger.npy').write_bytes(b'ledger')
    calls_pin = write(calls / 'manifest.json', dict(artifacts={'ledger.npy': file_sha256(calls / 'ledger.npy')},
        session2_manifest_sha256=rt_pin, max_calls=4, enabled=[1, 1]))
    profile = dict(version=1, profile='local-native-v3', vocabulary=20, base_vocabulary=10,
        model_config_sha256=file_sha256(source / 'cfg.npy'), tokenizer_sha256=file_sha256(source / 'tokenizer.json'),
        interface_sha256='interface', registry_sha256='registry', component_order=['fs', 'calc'],
        enabled_capabilities=['fs', 'calc'], blocked_token_ranges=[[19, 20]],
        provenance=dict(parent_tools_sha256=tools_pin, canonical_fs_profile_sha256=fs_pin),
        runtime=dict(required='skill-session-v2', actor_executor=False, latent_executor=False,
            common_adapter=False, live_io=False, bundle_manifest_sha256=rt_pin,
            call_manifest_sha256=calls_pin, call_budget=4, private_tool_history=1024))
    profile['profile_sha256'] = B.digest(profile)
    op = tmp_path / 'operator.json'
    pin = write(op, profile)
    monkeypatch.setattr(B, 'check_model_headers', lambda *_: None)
    def check(raw, row, vocabulary, out, expected):
        assert (raw / 'weights.npy').read_bytes() == (fs / 'source/weights.npy').read_bytes()
        assert expected == f['graphs']['fs'] and vocabulary == 20
        out.write_bytes(b'validated re-export')
    monkeypatch.setattr(B, 'check_fs_source', check)
    return source, rt, calls, op, fs, tmp_path / 'bound', pin


def run(inputs):
    *paths, pin = inputs
    return B.bind(*paths, operator_sha256=pin)


def test_binding_preserves_state_and_resolves_locally(inputs, tmp_path):
    source, _, _, _, fs, out, _ = inputs
    before = B.inventory(source)
    receipt = run(inputs)
    assert B.verify(out) == receipt
    assert B.inventory(source) == before
    assert TL.weight_source(out) == (out / 'tool_sources').resolve()
    assert B.read_json(out / 'tools.json')['tools'][0]['path_slots'] == 64
    for name in ('E.npy', 'E.e.npy', 'E.u.npy', '0.qkv.ct.npy', 'tokenizer.json'):
        assert file_sha256(out / name) == before[name]
    assert (out / 'tool_sources/tfs/weights.npy').read_bytes() == (fs / 'source/weights.npy').read_bytes()
    assert not receipt['promoted'] and not receipt['trained']
    # Portability is tested after deleting all original fixture inputs.
    import shutil
    relocated = tmp_path / 'relocated'
    shutil.copytree(out, relocated)
    for p in inputs[:3] + (fs,):
        shutil.rmtree(p)
    B.verify(relocated)
    assert TL.weight_source(relocated) == (relocated / 'tool_sources').resolve()


def test_tamper_and_overwrite_rejected(inputs):
    run(inputs)
    with pytest.raises(FileExistsError):
        run(inputs)
    out = inputs[5]
    # Replace a hardlink rather than modifying a source inode.
    (out / 'E.npy').unlink()
    (out / 'E.npy').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory'):
        B.verify(out)


def test_failed_fs_reexport_leaves_unsealed_partial(inputs, monkeypatch):
    def fail(*_):
        raise ValueError('raw/native mismatch')
    monkeypatch.setattr(B, 'check_fs_source', fail)
    with pytest.raises(ValueError, match='raw/native'):
        run(inputs)
    out = inputs[5]
    assert (out / 'E.npy').exists()
    assert not (out / 'BOUND.sha256').exists()
    with pytest.raises(FileExistsError):
        run(inputs)


@pytest.mark.parametrize('case', ['pin', 'artifact', 'symlink', 'missing', 'nested', 'duplicate'])
def test_bad_inputs_rejected(inputs, case):
    args = list(inputs)
    source, rt, _, op, _, _, _ = inputs
    if case == 'pin':
        args[-1] = '0' * 64
    elif case == 'artifact':
        (rt / 'graph.npy').write_bytes(b'changed')
    elif case == 'symlink':
        (source / 'unexpected').symlink_to(op)
    elif case == 'missing':
        (source / 'calc/weights.npy').unlink()
        # Empty raw component trees are not valid prepared sources.
        (source / 'calc').rmdir()
    elif case == 'nested':
        args[5] = source / 'nested-output'
    else:
        op.write_text('{"version":1,"version":1}')
        args[-1] = file_sha256(op)
    with pytest.raises(ValueError):
        run(tuple(args))


@pytest.mark.parametrize('name', ['/abs', '../up', 'a/../b', 'a//b', './x', 'a\\b', 'x\x00'])
def test_unsafe_relative_names(name):
    with pytest.raises(ValueError):
        B.relative(name)
