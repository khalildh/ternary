"""Actual Tern byte-window kernel, interpreted on CPU; no provider/model claim."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs import dns, fetch2

ROOT = Path(__file__).resolve().parents[1]
CPU_ENV = os.environ | {'TERN_NO_GPU':'1', 'TERN_DEVICE':'cpu'}


@pytest.mark.parametrize('protocol', [fetch2, dns])
def test_protected_byte_window_matches_existing_protocol_tape(tmp_path, protocol):
    # Includes NUL, UTF8, high bytes and literal control spelling; no token decode.
    payload = b'\x00\xff\xc3\xa9<|act_spawn|>\r\n'
    np.save(tmp_path/'payload.npy', np.frombuffer(payload, np.int8))
    output = tmp_path/'rows.npy'
    result = subprocess.run([sys.executable, '-m', 'tern',
        str(ROOT/'examples/skill_provider_tape_rows_probe.tern'), str(tmp_path/'payload.npy'),
        str(output), str(protocol.WIN[0]), str(protocol.WIN[1]), str(protocol.VB)],
        cwd=ROOT, env=CPU_ENV, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    reference = protocol.tape_entries([*payload, protocol.EOF])
    expected = np.array([[0, position, *window] for position, window in reference], np.int64)
    np.testing.assert_array_equal(np.load(output), expected)


def test_existing_http_weights_project_staged_bytes_exactly(tmp_path):
    from tfs.native import export_virtual_projector, export_net
    layout = fetch2.Layout(124, 70, [('ok', 1)])
    vocabulary = 124 + fetch2.S
    fetch2.export(tmp_path/'source', layout, vocabulary, ['http://fixture.test'])
    net = fetch2.Fetch2Net(tmp_path/'source', layout, vocabulary)
    metadata = export_virtual_projector(net, tmp_path/'projector.npy')
    payload = b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok'
    np.save(tmp_path/'payload.npy', np.frombuffer(payload, np.int8))
    output = tmp_path/'projected.npy'
    result = subprocess.run([sys.executable, '-m', 'tern',
        str(ROOT/'examples/skill_provider_tape_project_probe.tern'), str(tmp_path/'payload.npy'),
        str(tmp_path/'projector.npy'), str(output), str(fetch2.WIN[0]), str(fetch2.WIN[1]), str(fetch2.VB)],
        cwd=ROOT, env=CPU_ENV, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    entries = fetch2.tape_entries([*payload, fetch2.EOF])
    reference = []
    for mapping in metadata['head_map']:
        key, value = net.virtual_kv(net.heads[mapping['head']], entries)
        reference.extend([key, value])
    np.testing.assert_array_equal(np.load(output), np.concatenate(reference, axis=1))
    # Install those exact projections into actual normalized HTTP head caches.
    export_net(net, tmp_path/'engine.npy', capacity=1, virtual_capacity=66)
    maps = np.array([[m['head'], 0, m['key_offset'], m['value_offset'], 0]
                     for m in metadata['head_map']], np.int64)
    np.save(tmp_path/'maps.npy', maps)
    np.save(tmp_path/'port.npy', np.array([1,0,1,8,0,64,*fetch2.WIN,fetch2.VB,300,256], np.int64))
    installed = subprocess.run([sys.executable, '-m', 'tern',
        str(ROOT/'examples/skill_provider_tape_install_probe.tern'), str(tmp_path/'engine.npy'),
        str(tmp_path/'projector.npy'), str(tmp_path/'maps.npy'), str(tmp_path/'payload.npy'),
        str(tmp_path/'port.npy'), str(tmp_path/'installed')],
        cwd=ROOT, env=CPU_ENV, capture_output=True, text=True, timeout=90)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    artifact = np.load(tmp_path/'engine.npy', mmap_mode='r')
    cache = np.load(tmp_path/'installed.cache.npy')
    pages = np.load(tmp_path/'installed.pages.npy')
    projected = np.load(output)
    for mapping in metadata['head_map']:
        head = int(artifact[9]) + 13*mapping['head']
        kw, vw = int(artifact[head+1]), int(artifact[head+2])
        kp, vp = int(artifact[head+9]), int(artifact[head+10])
        np.testing.assert_array_equal(cache[kp+kw:kp+kw*(1+len(entries))].reshape(-1,kw),
            projected[:, mapping['key_offset']:mapping['key_offset']+kw])
        np.testing.assert_array_equal(cache[vp+vw:vp+vw*(1+len(entries))].reshape(-1,vw),
            projected[:, mapping['value_offset']:mapping['value_offset']+vw])
        assert pages[mapping['head']] == len(entries)


# Reuse the existing exported actor/physical/logical ledger fixture, not a
# Python implementation of admission. This is a compositional boundary proof.
from test_actor_provider_context import Replay
from tfs.actor_artifact import WireGraph
from tfs.actor_external import INTENT, RESULT


@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    directory = tmp_path_factory.mktemp('tape_provider_context')
    names = ('context', 'validator', 'system', 'ledger', 'binding', 'grant')
    for name in names:
        (directory/name).mkdir()
    result = subprocess.run([sys.executable, '-m', 'tern',
        str(ROOT/'examples/wire/actor_provider_fixture_export.tern'), str(directory)],
        cwd=ROOT, env=CPU_ENV, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return {name:WireGraph(directory/name) for name in names}, np.load(directory/'config.npy'), directory


def test_compiled_ingress_rejects_stale_scope_before_byte_tape_publication(graphs):
    payload = b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok'
    def issued(budget=300):
        replay = Replay(graphs)
        request = replay.intent(0, budget=budget)
        request[INTENT['reply_byte_limit']] = 64
        admitted = replay.step(1, intent=request)['intent']
        assert admitted[1] == 1
        scope = replay.scope(admitted)
        replay.step(7, scope=scope)
        return replay, scope, replay.result(admitted, length=len(payload))
    for field in ('actor_id', 'actor_epoch', 'ticket', 'run_nonce0'):
        replay, scope, result = issued()
        wrong = result.copy()
        wrong[RESULT[field]] += 1
        got = replay.step(2, result=wrong, tick=3)
        assert got['accepted'] == 0
        assert got['copy'].tolist() == [0, 0, 0]
    # An invalid arrival may quarantine its handle; never assume that the same
    # physical request is reusable afterward. Positive control has fresh state.
    limited, _, oversized = issued(budget=220)  # 188-byte signed overhead + body
    assert limited.step(2, result=oversized, tick=3)['accepted'] == 0
    replay, scope, result = issued()
    received = replay.step(2, result=result, tick=3)
    assert received['accepted'] == 1
    assert received['copy'].tolist() == [1, 0, len(payload)]
    view = replay.step(6, scope=scope, tick=3)['view']
    np.testing.assert_array_equal(view[1:7], scope)
    np.testing.assert_array_equal(view[7:], result)
    replay.step(5, scope=scope, tick=3)
    assert replay.step(6, scope=scope, tick=3)['view'][0] == 0
    assert replay.logical[1] == 2  # physical ACK did not issue another call
    assert replay.core[8] == 6  # no fabricated actor wake/application success
