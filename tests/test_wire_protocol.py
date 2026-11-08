"""Exact protocol circuits; Python supplies independent oracles and process fixtures."""
import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'examples/wire/protocol_net.tern'


def command(args):
    r = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture(scope='module')
def exe(tmp_path_factory):
    p = tmp_path_factory.mktemp('protocol') / 'run'
    command([sys.executable, '-m', 'tern.compiler', str(SOURCE), '-o', str(p)])
    return p


def evaluate(exe, tmp_path, kind, cap, rows):
    src, dst = tmp_path / 'in', tmp_path / 'out'
    src.write_text(''.join(' '.join(map(str, r)) + '\n' for r in rows))
    command([str(exe), 'run', kind, str(cap), str(src), str(dst)])
    return [[int(x) for x in row.split()] for row in dst.read_text().splitlines()]


def read_graph(path):
    lines = path.read_text().splitlines()
    assert lines[0].startswith('PROTOCOL_WEIGHTS_V1 ')
    n = int(lines[0].split()[1])
    ins, outs, constants, ops = [], [], [], []
    for line in lines[1:]:
        k, *s = line.split()
        a = list(map(int, s))
        if k == 'I': ins.append(a)
        elif k == 'O': outs.append(a[0])
        elif k == 'C': constants.append(a)
        elif k == 'R':
            w, depth, nl, ng, *terms = a
            assert len(terms) == nl + ng
            assert all((t if t >= 0 else -1-t) < w for t in terms)
            ops.append((depth, w, terms[:nl], terms[nl:]))
        else: raise AssertionError(k)
    return n, ins, outs, constants, ops


def generic(graph, row):
    """Only signed-trit sums/ReLU/multiply; no protocol semantic callbacks."""
    n, ins, outs, constants, ops = graph
    assert len(ins) == len(row)
    v = [0] * n
    for (w, lo, hi), x in zip(ins, row):
        assert lo <= x <= hi
        v[w] = x
    for w, x in constants: v[w] = x
    def total(ts): return sum(v[t] if t >= 0 else -v[-1-t] for t in ts)
    for _, w, left, gate in ops: v[w] = total(left) * max(total(gate), 0)
    return [v[w] for w in outs]


def checksum(data):
    data += b'\0' * (len(data) % 2)
    s = sum(struct.unpack('!' + 'H' * (len(data) // 2), data))
    while s >> 16: s = (s & 65535) + (s >> 16)
    return (~s) & 65535


@pytest.mark.parametrize('cap', [0, 1, 32, 1472])
def test_udp_exact_generated_and_received(exe, tmp_path, cap):
    rng = random.Random(718 + cap)
    rows, wants = [], []
    for i in range(80 if cap < 1472 else 12):
        n = rng.randint(0, cap)
        words = [rng.randrange(65536) for _ in range(6)]
        payload = bytes(rng.randrange(256) for _ in range(cap))
        length = n + 8
        pseudo = struct.pack('!4HBBH', *words[:4], 0, 17, length)
        base = struct.pack('!4H', *words[4:], length, 0)
        ck = checksum(pseudo + base + payload[:n]) or 65535
        received = [ck, 0, ck ^ 1][i % 3]
        declared = length if i % 4 else length + 1
        row = words + [n, declared, received] + list(payload)
        strict = int(declared == length and received == ck)
        optional = int(declared == length and received in (0, ck))
        header = struct.pack('!4H', *words[4:], length, ck)
        wants.append([ck, strict, optional, *header, *payload[:n], *bytes(cap-n)])
        rows.append(row)
    actual = evaluate(exe, tmp_path, 'udp4', cap, rows)
    assert actual == wants
    path = tmp_path / 'graph'
    command([str(exe), 'export', 'udp4', str(cap), str(path)])
    graph = read_graph(path)
    assert [generic(graph, row) for row in rows] == actual


def test_udp_computed_zero_transmitted_all_ones(exe, tmp_path):
    # Pseudoheader+header words sum to all ones: checksum would be zero.
    row = [0, 0, 0, 0, 65502, 0, 0, 8, 65535]
    out = evaluate(exe, tmp_path, 'udp4', 0, [row])[0]
    assert out[:3] == [65535, 1, 1]
    assert out[-2:] == [255, 255]


def tcp_row(st, event, *, now=0, seq=0, ack=0, plen=0, window=100, app=0, iss=0, rto=10):
    return [*st, event, now, seq, ack, plen, window, app, iss, rto-1]


def test_tcp_recurrent_coordination_wrap_ack_retransmit(exe, tmp_path):
    path = tmp_path / 'tcp.graph'
    command([str(exe), 'export', 'tcp', '0', str(path)])
    graph = read_graph(path)
    st = [0, 0, 0, 0, 0, 0, 0]
    rows, wants = [], []
    def step(event, want, **kw):
        nonlocal st
        row = tcp_row(st, event, **kw)
        out = generic(graph, row)
        assert out == want
        rows.append(row)
        wants.append(want)
        st = out[:7]
    step(1, [1, 4294967295, 0, 0, 0, 10, 0, 1, 0, 0, 0, 1], iss=4294967295)
    step(0, [1, 4294967295, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0], now=9)
    step(0, [1, 4294967295, 0, 0, 0, 20, 1, 0, 0, 1, 0, 1], now=10)
    step(2, [1, 4294967295, 0, 0, 0, 20, 1, 0, 0, 0, 0, 0], ack=1, seq=49)
    step(2, [2, 0, 0, 50, 4, 20, 1, 0, 0, 0, 1, 1], ack=0, seq=49, window=4)
    step(5, [2, 0, 0, 50, 4, 20, 1, 0, 0, 0, 0, 0], app=5)
    step(5, [2, 0, 4, 50, 4, 22, 1, 0, 1, 0, 0, 1], now=12, app=4)
    step(5, [2, 0, 4, 50, 4, 22, 1, 0, 0, 0, 0, 0], app=1)
    step(3, [2, 0, 4, 50, 4, 22, 1, 0, 0, 0, 0, 0], ack=5)
    step(3, [2, 0, 4, 50, 4, 22, 1, 0, 0, 0, 0, 0], ack=4294967295)
    step(3, [2, 2, 4, 50, 8, 24, 0, 0, 0, 0, 0, 1], now=14, ack=2, window=8)
    step(4, [2, 2, 4, 50, 8, 24, 0, 0, 0, 0, 1, 0], seq=51, plen=3)
    step(4, [2, 2, 4, 53, 8, 24, 0, 0, 0, 0, 1, 1], seq=50, plen=3)
    step(4, [2, 2, 4, 53, 8, 24, 0, 0, 0, 0, 1, 0], seq=50, plen=3)
    step(0, [2, 2, 4, 53, 8, 34, 1, 0, 0, 1, 0, 1], now=24)
    step(3, [2, 4, 4, 53, 0, 35, 0, 0, 0, 0, 0, 1], now=25, ack=4, window=0)
    step(5, [2, 4, 4, 53, 0, 35, 0, 0, 0, 0, 0, 0], app=1)
    step(0, [2, 4, 4, 53, 0, 35, 0, 0, 0, 0, 0, 0], now=100)
    assert evaluate(exe, tmp_path, 'tcp', 0, rows) == wants


@pytest.mark.parametrize('kind,cap', [('udp4', 3), ('tcp', 0)])
def test_interpreter_native_identical_weights(exe, tmp_path, kind, cap):
    a, b = tmp_path / 'native', tmp_path / 'interp'
    command([str(exe), 'export', kind, str(cap), str(a)])
    command([sys.executable, '-m', 'tern', str(SOURCE), 'export', kind, str(cap), str(b)])
    assert a.read_bytes() == b.read_bytes()


def native_artifact(graph, path, capacity):
    from tfs.native import write_artifact
    n, ins, outs, constants, ops = graph
    def terms(ts): return [(t, 1) if t >= 0 else (-1-t, -1) for t in ts]
    return write_artifact(path, wires=n, constants=constants, inputs=[r[0] for r in ins],
                          outputs=outs, capacity=capacity, kind='protocol',
                          operations=[(d, w, terms(l), terms(g)) for d, w, l, g in ops])


@pytest.mark.skipif(sys.platform != 'darwin', reason='Metal on macOS')
def test_udp_metal_exact_weights(exe, tmp_path):
    import os
    import numpy as np
    graph_path = tmp_path / 'udp.graph'
    command([str(exe), 'export', 'udp4', '32', str(graph_path)])
    graph = read_graph(graph_path)
    rng = random.Random(42)
    rows = [[rng.randint(lo, hi) for _, lo, hi in graph[1]] for _ in range(24)]
    expected = [generic(graph, row) for row in rows]
    artifact = tmp_path / 'udp.npy'
    native_artifact(graph, artifact, len(rows))
    np.save(tmp_path / 'tokens.npy', np.zeros(len(rows), np.int64))
    np.save(tmp_path / 'inputs.npy', np.array(rows, np.int64))
    binary = tmp_path / 'metal'
    command([sys.executable, '-m', 'tern.compiler', str(ROOT / 'examples/skill_run.tern'), '-o', str(binary)])
    r = subprocess.run([str(binary), str(artifact), str(tmp_path / 'tokens.npy'), str(tmp_path / 'out.npy'),
                        str(tmp_path / 'inputs.npy')], cwd=ROOT, text=True, capture_output=True, timeout=60,
                       env={**os.environ, 'TERN_DEVICE': 'gpu', 'TERN_GPU_LOG': '1'})
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'gpu' in r.stderr.lower() or 'metal' in r.stderr.lower()
    np.testing.assert_array_equal(np.load(tmp_path / 'out.npy'), expected)


@pytest.mark.skipif(sys.platform != 'darwin', reason='Metal on macOS')
def test_tcp_metal_state_feedback(exe, tmp_path):
    import os
    import numpy as np
    path = tmp_path / 'tcp.graph'
    command([str(exe), 'export', 'tcp', '0', str(path)])
    graph = read_graph(path)
    events = [dict(event=1, iss=4294967294), dict(event=0, now=10),
              dict(event=2, seq=4294967295, ack=4294967295, window=8),
              dict(event=5, app=6, now=11), dict(event=3, ack=6),
              dict(event=4, seq=0, plen=3), dict(event=0, now=21),
              dict(event=3, ack=5, now=22), dict(event=0, now=100)]
    st, rows, expected = [0]*7, [], []
    for kwargs in events:
        row = tcp_row(st, **kwargs)
        rows.append(row[7:])
        out = generic(graph, row)
        expected.append(out)
        st = out[:7]
    # Inputs here contain ONLY events. Next-state feedback occurs on device.
    np.save(tmp_path / 'events.npy', np.array(rows, np.int64))
    native_artifact(graph, tmp_path / 'tcp.npy', len(rows))
    binary = tmp_path / 'feedback'
    env = {**os.environ, 'TERN_PATH': str(ROOT / 'examples'), 'TERN_DEVICE': 'gpu', 'TERN_GPU_LOG': '1'}
    r = subprocess.run([sys.executable, '-m', 'tern.compiler',
                        str(ROOT / 'examples/wire/protocol_recurrent_gpu.tern'), '-o', str(binary)],
                       cwd=ROOT, env=env, text=True, capture_output=True, timeout=90)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([str(binary), str(tmp_path / 'tcp.npy'), str(tmp_path / 'events.npy'),
                        str(tmp_path / 'out.npy'), '7'], cwd=ROOT, env=env, text=True,
                       capture_output=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'gpu' in r.stderr.lower() or 'metal' in r.stderr.lower()
    np.testing.assert_array_equal(np.load(tmp_path / 'out.npy'), expected)


@pytest.fixture(scope='module')
def crypto_exe(tmp_path_factory):
    p = tmp_path_factory.mktemp('crypto') / 'run'
    command([sys.executable, '-m', 'tern.compiler',
             str(ROOT / 'examples/wire/protocol_crypto_net.tern'), '-o', str(p)])
    return p


def crypto_run(exe, tmp_path, mode, shape, rows):
    import os
    f = tmp_path / 'crypto_inputs'
    f.write_text(''.join((r.hex() or '-') + '\n' for r in rows))
    r = subprocess.run([str(exe), mode, *map(str, shape), str(f)], cwd=ROOT,
                       text=True, capture_output=True, timeout=90,
                       env={**os.environ, 'TERN_GC_MAX_MB': '4096'})
    assert r.returncode == 0, r.stdout + r.stderr
    return [bytes.fromhex(line) for line in r.stdout.splitlines()[:-1]]


@pytest.mark.parametrize('key,msg,want', [
    (b'\x0b'*20, b'Hi There', 'b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7'),
    (b'Jefe', b'what do ya want for nothing?', '5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843'),
    (b'\xaa'*131, b'Test Using Larger Than Block-Size Key - Hash Key First',
     '60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54'),
    (b'', b'', 'b613679a0814d9ec772f95d778c35fc5ff1697c493715653c6c712144292c5ad'),
])
def test_hmac_rfc4231_and_random(crypto_exe, tmp_path, key, msg, want):
    import hashlib
    import hmac
    rng = random.Random(99)
    rows = [key + msg]
    expected = [bytes.fromhex(want)]
    for _ in range(3):
        k = rng.randbytes(len(key))
        m = rng.randbytes(len(msg))
        rows.append(k + m)
        expected.append(hmac.digest(k, m, hashlib.sha256))
    assert crypto_run(crypto_exe, tmp_path, 'hmac', [len(key), len(msg)], rows) == expected


@pytest.mark.parametrize('empty_salt', [False, True])
def test_hkdf_rfc5869_complete_extract_expand(crypto_exe, tmp_path, empty_salt):
    # Published test cases1 and3; each42-byte output needs two expansion blocks.
    salt = b'' if empty_salt else bytes(range(13))
    ikm = b'\x0b'*22
    info = b'' if empty_salt else bytes(range(240,250))
    if empty_salt:
        prk = '19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04'
        okm = '8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8'
    else:
        prk = '077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5'
        okm = '3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865'
    out = crypto_run(crypto_exe, tmp_path, 'hkdf', [len(salt),len(ikm),len(info),42], [salt+ikm+info])
    assert out == [bytes.fromhex(prk+okm)]


def test_udp_receive_raw_header_and_truncation(exe, tmp_path):
    rng = random.Random(716)
    cap = 32
    rows, expected = [], []
    for i in range(96):
        words = [rng.randrange(65536) for _ in range(6)]
        payload = rng.randbytes(rng.randrange(cap+1))
        length = 8 + len(payload)
        pseudo = struct.pack('!4HBBH', *words[:4], 0, 17, length)
        header = struct.pack('!4H', *words[4:], length, 0)
        ck = checksum(pseudo + header + payload) or 65535
        header = struct.pack('!4H', *words[4:], length, ck)
        wire = header + payload
        case = i % 6
        actual = len(wire)
        strict, optional = 1, 1
        if case == 1:
            wire = wire[:6] + bytes(2) + wire[8:]
            ck = 0
            strict = 0
        elif case == 2:
            wire = wire[:6] + struct.pack('!H', ck ^ 2) + wire[8:]
            ck ^= 2
            strict = 0
            optional = int(ck == 0)
        elif case == 3:
            actual -= 1
            strict = optional = 0
        elif case == 4:
            actual = rng.randrange(8)
            strict = optional = 0
        elif case == 5:
            wire = wire[:4] + struct.pack('!H', length+1) + wire[6:]
            length += 1
            strict = optional = 0
        padding = rng.randbytes(cap+8-len(wire))
        rows.append([*words[:4], actual, *wire, *padding])
        expected.append([strict, optional, *words[4:], length, ck])
    assert evaluate(exe, tmp_path, 'udp4rx', cap, rows) == expected


@pytest.mark.skipif(sys.platform != 'darwin', reason='Metal on macOS')
def test_hmac_metal_published_vector(crypto_exe, tmp_path):
    import os
    import numpy as np
    graph_path = tmp_path / 'hmac.graph'
    r = subprocess.run([str(crypto_exe), 'hmacexport', '20', '8', str(graph_path)], cwd=ROOT,
                       env={**os.environ, 'TERN_GC_MAX_MB': '4096'}, text=True,
                       capture_output=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    graph = read_graph(graph_path)
    data = [bytes([11])*20 + b'Hi There', bytes(range(20))+b'GPU keys']
    bits = [[(b >> k) & 1 for b in row for k in range(8)] for row in data]
    import hashlib
    import hmac
    expected = np.array([list(hmac.digest(row[:20], row[20:], hashlib.sha256)) for row in data], np.int64)
    native_artifact(graph, tmp_path / 'hmac.npy', len(bits))
    np.save(tmp_path / 'tokens.npy', np.zeros(len(bits), np.int64))
    np.save(tmp_path / 'inputs.npy', np.array(bits, np.int64))
    binary = tmp_path / 'crypto_metal'
    command([sys.executable, '-m', 'tern.compiler', str(ROOT / 'examples/skill_run.tern'), '-o', str(binary)])
    r = subprocess.run([str(binary), str(tmp_path / 'hmac.npy'), str(tmp_path / 'tokens.npy'),
                        str(tmp_path / 'out.npy'), str(tmp_path / 'inputs.npy')], cwd=ROOT,
                       text=True, capture_output=True, timeout=60,
                       env={**os.environ, 'TERN_DEVICE': 'gpu', 'TERN_GPU_LOG': '1'})
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'gpu' in r.stderr.lower() or 'metal' in r.stderr.lower()
    np.testing.assert_array_equal(np.load(tmp_path / 'out.npy'), expected)


def label_reference(secret, label, context, length):
    import hashlib
    import hmac
    label = b'tls13 ' + label
    info = struct.pack('!HB', length, len(label)) + label + bytes([len(context)]) + context
    last, result = b'', b''
    for counter in range(1, (length+31)//32+1):
        last = hmac.digest(secret, last+info+bytes([counter]), hashlib.sha256)
        result += last
    return result[:length]


@pytest.mark.parametrize('label,context,length', [(b'derived', 32, 32), (b'key', 0, 32),
                                                (b'exporter', 32, 42)])
def test_tls_expand_label_rfc8448_and_random(crypto_exe, tmp_path, label, context, length):
    import hashlib
    secret = bytes.fromhex('33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a')
    ctx = hashlib.sha256(b'').digest() if context else b''
    rows = [secret+ctx]
    expected = [label_reference(secret, label, ctx, length)]
    if label == b'derived':
        assert expected[0].hex() == '6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba'
    rng = random.Random(8448)
    for _ in range(2):
        secret, ctx = rng.randbytes(32), rng.randbytes(context)
        rows.append(secret+ctx)
        expected.append(label_reference(secret, label, ctx, length))
    assert crypto_run(crypto_exe, tmp_path, 'label', [label.decode(), context, length], rows) == expected


@pytest.mark.parametrize('transcriptlen', [0, 89])
def test_tls_derive_secret_hashes_runtime_transcript(crypto_exe, tmp_path, transcriptlen):
    import hashlib
    secret = bytes.fromhex('33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a')
    rng = random.Random(8446)
    rows, expected = [], []
    for _ in range(3):
        transcript = rng.randbytes(transcriptlen)
        rows.append(secret+transcript)
        expected.append(label_reference(secret, b'derived', hashlib.sha256(transcript).digest(), 32))
        secret = rng.randbytes(32)
    if transcriptlen == 0:
        assert expected[0].hex() == '6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba'
    assert crypto_run(crypto_exe, tmp_path, 'derive', ['derived', transcriptlen], rows) == expected
