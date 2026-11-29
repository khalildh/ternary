"""Real HTTP byte-range transport and manifest hashes; no model download."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/webgpu_train'))
from downloads import describe_file, serve_file, serve_compressed_chunk, CHUNK_BYTES


def test_verified_file_ranges(tmp_path):
    p = tmp_path / 'weights.npy'
    data = bytes(range(256)) * (CHUNK_BYTES // 256 + 1)
    p.write_bytes(data)
    spec = describe_file(p)
    assert spec == dict(size=len(data), chunkBytes=CHUNK_BYTES,
                       sha256=[hashlib.sha256(data[:CHUNK_BYTES]).hexdigest(),
                               hashlib.sha256(data[CHUNK_BYTES:]).hexdigest()])
    class H(BaseHTTPRequestHandler):
        def do_GET(self): serve_file(self, p)
        def log_message(self, *args): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}/weights.npy'
    try:
        for span, expected, start in [('bytes=0-4194303', data[:CHUNK_BYTES], 0),
                                      ('bytes=4194304-99999999', data[CHUNK_BYTES:], CHUNK_BYTES),
                                      ('bytes=10-', data[10:], 10)]:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': span})) as r:
                assert r.status == 206
                assert r.headers['Content-Range'] == f'bytes {start}-{start+len(expected)-1}/{len(data)}'
                assert r.headers['Cross-Origin-Embedder-Policy'] == 'require-corp'
                assert r.read() == expected
        for span in ['bytes=99999999-', 'bytes=5-1', 'bytes=0-1,3-4', 'nonsense']:
            try: urllib.request.urlopen(urllib.request.Request(url, headers={'Range': span}))
            except urllib.error.HTTPError as e: assert e.code == 416
            else: raise AssertionError('invalid range accepted')
        assert urllib.request.urlopen(url).read() == data
    finally:
        server.shutdown();server.server_close();thread.join()


def test_compressed_checkpoint_chunks(tmp_path):
    import gzip
    p = tmp_path / 'weights.npy'
    data = bytes(range(256)) * (CHUNK_BYTES // 256 + 1)
    p.write_bytes(data)
    class H(BaseHTTPRequestHandler):
        def do_GET(self): serve_compressed_chunk(self, p, self.path[1:])
        def log_message(self, *args): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        for i in range(2):
            with urllib.request.urlopen(url + f'/{i}') as r:
                expected = data[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES]
                assert r.status == 200 and r.headers['Content-Encoding'] == 'gzip'
                assert r.headers['Content-Type'] == 'application/octet-stream'
                assert r.headers['X-Tern-Chunk-Range'] == f'bytes {i*CHUNK_BYTES}-{i*CHUNK_BYTES+len(expected)-1}/{len(data)}'
                assert gzip.decompress(r.read()) == expected
        for index in ('2', '-1', '', '0junk'):
            try: urllib.request.urlopen(url + '/' + index)
            except urllib.error.HTTPError as e: assert e.code == 416
            else: raise AssertionError('invalid chunk accepted')
        # The small compression cache must not serve bytes from an older file.
        p.write_bytes(b'changed source')
        with urllib.request.urlopen(url + '/0') as r:
            assert gzip.decompress(r.read()) == b'changed source'
    finally:
        server.shutdown();server.server_close();thread.join()
