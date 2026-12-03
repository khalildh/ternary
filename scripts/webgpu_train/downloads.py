"""Bounded HTTP ranges and content identities for resumable checkpoint staging."""
import hashlib
import gzip
from functools import lru_cache
import re

CHUNK_BYTES = 4 * 1024 * 1024


@lru_cache(maxsize=32)
def compressed_chunk(path, size, mtime_ns, index):
    # Metadata keys invalidate the bounded cache when the source changes.
    with path.open('rb') as source:
        source.seek(index * CHUNK_BYTES)
        return gzip.compress(source.read(CHUNK_BYTES), compresslevel=1, mtime=0)


def serve_compressed_chunk(handler, path, index):
    stat = path.stat()
    if not re.fullmatch(r'[0-9]{1,12}', index) or int(index) * CHUNK_BYTES >= stat.st_size:
        handler.send_error(416, 'Invalid checkpoint chunk')
        return
    index = int(index)
    start = index * CHUNK_BYTES
    end = min(start + CHUNK_BYTES, stat.st_size) - 1
    body = compressed_chunk(path, stat.st_size, stat.st_mtime_ns, index)
    handler.send_response(200)
    # Each URL is a complete chunk resource, so standard HTTP content coding
    # is unambiguous. The browser decodes before original-byte verification.
    handler.send_header('Content-Type', 'application/octet-stream')
    handler.send_header('Content-Encoding', 'gzip')
    handler.send_header('Content-Length', str(len(body)))
    handler.send_header('X-Tern-Chunk-Range', f'bytes {start}-{end}/{stat.st_size}')
    handler.send_header('Cache-Control', 'no-store, no-transform')
    handler.send_header('Cross-Origin-Opener-Policy', 'same-origin')
    handler.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
    handler.end_headers()
    try:
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        pass


def describe_file(path):
    with path.open('rb') as source:
        chunks = [hashlib.sha256(chunk).hexdigest()
                  for chunk in iter(lambda: source.read(CHUNK_BYTES), b'')]
    return dict(size=path.stat().st_size, chunkBytes=CHUNK_BYTES, sha256=chunks)


def serve_file(handler, path):
    size = path.stat().st_size
    start, end, status = 0, size - 1, 200
    request = handler.headers.get('Range')
    if request:
        match = re.fullmatch(r'bytes=(\d+)-(\d*)', request)
        if match:
            start = int(match[1])
            end = min(int(match[2]), size - 1) if match[2] else size - 1
        if not match or not 0 <= start <= end < size:
            handler.send_response(416)
            handler.send_header('Content-Range', f'bytes */{size}')
            handler.send_header('Content-Length', '0')
            handler.end_headers()
            return
        status = 206
    handler.send_response(status)
    handler.send_header('Content-Type', {'.html': 'text/html', '.js': 'text/javascript',
                        '.wasm': 'application/wasm'}.get(path.suffix, 'application/octet-stream'))
    handler.send_header('Content-Length', str(max(0, end - start + 1)))
    handler.send_header('Accept-Ranges', 'bytes')
    if status == 206:
        handler.send_header('Content-Range', f'bytes {start}-{end}/{size}')
    handler.send_header('Cache-Control', 'no-store, no-transform')
    handler.send_header('Cross-Origin-Opener-Policy', 'same-origin')
    handler.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
    handler.end_headers()
    try:
        with path.open('rb') as source:
            source.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk: break
                handler.wfile.write(chunk)
                remaining -= len(chunk)
    except (BrokenPipeError, ConnectionResetError):
        # The client retries the last unverified chunk after a disconnect.
        pass
