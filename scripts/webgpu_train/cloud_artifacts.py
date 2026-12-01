"""Bounded, content-addressed artifacts over a private key/value store.

The Modal adapter uses a named Dict (items expire after seven inactive days).
Immutable model inputs remain in the image. This stores submitted uploads,
verification receipts and approved checkpoints without a billable Volume.
It does not decide whether any model update is valid or approved.
"""
import hashlib
import json
import time
from pathlib import Path, PurePosixPath

CHUNK_BYTES = 4 << 20
MAX_BYTES = 4 << 30
MAX_FILES = 4096
MAX_MANIFEST = 4 << 20


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def relative(name):
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or
            '\\' in name or any(p in ('', '.', '..') for p in name.split('/'))):
        raise ValueError('invalid artifact path')
    return path


def pin(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid artifact pin')
    return value


class Artifacts:
    def __init__(self, store, prefix, *, max_bytes=MAX_BYTES):
        if not isinstance(prefix, str) or not prefix or len(prefix) > 128:
            raise ValueError('invalid artifact namespace')
        if type(max_bytes) is not int or not 0 < max_bytes <= MAX_BYTES:
            raise ValueError('invalid artifact budget')
        self.store, self.prefix, self.max_bytes = store, prefix, max_bytes
        self.written = set()
        self.refresh_at = time.monotonic() + 3600

    def key(self, kind, sha):
        return self.prefix + '/' + kind + '/' + pin(sha)

    def put_bytes(self, data):
        if not isinstance(data, bytes) or len(data) > CHUNK_BYTES:
            raise ValueError('artifact chunk exceeds budget')
        sha = digest(data)
        # The service can outlive the store's seven-day inactivity retention.
        # Periodically rewrite reused chunks and bound the in-process cache.
        now = time.monotonic()
        if now >= self.refresh_at:
            self.written.clear()
            self.refresh_at = now + 3600
        if sha not in self.written:
            self.store[self.key('chunk', sha)] = data
            self.written.add(sha)
        return sha

    def save(self, root):
        root = Path(root)
        if not root.is_dir() or root.is_symlink():
            raise ValueError('artifact root must be a directory')
        paths = sorted(root.rglob('*'))
        if any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in paths):
            raise ValueError('artifact links and special files are forbidden')
        files = [p for p in paths if p.is_file()]
        if len(files) > MAX_FILES or sum(p.stat().st_size for p in files) > self.max_bytes:
            raise ValueError('artifact inventory exceeds budget')
        rows, total = {}, 0
        for path in files:
            name = path.relative_to(root).as_posix(); relative(name)
            chunks, size, whole = [], 0, hashlib.sha256()
            with path.open('rb') as stream:
                for data in iter(lambda: stream.read(CHUNK_BYTES), b''):
                    size += len(data); total += len(data)
                    if total > self.max_bytes:
                        raise ValueError('artifact changed beyond budget while reading')
                    whole.update(data); chunks.append(self.put_bytes(data))
            rows[name] = dict(size=size, sha256=whole.hexdigest(), chunks=chunks)
        manifest = dict(format='tern-cloud-artifacts-v1', files=rows, bytes=total)
        raw = canonical(manifest)
        if len(raw) > MAX_MANIFEST:
            raise ValueError('artifact manifest exceeds budget')
        sha = digest(raw)
        # Publish only after every referenced chunk has been durably stored.
        self.store[self.key('manifest', sha)] = raw
        return sha

    def manifest(self, sha):
        raw = self.store[self.key('manifest', sha)]
        if not isinstance(raw, bytes) or len(raw) > MAX_MANIFEST or digest(raw) != sha:
            raise ValueError('artifact manifest differs from pin')
        manifest = json.loads(raw)
        files = manifest.get('files')
        if manifest.get('format') != 'tern-cloud-artifacts-v1' or not isinstance(files, dict) or len(files) > MAX_FILES:
            raise ValueError('invalid artifact inventory')
        total = 0
        for name, row in files.items():
            relative(name)
            size, chunks = row['size'], row['chunks']; pin(row['sha256'])
            if type(size) is not int or size < 0 or not isinstance(chunks, list) or len(chunks) != (size + CHUNK_BYTES - 1) // CHUNK_BYTES:
                raise ValueError('invalid artifact chunk inventory')
            for chunk in chunks: pin(chunk)
            total += size
        if total != manifest.get('bytes') or total > self.max_bytes:
            raise ValueError('artifact size exceeds budget')
        for name in files:
            if any(p.as_posix() in files for p in PurePosixPath(name).parents if p != PurePosixPath('.')):
                raise ValueError('artifact file shadows a directory')
        return manifest

    def restore(self, sha, destination):
        manifest = self.manifest(sha)
        destination = Path(destination)
        # A fresh destination prevents symlink traversal through existing files.
        destination.mkdir(parents=True, exist_ok=False)
        for name, row in manifest['files'].items():
            path = destination / name; path.parent.mkdir(parents=True, exist_ok=True)
            whole, remaining = hashlib.sha256(), row['size']
            with path.open('xb') as stream:
                for chunk in row['chunks']:
                    data = self.store[self.key('chunk', chunk)]
                    if not isinstance(data, bytes) or len(data) != min(CHUNK_BYTES, remaining) or digest(data) != chunk:
                        raise ValueError('artifact chunk missing or corrupt')
                    stream.write(data); whole.update(data); remaining -= len(data)
            if remaining or whole.hexdigest() != row['sha256']:
                raise ValueError('artifact file differs from pin')
        return manifest
