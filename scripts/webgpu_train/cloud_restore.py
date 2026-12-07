"""HTTP-only parallel transport; the frozen verifier's artifact module is unchanged."""
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.webgpu_train.cloud_artifacts import Artifacts, CHUNK_BYTES, digest


class ParallelArtifacts(Artifacts):
    def __init__(self, store, prefix, *, restore_workers=8, progress=None):
        super().__init__(store, prefix)
        if type(restore_workers) is not int or not 1 <= restore_workers <= 16:
            raise ValueError('invalid restore concurrency')
        self.restore_workers, self.progress = restore_workers, progress

    def restore(self, sha, destination):
        manifest = self.manifest(sha)
        destination = Path(destination)
        # A fresh destination prevents symlink traversal through existing files.
        destination.mkdir(parents=True, exist_ok=False)
        lock = threading.Lock()
        completed = 0
        last_report = 0.0
        def restore_file(item):
            nonlocal completed, last_report
            name, row = item
            path = destination / name; path.parent.mkdir(parents=True, exist_ok=True)
            whole, remaining = hashlib.sha256(), row['size']
            with path.open('xb') as stream:
                for chunk in row['chunks']:
                    data = self.store[self.key('chunk', chunk)]
                    if not isinstance(data, bytes) or len(data) != min(CHUNK_BYTES, remaining) or digest(data) != chunk:
                        raise ValueError('artifact chunk missing or corrupt')
                    stream.write(data); whole.update(data); remaining -= len(data)
                    with lock:
                        completed += len(data)
                        now = time.monotonic()
                        if self.progress and (now-last_report >= 1 or completed == manifest['bytes']):
                            self.progress(f'Restoring saved state: {completed/(1<<20):.0f} of {manifest["bytes"]/(1<<20):.0f} MiB')
                            last_report = now
            if remaining or whole.hexdigest() != row['sha256']:
                raise ValueError('artifact file differs from pin')
        # Each worker holds at most one 4 MiB chunk; no full-model buffering.
        # Every chunk and completed file is still checked against its pin.
        if self.restore_workers == 1:
            for item in manifest['files'].items(): restore_file(item)
        else:
            with ThreadPoolExecutor(max_workers=self.restore_workers) as pool:
                for _ in pool.map(restore_file, manifest['files'].items()): pass
        return manifest
