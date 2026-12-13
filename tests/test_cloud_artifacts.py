import json

import pytest

from scripts.webgpu_train.cloud_artifacts import Artifacts, CHUNK_BYTES, canonical, digest


def test_artifacts_roundtrip_across_fresh_worker_and_corrupt_chunk(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    (source / 'upload').write_bytes(b'a' * (CHUNK_BYTES + 17))
    (source / 'empty').write_bytes(b'')
    (source / 'nested').mkdir(); (source / 'nested/receipt.json').write_text('{"approved":false}')
    store = {}; writer = Artifacts(store, 'pilot')
    sha = writer.save(source)
    reader = Artifacts(store, 'pilot')
    reader.restore(sha, tmp_path / 'restored')
    for path in source.rglob('*'):
        if path.is_file(): assert path.read_bytes() == (tmp_path / 'restored' / path.relative_to(source)).read_bytes()
    chunk = reader.manifest(sha)['files']['upload']['chunks'][0]
    store[reader.key('chunk', chunk)] = b'b' * CHUNK_BYTES
    with pytest.raises(ValueError, match='corrupt'):
        reader.restore(sha, tmp_path / 'corrupt')


def test_failed_write_never_publishes_manifest(tmp_path):
    class Broken(dict):
        def __setitem__(self, key, value):
            if '/chunk/' in key: raise OSError('store unavailable')
            super().__setitem__(key, value)
    (tmp_path / 'data').write_bytes(b'upload')
    store = Broken()
    with pytest.raises(OSError): Artifacts(store, 'pilot').save(tmp_path)
    assert not store


def test_pinned_manifest_rejects_escape_and_oversize_before_restore(tmp_path):
    store = {}; artifacts = Artifacts(store, 'pilot', max_bytes=10)
    for name, size in (('../escape', 1), ('data', 11)):
        raw = canonical(dict(format='tern-cloud-artifacts-v1', bytes=size,
            files={name:dict(size=size, sha256='0'*64, chunks=['0'*64])}))
        sha = digest(raw); store[artifacts.key('manifest', sha)] = raw
        with pytest.raises(ValueError): artifacts.restore(sha, tmp_path / 'output')
        assert not (tmp_path / 'output').exists()


def test_source_symlink_and_existing_destination_rejected(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    (source / 'data').write_bytes(b'data')
    artifacts = Artifacts({}, 'pilot')
    sha = artifacts.save(source)
    with pytest.raises(FileExistsError): artifacts.restore(sha, source)
    (source / 'link').symlink_to('data')
    with pytest.raises(ValueError, match='links'): artifacts.save(source)


def test_long_running_writer_refreshes_previously_cached_chunks(tmp_path,monkeypatch):
    from scripts.webgpu_train import cloud_artifacts as module
    clock=[0]
    monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    source=tmp_path/'source';source.mkdir();(source/'data').write_bytes(b'reused upload')
    store={};writer=Artifacts(store,'pilot');sha=writer.save(source)
    # Simulate expiration during a long idle period in the same process.
    for key in list(store):
        if '/chunk/' in key: del store[key]
    clock[0]=8*86400
    assert writer.save(source)==sha
    Artifacts(store,'pilot').restore(sha,tmp_path/'restored')
    assert (tmp_path/'restored/data').read_bytes()==b'reused upload'


def test_parallel_restore_is_bounded_and_still_checks_integrity(tmp_path):
    from scripts.webgpu_train.cloud_restore import ParallelArtifacts as Artifacts
    import threading
    import time
    source = tmp_path/'source'; source.mkdir()
    for i in range(8): (source/str(i)).write_bytes(bytes([i])*1000)
    class Store(dict):
        active = 0
        peak = 0
        lock = threading.Lock()
        def __getitem__(self, key):
            if '/chunk/' not in key: return super().__getitem__(key)
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                time.sleep(.01)
                return super().__getitem__(key)
            finally:
                with self.lock: self.active -= 1
    store = Store(); events = []
    artifacts = Artifacts(store, 'pilot', restore_workers=3, progress=events.append)
    sha = artifacts.save(source)
    artifacts.restore(sha, tmp_path/'restored')
    assert 1 < store.peak <= 3
    assert events and 'MiB' in events[-1]
    for f in source.iterdir(): assert f.read_bytes() == (tmp_path/'restored'/f.name).read_bytes()
    chunk = artifacts.manifest(sha)['files']['0']['chunks'][0]
    store[artifacts.key('chunk', chunk)] = b'x'*1000
    with pytest.raises(ValueError, match='corrupt'):
        artifacts.restore(sha, tmp_path/'corrupt-parallel')
