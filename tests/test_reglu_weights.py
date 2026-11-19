"""Release downloads must use their pinned revision and verify every file."""
import hashlib
import json
from pathlib import Path
import pytest
from tfs import reglu_weights as W


def test_cli_default_and_legacy_modes():
    assert W._arguments([]).modes == []
    assert W._arguments(['--legacy40']).legacy40
    assert W._arguments(['--provenance','inline']).modes == ['inline']
    for argv in (['unknown'],['--legacy40','--provenance']):
        with pytest.raises(SystemExit): W._arguments(argv)


def test_revision_remote_path_and_corrupt_cache(tmp_path, monkeypatch):
    payload = b'new release'
    downloaded = tmp_path/'download'; downloaded.write_bytes(payload)
    art = dict(file='inline.npz', remote_file='round63-v1/inline.npz', bytes=len(payload),
               sha256=hashlib.sha256(payload).hexdigest())
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(huggingface=dict(repo_id='owner/model',revision='pinned'),
                                        artifacts=dict(inline=art))))
    calls = []
    def fetch(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs)); return str(downloaded)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', fetch)
    dest = tmp_path/'weights'; dest.mkdir(); (dest/'inline.npz').write_bytes(b'bad')
    W.ensure(dest, manifest_path=manifest)
    assert (dest/'inline.npz').read_bytes() == payload
    assert calls == [('owner/model','round63-v1/inline.npz',dict(repo_type='model',revision='pinned'))]
    W.ensure(dest, manifest_path=manifest)
    assert len(calls) == 1
    downloaded.write_bytes(b'corrupt')
    (dest/'inline.npz').write_bytes(b'bad')
    with pytest.raises(RuntimeError, match='does not match'):
        W.ensure(dest, manifest_path=manifest)
    assert (dest/'inline.npz').read_bytes() == b'bad'


def test_provenance_download_is_pinned(tmp_path, monkeypatch):
    payload = b'labels'
    downloaded = tmp_path/'download'; downloaded.write_bytes(payload)
    info = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                remote_file='round63-v1/provenance/inline/nodes.json')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(huggingface=dict(revision='pin'),
        artifacts=dict(inline=dict(provenance={'nodes.json':info})))))
    monkeypatch.setattr(W, 'WEIGHTS', tmp_path)
    def fetch(repo, filename, **kwargs):
        assert filename == info['remote_file'] and kwargs['revision'] == 'pin'
        return str(downloaded)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', fetch)
    W.ensure_provenance(tmp_path/'provenance', modes=['inline'])
    assert (tmp_path/'provenance/inline/nodes.json').read_bytes() == payload
