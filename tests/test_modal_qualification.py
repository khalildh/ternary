import json

import pytest

from scripts.webgpu_train.modal_qualification import check_native_references, compare_checkpoint, inventory, prepare


def test_checkpoint_comparison_detects_same_size_corruption_and_inventory_changes(tmp_path):
    (tmp_path / 'weights.npy').write_bytes(b'abc')
    (tmp_path / 'optimizer.npy').write_bytes(b'def')
    expected = inventory(tmp_path)
    assert compare_checkpoint(tmp_path, expected)['exact_files'] == 2
    (tmp_path / 'weights.npy').write_bytes(b'abd')
    (tmp_path / 'optimizer.npy').unlink()
    (tmp_path / 'extra').write_bytes(b'')
    assert compare_checkpoint(tmp_path, expected) == dict(
        exact_files=0, missing=['optimizer.npy'], extra=['extra'], mismatched=['weights.npy'])


def test_prepare_rejects_toy_reference_before_copying(tmp_path):
    record = tmp_path / 'command.json'
    record.write_text(json.dumps(dict(command=['trainer', 'train', 'run', 'from=state',
        'data=data', 'starts=data/starts.npy', 'batch=1', 'seq=313', 'tokens=313', 'ckpt_every=1'])))
    reference = tmp_path / 'reference'; reference.mkdir()
    (reference / 'weight.npy').write_bytes(b'fake')
    with pytest.raises(ValueError, match='full flat model'):
        prepare(record, reference, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_linux_retry_check_does_not_silently_assume_100_percent(monkeypatch):
    from crowd import llm_jobs
    from scripts import local_native_archive_guard
    monkeypatch.setattr(llm_jobs.sys, 'platform', 'linux')
    monkeypatch.setattr(local_native_archive_guard, 'linux_free_percent', lambda: 24)
    assert llm_jobs.free_memory_percent() == 24

    def broken(): raise RuntimeError('unreadable cgroup')
    monkeypatch.setattr(local_native_archive_guard, 'linux_free_percent', broken)
    with pytest.raises(RuntimeError, match='unreadable'):
        llm_jobs.free_memory_percent()


def test_native_references_allow_only_exact_pinned_relocation_chain(tmp_path):
    state, run, checkpoint = [tmp_path / n for n in ('state','run','step')]
    for directory in (state, run, checkpoint):
        directory.mkdir(); (directory / 'tools.json').write_text('{"tools":[]}')
    for directory, target in ((checkpoint,run),(run,state)):
        (directory / 'native_bundle.json').write_text(json.dumps(dict(version=1, tool_weights=str(target))))
    assert len(check_native_references(checkpoint, run, state)) == 2
    (run / 'native_bundle.json').write_text(json.dumps(dict(version=1, tool_weights='/untrusted')))
    with pytest.raises(ValueError, match='pinned source'):
        check_native_references(checkpoint, run, state)
