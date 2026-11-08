"""Certify persisted full-model native records; never synthesize readiness."""
import json
import shutil

import numpy as np
import pytest

from ternary.paths import BUILD
from tfs.actor_phase_capture import verify


@pytest.fixture
def saved_capture(tmp_path):
    source=BUILD/'stage1/actor_phase_capture_v2_split'
    if not (source/'capture_execution.json').exists():pytest.skip('actual authorized full-model capture not available locally')
    target=tmp_path/'capture';target.mkdir()
    staging=json.loads((source/'capture_staging.json').read_text())
    names=set(staging['files'])|{'capture_staging.json','capture_execution.json','capture.stdout.log','capture.stderr.log'}
    names.update(path.name for path in source.glob('capture_*.npy'))
    for name in names:shutil.copy2(source/name,target/name)
    for name in ('auth_wire','actor_K1_wire','actor_K2_wire'):shutil.copytree(source/name,target/name)
    for line in (target/'prefix_records.jsonl').read_text().splitlines():
        row=json.loads(line);(target/row['prefix_file']).parent.mkdir(exist_ok=True)
    return target


def test_native_capture_certifies_exact_training_abi_and_teacher_metadata(saved_capture):
    meta=verify(saved_capture)
    assert meta['records']==8 and meta['authorization_captured'] is True
    assert meta['teacher_targets'] is True and meta['learned_decisions'] is False
    for bucket in meta['buckets']:
        from pathlib import Path
        path=Path(bucket['path']);n,k=bucket['N'],bucket['K']
        assert np.load(path/'tokens.npy').shape==(1,n)
        targets=np.load(path/'targets.npy')
        assert targets.shape==(1,k+1,n) and np.all(targets[:,:,:-1]==-1)
        assert np.load(path/'ledger.npy').shape==(1,n,768)
        assert np.load(path/'initial_z.npy').shape==(1,768)
        assert (path/'phase_metadata.jsonl').exists() and (path/'phase_manifest.json').exists()


def test_stale_device_readiness_cannot_be_promoted(saved_capture):
    file=saved_capture/'capture_0.auth_inputs.npy';inputs=np.load(file)
    inputs[-1,-1]-=1;np.save(file,inputs)
    with pytest.raises((ValueError,AssertionError)):
        verify(saved_capture)


def test_failed_native_receipt_cannot_be_promoted(saved_capture):
    file=saved_capture/'capture_execution.json';meta=json.loads(file.read_text());meta['exit_code']=1
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='receipt'):
        verify(saved_capture)


def test_superseded_decoder_profile_is_rejected_before_any_promotion(tmp_path):
    (tmp_path/'capture_staging.json').write_text(json.dumps(dict(version=1)))
    with pytest.raises(ValueError,match='superseded'):
        verify(tmp_path)
    assert not (tmp_path/'phase_dataset.json').exists()


def test_full_prefix_hidden_mismatch_cannot_be_promoted(saved_capture):
    file=saved_capture/'capture_0.reference_hidden.npy';hidden=np.load(file)
    hidden[0,0]+=1;np.save(file,hidden)
    with pytest.raises(AssertionError,match='incremental/full-prefix'):
        verify(saved_capture)


def test_other_actor_buffer_mutation_cannot_be_promoted(saved_capture):
    file=saved_capture/'capture_0.other_after.z.npy';z=np.load(file)
    z[0,0]+=1;np.save(file,z)
    with pytest.raises(AssertionError,match='other actor buffer changed'):
        verify(saved_capture)
