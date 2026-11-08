"""Verify metadata extraction without reading or loading any model checkpoint."""
import importlib.util
from pathlib import Path
import shutil

import pytest

from crowd import agent_package as P
from tfs import native_rebind_plan as R

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('local_native_source_witness',ROOT/'scripts/local_native_source_witness.py')
W=importlib.util.module_from_spec(spec);spec.loader.exec_module(W)
READY='72e2e7df11e451f8624547b8f33dc89e333d1d5fdfc6a3b386bc9a0410f93b38'
SOURCE='118f9eaec6356f228950ee9687d8369156223f5206c107a36788c343e27fbed7'
INITIAL='4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6'


@pytest.mark.parametrize('fault',('none','source-pin','initial-pin','ready-bytes','inventory-bytes'))
def test_witness_requires_trusted_preflight_and_independent_source_identities(tmp_path,monkeypatch,fault):
    src=ROOT/'docs/verification/native_step32_preflight_20261108'
    copy=tmp_path/'prior';copy.mkdir()
    for name in ('ready.json','plan.json','candidate-inventory.json','observation.json'):shutil.copyfile(src/name,copy/name)
    if fault=='ready-bytes':(copy/'ready.json').write_text('{}')
    if fault=='inventory-bytes':(copy/'candidate-inventory.json').write_text('{}')
    monkeypatch.setattr(P,'_files',lambda *a,**kw:pytest.fail('metadata extraction must not scan model files'))
    monkeypatch.setattr(R,'_base',lambda *a,**kw:pytest.fail('metadata extraction must not load model state'))
    out=tmp_path/'source-state.json'
    args=(copy/'ready.json',READY,'f'*64 if fault=='source-pin' else SOURCE,
        'f'*64 if fault=='initial-pin' else INITIAL,out)
    if fault!='none':
        with pytest.raises(ValueError):W.extract(*args)
        assert not out.exists()
    else:
        result=W.extract(*args);value=R._json(out)
        assert value['source_parent']==dict(kind='raw-native-checkpoint-inventory',sha256=SOURCE)
        assert P.digest(value['checkpoint_files'])==SOURCE and len(value['checkpoint_files'])==443
        assert len(value['effective_fixed_run_files'])==7 and value['embedding_u_steps']==313733
        assert not value['source_rehashed_now'] and not value['current_package_qualified']
        assert not value['new_training_execution_authenticated'] and not value['data_rng_resume_verified']
        assert result['raw_sha256']==P.J.file_sha(out)
        with pytest.raises(ValueError,match='fresh source-witness'):W.extract(*args)
