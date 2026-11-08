"""Saved full-model conformance evidence and rejection tests; no model load."""
import json
import shutil

import numpy as np
import pytest

from ternary.paths import BUILD
from scripts.research_actors.verify_native_actor import verify


@pytest.fixture
def saved_execution(tmp_path):
    source = BUILD/'stage1/native_actor_v6'
    if not (source/'verified.json').exists():
        pytest.skip('actual native actor execution evidence unavailable')
    manifest = json.loads((source/'staging.json').read_text())
    files = set(manifest['files']) | {'staging.json', 'execution.json'}
    files.update(str(path.relative_to(source)) for path in source.glob('coordination/actual*.npy'))
    for name in files:
        target = tmp_path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source/name, target)
    return tmp_path


def test_native_mechanics_and_resumed_history_are_certified_without_learning_claim(saved_execution):
    result = verify(saved_execution)
    assert result['status'] == 'passed' and result['actions'] == 40
    assert result['successful_latent_steps'] == 4 and result['refused_latent_steps'] == 1
    assert result['sampler_denied_proposals'] == 0
    assert result['native_call_records'] == [[1, 1, 1, 1, 0, 2]]
    assert [phase['N'] for phase in result['phases']] == [9, 15, 25, 35]
    assert sum(p['nonzero_initial_z'] and p['nonzero_ledger'] for p in result['phases']) == 2
    assert result['common_bound'] is False and result['providers_bound'] is False
    assert 'not learned' in result['scope']


def test_memory_guard_receipt_cannot_be_certified(saved_execution):
    path = saved_execution/'execution.json'
    receipt = json.loads(path.read_text())
    receipt['min_free_percent'] = 25
    path.write_text(json.dumps(receipt))
    with pytest.raises(AssertionError):
        verify(saved_execution)


def test_altered_authority_wire_output_cannot_be_certified(saved_execution):
    path = saved_execution/'coordination/actual.auth_output.npy'
    output = np.load(path)
    output[-1, -1] += 1
    np.save(path, output)
    with pytest.raises(AssertionError):
        verify(saved_execution)
