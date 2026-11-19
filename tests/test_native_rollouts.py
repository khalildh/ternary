"""CPU-only protocol fixtures; no model/circuit success is asserted by fixtures."""
import json
from pathlib import Path

import numpy as np
import pytest

from tfs.native_rollouts import NativeRollouts, read_attempt, validate_request


def fixture_attempt(path, *, rejected=False):
    path.mkdir(exist_ok=True)
    # One forced result, then a model stop or denied model proposal.
    d = np.array([[8, 1, 1, -1, 1, 0], [5 if rejected else 4, 0, int(not rejected), 0, -1, 0]], np.int64)
    trace = np.full((1 if rejected else 2, 24), -1, np.int64)
    trace[:, :2] = d[d[:, 2] != 0, :2]
    trace[:, 18] = 0
    trace[:, 22] = 0
    mask = np.zeros(12, np.int8)
    mask[5] = 1
    np.save(path / 'decisions.npy', d)
    np.save(path / 'trace.npy', trace)
    np.save(path / 'mask_0.npy', mask)
    np.save(path / 'status.npy', np.array([3 if rejected else 1, len(trace), 2, 1, 1, 6, 10, 1], np.int64))
    np.save(path / 'ledger.npy', np.array([1, 0, 0], np.int64))
    np.save(path / 'timing.npy', np.array([.1, .2]))
    np.save(path / 'policy_contract.npy', np.array([2, 1], np.int64))


REQUEST = dict(prompt=[0, 2, 7, 4, 3], user_span=[2, 3], budget=5, seed=9, temp_q16=65536)


def test_rejected_proposal_preserved_but_never_executed(tmp_path):
    fixture_attempt(tmp_path, rejected=True)
    result = read_attempt(tmp_path, REQUEST, 12)
    assert result['reply'] == [8, 5]
    assert result['written'] == [False, True]
    assert result['executed'] == [True, False]
    assert result['invalid'] and not result['stopped']
    assert result['objective'] == 'unmasked_decoder_policy'
    assert result['decision_logprob'] is None


def test_mismatched_mask_or_provenance_rejected(tmp_path):
    fixture_attempt(tmp_path, rejected=True)
    np.save(tmp_path / 'mask_0.npy', np.zeros(12, np.int8))
    with pytest.raises(ValueError, match='admission'):
        read_attempt(tmp_path, REQUEST, 12)
    fixture_attempt(tmp_path)
    trace = np.load(tmp_path / 'trace.npy')
    trace[0, 0] = 7
    np.save(tmp_path / 'trace.npy', trace)
    with pytest.raises(ValueError, match='trace differs'):
        read_attempt(tmp_path, REQUEST, 12)


@pytest.mark.parametrize('rejected', [False, True])
def test_additive_denials_preserve_admission_and_raw_evidence(tmp_path, rejected):
    fixture_attempt(tmp_path, rejected=rejected)
    mask = np.load(tmp_path / 'mask_0.npy')
    mask[5] = 2
    np.save(tmp_path / 'mask_0.npy', mask)
    original = (tmp_path / 'mask_0.npy').read_bytes()
    result = read_attempt(tmp_path, REQUEST, 12)
    assert result['invalid'] == rejected
    assert result['executed'] == [True, not rejected]
    assert (tmp_path / 'mask_0.npy').read_bytes() == original
    # An overlapping deny contribution still cannot admit a chosen token.
    if not rejected:
        mask[4] = 2
        np.save(tmp_path / 'mask_0.npy', mask)
        with pytest.raises(ValueError, match='admission'):
            read_attempt(tmp_path, REQUEST, 12)


@pytest.mark.parametrize('dtype,value', [(np.int8, -1), (np.float32, 2), (np.int64, 2)])
def test_invalid_mask_encoding_still_rejected(tmp_path, dtype, value):
    fixture_attempt(tmp_path)
    mask = np.zeros(12, dtype=dtype)
    mask[5] = value
    np.save(tmp_path / 'mask_0.npy', mask)
    with pytest.raises(ValueError, match='invalid native deny mask'):
        read_attempt(tmp_path, REQUEST, 12)


def test_explicit_prompt_span_and_long_budget():
    assert validate_request(REQUEST | {'budget':4536}, 12)['budget'] == 4536
    for change in ({'user_span':[0, 3]}, {'budget':8193}, {'prompt':[2, 7]}, {'temp_q16':-1}):
        with pytest.raises(ValueError):
            validate_request(REQUEST | change, 12)


def test_resume_preserves_completed_failure_and_quarantines_partial(tmp_path):
    # Orchestration-only mock native writer. Real native parity needs a GPU lease.
    api = NativeRollouts.__new__(NativeRollouts)
    api.vocabulary, api.context, api.output = 12, {'fixture':True}, tmp_path
    api.environment = {}
    api.binder_capacity = 1024
    api.checkpoint = api.package = api.binding = api.binary = tmp_path
    launched = []
    def runner(command, env, input_dir):
        rows = np.load(input_dir / 'requests.npy')
        launched.append(rows[:, 0].tolist())
        out = Path(command[3])
        for row in rows:
            fixture_attempt(out / f'attempt_{row[0]}', rejected=row[0] == 0)
    api.runner = runner
    results = api.rollout([REQUEST, REQUEST | {'seed':10}])
    assert launched == [[0, 1]] and results[0]['invalid'] and results[1]['stopped']
    assert api.rollout([REQUEST, REQUEST | {'seed':10}]) == results
    assert launched == [[0, 1]]
    directory = next(tmp_path.iterdir())
    # A crash before native status commit is not a completed attempt.
    attempt = directory / 'attempt_1'
    (attempt / 'result.json').unlink()
    (attempt / 'status.npy').unlink()
    api.rollout([REQUEST, REQUEST | {'seed':10}])
    assert launched[-1] == [1]
    assert list(directory.glob('partial_1_*'))
    # Durable completed payloads cannot silently change on resume.
    np.save(directory / 'attempt_0' / 'ledger.npy', np.array([99]))
    with pytest.raises(ValueError, match='payload changed'):
        api.rollout([REQUEST, REQUEST | {'seed':10}])


def test_chat_headers_and_pending_force_are_not_success(tmp_path):
    fixture_attempt(tmp_path)
    decisions = np.load(tmp_path / 'decisions.npy')
    trace = np.load(tmp_path / 'trace.npy')
    decisions[-1, 0] = trace[-1, 0] = 3
    np.save(tmp_path / 'decisions.npy', decisions)
    np.save(tmp_path / 'trace.npy', trace)
    with pytest.raises(ValueError, match='END4'):
        read_attempt(tmp_path, REQUEST, 12)
    fixture_attempt(tmp_path)
    trace = np.load(tmp_path / 'trace.npy')
    trace[-1, 22] = 1
    np.save(tmp_path / 'trace.npy', trace)
    with pytest.raises(ValueError, match='END4'):
        read_attempt(tmp_path, REQUEST, 12)
