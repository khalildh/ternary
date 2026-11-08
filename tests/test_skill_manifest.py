"""A loaded/exported bundle cannot silently become a supported agent catalogue."""
import pytest
from tfs import skill_manifest as M


H = '0' * 64
PINS = {**{name: H for name in M.PIN_HASHES}, 'model': {'D': 768, 'layers': 12}, 'vocabulary': 178605}
GUARD = dict(suite_sha256=H, fixed_generations_sha256=H, starting_candidate_ce=3.216,
             original_prepared_ce=3.1435, candidate_delta=0.03, original_delta=0.08)


def make(evidence=()):
    return M.build(PINS, ['fs', 'calc'], ['fs', 'calc', 'dictionary.lookup'], retention=GUARD, evidence=evidence)


def test_missing_components_and_unverified_policy_remain_explicit():
    result = make()
    assert result['capabilities'][2]['missing_components'] == ['dictionary']
    assert result['capabilities'][1]['operation_evidence']['add']['loaded']['pass'] == 0
    assert result['capabilities'][1]['operation_evidence']['add']['policy_success']['pass'] == 0
    assert result['language_ce_limit'] == pytest.approx(3.2235)


def test_historical_profile_does_not_promote_current_bundle():
    old = dict(capability='calc', operation='add', claim='positive', profile_sha256='1'*64,
               witness_sha256=H, **{'pass': True}, backend='native-gpu-full-model')
    result = make([old])
    assert result['historical_evidence'] == [old]
    assert result['capabilities'][1]['operation_evidence']['add']['positive']['pass'] == 0


def test_supplied_and_recorded_controls_cannot_claim_policy_or_live_io():
    base = dict(capability='calc', operation='add', claim='policy_success', profile_sha256=make()['profile_sha256'],
                witness_sha256=H, **{'pass': True}, backend='native-gpu-full-model', input_origin='supplied', supplied_call=True)
    with pytest.raises(ValueError, match='model-chosen'):
        make([base])
    base.update(claim='live_io', transport='recorded')
    with pytest.raises(ValueError, match='live I/O'):
        make([base])


def test_retention_guard_is_fixed_before_training():
    with pytest.raises(ValueError, match='predeclared'):
        M.build(PINS, ['calc'], ['calc'], retention={**GUARD, 'candidate_delta': 0.2})


def test_failed_model_argument_selection_is_preserved_in_coverage():
    item = dict(capability='calc', operation='add', claim='policy_success', profile_sha256=make()['profile_sha256'],
                witness_sha256=H, **{'pass': False}, backend='native-gpu-full-model', input_origin='model',
                supplied_call=False, invocation_exact=True, arguments_exact=False, result_exact=False)
    result = make([item])
    assert result['capabilities'][1]['operation_evidence']['add']['policy_success']['fail'] == 1
