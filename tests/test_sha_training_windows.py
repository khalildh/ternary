import pytest

from scripts.webgpu_train.sha_training_data import policy_windows


def source_record():
    mask = [0] * 20 + [1] * 12 + [0] * 700 + [1] * 70 + [0] * 800 + [1] * 90
    return dict(split='train', family='sha_retention', trace_id='example', run_id='plan',
                token_ids=list(range(len(mask))), loss_mask=mask,
                origins=['policy' if x else 'runtime' for x in mask])


def test_windows_preserve_contiguous_source_and_cover_every_policy_target_once():
    original = source_record()
    rows = policy_windows(original)
    assert len(rows) == 3
    covered = []
    for row in rows:
        left, right = row['source_token_start'], row['source_token_end']
        assert len(row['token_ids']) <= 256 and row['loss_mask'][0] == 0
        for field in ('token_ids', 'loss_mask', 'origins'):
            assert row[field] == original[field][left:right]
        covered.extend(left + i for i, m in enumerate(row['loss_mask']) if m)
    assert covered == [i for i, m in enumerate(original['loss_mask']) if m]
    assert all(row['run_id'] == original['run_id'] for row in rows)


@pytest.mark.parametrize('split', ['valid', 'heldout'])
def test_evaluation_records_cannot_be_admitted_as_training_windows(split):
    row = source_record()
    row['split'] = split
    with pytest.raises(ValueError, match='training records'):
        policy_windows(row)


def test_long_policy_spans_fail_instead_of_silently_dropping_targets():
    with pytest.raises(ValueError, match='policy span'):
        policy_windows(source_record(), max_tokens=64)


def test_augmentation_rejects_final_source_before_importing(tmp_path):
    from scripts.webgpu_train.sha_training_data import augment
    (tmp_path / 'manifest.json').write_text('{"split":"final"}')
    with pytest.raises(ValueError, match='generated train split'):
        augment(tmp_path, tmp_path, tmp_path / 'proof.json', '0' * 64, tmp_path / 'output')
