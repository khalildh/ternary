import numpy as np
import pytest
from collections import Counter
from scripts.model_call_chain_data_v1 import chain_targets, select_cases, pairs
from scripts.model_call_learning import exclusions


def test_chain_targets_mask_every_external_span_and_shift_once():
    tokens = np.array([0, 20, 101, 102, 201, 202, 30, 103, 104, 203, 31, 105, 106, 204, 40, 4])
    calls = [(2, 4), (7, 9), (11, 13)]
    replies = [(4, 6), (9, 10), (13, 14)]
    origin, mask, targets = chain_targets(tokens, 2, calls, replies, [(6, 7), (10, 11)], (14, 16))
    assert np.flatnonzero(mask).tolist() == [2, 3, 7, 8, 11, 12, 14, 15]
    assert targets.tolist() == [-1, 101, 102, -1, -1, -1, 103, 104, -1, -1, 105, 106, -1, 40, 4]
    assert not mask[np.isin(origin, [0, 2, 4])].any()
    with pytest.raises(AssertionError):
        chain_targets(tokens, 3, calls, replies, [(6, 7), (10, 11)], (14, 16))
    with pytest.raises(AssertionError):
        chain_targets(tokens[:-1], 2, calls, replies, [(6, 7), (10, 11)], (14, 15))


def test_balanced_fresh_cases_keep_all_subcall_pairs_disjoint():
    frozen, excluded, demos = exclusions()
    rows = select_cases(excluded | demos, frozen['cases'])
    train = [r for r in rows if r['split'] == 'train']
    dev = [r for r in rows if r['split'] == 'heldout']
    assert Counter(r['length'] for r in train) == {2: 16, 3: 16, 4: 16, 5: 16}
    assert Counter(r['length'] for r in dev) == {2: 2, 3: 2, 4: 2, 5: 2}
    assert not set().union(*(pairs(r) for r in train)) & set().union(*(pairs(r) for r in dev))
    assert len({(tuple(sorted(r['values'])), r['factor']) for r in rows}) == 72
    for row in rows:
        a, b = sorted(row['values'])[:2]
        assert a + b <= 31 and 0 <= row['factor'] <= 31
        assert len(','.join(map(str, row['values']))) <= 11
        assert not pairs(row) & (excluded | demos)
        assert row['answer'] == (a + b) * row['factor']
