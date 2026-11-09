import numpy as np
import pytest

from scripts.model_call_dictionary_repair_v1 import SOURCE, group_schedule, positives, select


def candidate(name, body, length):
    return dict(record={'document_sha256': name}, body_sha256=body, N=length)


def test_budget_selection_cannot_count_two_aliases_as_distinct_bodies():
    rows = [candidate('a', 'shared', 2), candidate('b', 'shared', 3), candidate('c', 'other', 4)]
    assert select(rows, count=2, budget=5) is None
    selected = select(rows, count=2, budget=6)
    assert [r['record']['document_sha256'] for r in selected] == ['a', 'c']
    assert select(list(reversed(rows)), count=2, budget=6) == selected


def test_grouping_preserves_whole_examples_and_reports_unflushed_tail():
    groups, tail = group_schedule([{'N': n} for n in (100, 1949, 4096, 50)])
    assert groups == [dict(update=1, cursor=2, positions=2049), dict(update=2, cursor=3, positions=4096)]
    assert tail == 50


@pytest.mark.skipif(not SOURCE.exists(), reason='Local sealed TRAIN corpus is not distributed in git')
def test_verified_positive_source_has_signed_ignore_targets_and_no_heldout_body():
    rows, audit = positives(lambda path: None)
    assert audit['heldout_body_overlap'] == audit['heldout_document_overlap'] == 0
    for row in rows:
        x, y = row['tokens'][0], row['targets'][0, 0]
        assert y.dtype == np.int64 and np.any(y == -1)
        assert np.all((y[:-1] == -1) | (y[:-1] == x[1:]))
        assert np.all(y < 179334)  # Reject unsigned -1 wrapping to 4294967295.
    assert select(rows, 31) is None
    chosen = select(rows, 33)
    assert sum(r['N'] for r in chosen) == 5238
    assert len({r['body_sha256'] for r in chosen}) == 33
