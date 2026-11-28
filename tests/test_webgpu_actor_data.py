import numpy as np
import pytest

from scripts.webgpu_train.actor_data import histories


def case():
    rows = []
    for actor, token, role, position in ((0, 10, 0, 3), (0, 11, 0, 6), (1, 20, 0, 3), (1, 21, 1, 4)):
        row = [0] * 14
        row[:4] = [actor, token, role, 0]
        row[6], row[13] = position, 1
        rows.append(row)
    return dict(arena=np.array([0, 1, 10, 30, 31, 11, 0, 0, 0, 2, 20, 21, 0, 0, 0, 0]),
                positions=np.array([6, 4]), expected=np.array(rows))


def test_actor_histories_isolate_policy_mailbox_and_forced_outputs():
    rows = histories(case(), 8)
    assert rows[0]["token_ids"] == [0, 1, 10, 30, 31, 11]
    assert rows[0]["loss_mask"] == [0, 0, 1, 0, 0, 1]
    assert rows[0]["origins"] == ["prompt", "prompt", "policy", "runtime", "runtime", "policy"]
    assert rows[1]["token_ids"] == [0, 2, 20, 21]
    assert rows[1]["loss_mask"] == [0, 0, 1, 0]
    assert rows[1]["origins"][-1] == "runtime"


@pytest.mark.parametrize("change", ["overwrite", "token", "uncommitted"])
def test_actor_histories_reject_ambiguous_positions(change):
    c = case()
    if change == "overwrite":
        c["expected"] = np.concatenate((c["expected"], c["expected"][:1]))
    elif change == "token":
        c["arena"][2] = 99
    else:
        c["expected"][0, 13] = 0
    with pytest.raises(ValueError):
        histories(c, 8)
