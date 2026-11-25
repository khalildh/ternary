import numpy as np
import pytest

from tfs.curriculum_k0 import masked_targets
from tfs.repair_curriculum_k0_masks import repair_targets


def test_uint32_tape_writes_signed_k0_sentinel():
    targets = masked_targets(np.array([2, 179333], dtype=np.uint32), [0, 1])
    assert targets.dtype == np.int64
    assert targets.tolist() == [-1, 179333]


def test_repair_rejects_a_wrapped_sentinel_on_supervised_position():
    tokens = np.array([[1, 2]], dtype=np.int64)
    masks = np.array([[0, 1]], dtype=np.uint8)
    targets = np.array([[[4294967295, 3]]], dtype=np.int64)
    fixed, count = repair_targets(tokens, targets, masks, 179334)
    assert fixed.tolist() == [[[-1, 3]]]
    assert count == 1
    with pytest.raises(ValueError, match="supervised"):
        repair_targets(tokens, targets, np.array([[1, 0]]), 179334)
