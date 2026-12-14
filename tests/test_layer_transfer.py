import ctypes as ct
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.research.field_cpu.continual_trial import features
from scripts.research.field_cpu.layer_transfer import LAYERS, WIDTH, extract, pool
from scripts.research.field_cpu.pilot import Stream, ptr


def test_batched_pooling():
    x = np.array([[[0, 0]], [[5, -1]], [[-128, 127]]], dtype=np.int8)
    assert pool(x).tolist() == [[0, 0], [127, -26], [-127, 126]]
    assert np.array_equal(pool(x), np.stack(list(map(pool, x))))


def test_native_layer_stack():
    binary = os.getenv("TERN_LAYER_LIB")
    model = os.getenv("TERN_FIELD_MODEL")
    if not binary or not model:
        pytest.skip("set TERN_LAYER_LIB and TERN_FIELD_MODEL")
    stream = Stream(Path(model), Path(binary))
    ids = np.arange(11, dtype=np.int32)
    stack = extract(stream, ids)
    assert stack.shape == (LAYERS+1, len(ids), WIDTH)
    assert np.array_equal(pool(stack)[-1], features(stream, ids))
    block = np.arange(stream.lib.stream_block(), dtype=np.int32)
    assert stream.lib.stream_ingest(ptr(block), len(block)) == 0
    state = stream.snapshot()
    assert np.array_equal(stack, extract(stream, ids))
    for depth, rows in enumerate(stack):
        assert np.array_equal(rows, extract(stream, ids, depth))
    assert stream.snapshot() == state
    out = np.zeros_like(stack)
    address = ct.c_void_p(out.ctypes.data)
    assert stream.lib.stream_feature_stack(ptr(ids), len(ids), address, ct.c_size_t(out.nbytes-1)) == -1
    for depth in (-1, LAYERS+1):
        assert stream.lib.stream_feature_depth(ptr(ids), len(ids), depth, address) == -1
    assert not out.any()
