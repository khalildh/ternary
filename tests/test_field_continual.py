import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.research.field_cpu.continual import Replay


def test_replacement_restart_and_export(tmp_path):
    rng = np.random.default_rng(8)
    features = rng.integers(-100, 101, (16, 768), dtype=np.int8)
    labels = rng.integers(0, 10, (16, 5))
    m = Replay(16, 10)
    m.update(range(16), features, labels)
    labels[[0, 8]] = (labels[[0, 8]]+1) % 10
    m.update([0, 8], features[[0, 8]], labels[[0, 8]])
    assert np.array_equal(m.head.predict(features), labels)
    m.save(tmp_path / "memory")
    restored = Replay.load(tmp_path / "memory")
    assert len(restored.records) == 16
    assert np.array_equal(m.head.weights, restored.head.weights)
    restored.head.export(tmp_path / "head.npy")
    weights = np.load(tmp_path / "head.npy")
    assert weights[:2].tolist() == [5, 10]
    design = np.column_stack((features, np.ones(len(features), dtype=np.int64)))
    logits = design @ weights[2:].reshape(50, 769).T
    assert np.array_equal(logits.reshape(16, 5, 10).argmax(axis=2), labels)


def test_bounded_replay_and_bad_batch(tmp_path):
    x = np.eye(12, dtype=np.int8)*90
    y = np.repeat(np.arange(3), 4)[:, None]
    for balanced in (False, True):
        m = Replay(6, 3, balanced)
        m.update(range(12), x, y)
        m.save(tmp_path / "m")
        m = Replay.load(tmp_path / "m")
        assert m.balanced == balanced
        assert list(m.records) == ([2, 3, 6, 7, 10, 11] if balanced else list(range(6, 12)))
        saved = m.head
        for ids, targets in (([1], y), (range(12), y+1), (range(12), y-1)):
            with pytest.raises(ValueError):
                m.update(ids, x, targets)
        assert m.head is saved


def test_native_readout(tmp_path):
    from scripts.research.field_cpu.pilot import Stream, ptr
    import ctypes as ct

    folder = os.getenv("TERN_CONTINUAL_BIN")
    if not folder:
        pytest.skip("requires native continual reader and pinned weights")
    folder = Path(folder)
    stream = Stream(Path(os.environ["TERN_FIELD_MODEL"]), folder / "libternfield.so")
    queries = np.random.default_rng(7).integers(0, 177147, (12, 9), dtype=np.int32)
    model = tmp_path / "model.bin"
    model.write_bytes(stream.weights)
    queries_path = tmp_path / "queries"
    np.savetxt(queries_path, queries, fmt="%d", delimiter=",")
    def extract():
        features = []
        for ids in queries:
            rows = np.empty((len(ids), 768), dtype=np.int8)
            assert stream.lib.stream_features(ptr(ids), len(ids), ct.c_void_p(rows.ctypes.data)) == 0
            pooled = rows.sum(axis=0)
            features.append(pooled * 127 // max(1, abs(pooled).max()))
        return np.array(features, dtype=np.int8)
    x = extract()
    block = np.arange(128, dtype=np.int32)
    assert stream.lib.stream_ingest(ptr(block), len(block)) == 0
    state = stream.snapshot()
    assert np.array_equal(x, extract())
    assert state == stream.snapshot()
    head = Replay(8, 10).update(range(8), x[:8], np.arange(40).reshape(8, 5) % 10)
    path = tmp_path / "weights.npy"
    head.export(path)
    output = subprocess.check_output([folder / "continual", model, path, queries_path], text=True)
    actual = np.array([list(map(int, row.split(","))) for row in output.splitlines()])
    assert np.array_equal(actual, head.predict(x))


def test_strict_update_rejects_conflicts_and_eviction():
    m = Replay(2, 3)
    x = np.eye(3, dtype=np.int8)*90
    m.update([1], x[:1], np.array([[0]]), require_exact=True)
    original = m.head
    with pytest.raises(ValueError, match="reproduce"):
        m.update([2], x[:1], np.array([[1]]), require_exact=True)
    assert m.head is original and list(m.records) == [1]
    with pytest.raises(ValueError, match="evict"):
        m.update([2, 3], x[1:], np.array([[1], [2]]), require_exact=True)
    assert m.head is original and list(m.records) == [1]
    m.update([1], x[:1], np.array([[2]]), require_exact=True)
    assert m.head.predict(x[:1]).item() == 2
