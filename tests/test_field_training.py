import numpy as np

from scripts.research.field_cpu.copy_train import GAP, evaluate, probes, train
from scripts.research.field_cpu.memory_train import rank
from scripts.research.field_cpu.replay_data import build


def test_no_future_or_nearby_votes():
    ids = np.arange(8192, dtype=np.int32)
    ids[4080:4096] = ids[100:116]
    ids[4000:4016] = ids[100:116]
    ids[5000:5016] = ids[100:116]
    positions = np.array([116, 4096])
    expected = [None, (116, 16, 3980, 1, 0)]
    assert list(probes(ids, positions)) == expected
    ids[4096:] = 10
    assert list(probes(ids, positions)) == expected


def test_gate_can_override_and_abstain():
    good = (7, 16, GAP, 2, 1)
    bad = (7, 3, GAP, 1, 0)
    rows = [(5, 7, good), (5, 5, bad), (5, 5, None)]
    weights, updates = train(rows * 10)
    assert updates > 0
    assert evaluate(rows, weights)["exact"]["learned"] == 3


def test_rank_non_overlapping():
    ids = np.zeros(256, dtype=np.int32)
    ids[[68, 69, 70, 170]] = 1
    starts = rank(ids, np.array([0, 1]), capacity=2)
    assert len(starts) == 2 and starts[1]-starts[0] >= 32
    assert all(start <= pos < start+32 for start, pos in zip(starts, (68, 170)))


def test_replay_masks_and_history(tmp_path):
    ids = np.tile(np.arange(2048, dtype=np.int32)+70000, 4)
    source = tmp_path / "ids"
    ids.tofile(source)
    folder = tmp_path / "data"
    build(source, folder)
    for name, begin, end in (("train", 64, 6144), ("valid", 6144, len(ids))):
        tokens = np.fromfile(folder / f"{name}.bin", "<u4")
        mask = np.fromfile(folder / f"{name}.mask.bin", "u1")
        starts = np.load(folder / f"{name}.starts.npy")
        distances = np.load(folder / f"{name}.distance.npy")
        assert max(distances) >= GAP
        assert np.array_equal(tokens[mask == 1], ids[begin:end])
        for i, start in enumerate(starts):
            pos = begin+64*i
            row = tokens[start:start+129]
            assert len(row) == 129 and mask[start+128] == 0
            donor = pos-distances[i]-16 if distances[i] else pos-64
            assert 0 <= donor <= pos-64
            assert np.array_equal(row[:48], ids[donor:donor+48])
            assert np.array_equal(row[48:128], ids[pos-16:pos+64])
