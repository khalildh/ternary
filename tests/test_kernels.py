"""Edge cases of the table-lookup matvec kernel (tern/kernels.py) against numpy."""

import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern.compiler import build
from tern.kernels import MATVEC_CHUNK, MATVEC_ROWS

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def native_matvec(w, x, tmp_path):
    np.save(tmp_path / "w.npy", w)
    np.save(tmp_path / "x.npy", x)
    src = f"""
    let w = load_trits("{tmp_path}/w.npy")
    let x = load_ints("{tmp_path}/x.npy")
    save_ints("{tmp_path}/y.npy", matvec(w, x))
    save_ints("{tmp_path}/y2.npy", matvec(w, x))
    """
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    y, y2 = np.load(tmp_path / "y.npy"), np.load(tmp_path / "y2.npy")
    assert y.tolist() == y2.tolist()  # scratch buffers reused across calls
    return y.tolist()


def expect(w, x):
    return (w.astype(np.int64) @ x.astype(np.int64)).tolist()


# rows around the 64-row block, cols around the 3-column group and 12-column step
@pytest.mark.parametrize("rows, cols", [
    (MATVEC_ROWS - 1, 2), (MATVEC_ROWS, 3), (MATVEC_ROWS + 1, 4), (2 * MATVEC_ROWS + 3, 11),
    (17, 12), (2, 13), (130, 49), (1, 50),
])
def test_block_and_group_padding(rows, cols, tmp_path):
    rng = np.random.default_rng(rows * 7919 + cols)
    w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    x = rng.integers(-128, 128, cols).astype(np.int8)
    assert native_matvec(w, x, tmp_path) == expect(w, x)


@pytest.mark.parametrize("v", [-128, 127, -8, 7, 8, -9, -1, 0])
@pytest.mark.parametrize("t", [-1, 1])
def test_every_activation_extreme(v, t, tmp_path):
    # constant rows saturate the int8 partial sums and int16 accumulators in one direction
    w = np.full((3, 96), t, np.int8)
    w[1, ::2] = -t
    w[2] = 0
    x = np.full(96, v, np.int8)
    assert native_matvec(w, x, tmp_path) == expect(w, x)


def test_all_int8_values(tmp_path):
    x = np.arange(-128, 128, dtype=np.int8)
    w = np.stack([np.ones(256), -np.ones(256), np.eye(256)[5], np.eye(256)[255]]).astype(np.int8)
    assert native_matvec(w, x, tmp_path) == expect(w, x)


def test_multiple_int16_chunks(tmp_path):
    # more than MATVEC_CHUNK groups of 3 columns, at the worst-case magnitude
    cols = 3 * (2 * MATVEC_CHUNK + 5)
    rng = np.random.default_rng(1)
    w = np.ones((MATVEC_ROWS + 2, cols), np.int8)
    w[1::2] = -1
    w[4:] = rng.integers(-1, 2, (MATVEC_ROWS - 2, cols))
    x = np.full(cols, -128, np.int8)
    x[cols // 2:] = rng.integers(-128, 128, cols - cols // 2)
    assert native_matvec(w, x, tmp_path) == expect(w, x)


def test_empty_shapes(tmp_path):
    assert native_matvec(np.zeros((0, 5), np.int8), np.ones(5, np.int8), tmp_path) == []
    assert native_matvec(np.zeros((3, 0), np.int8), np.zeros(0, np.int8), tmp_path) == [0, 0, 0]


def test_scratch_shrink_and_grow(tmp_path):
    rng = np.random.default_rng(2)
    shapes = [(70, 500), (5, 7), (66, 1000)]
    src = ""
    for i, (r, c) in enumerate(shapes):
        np.save(tmp_path / f"w{i}.npy", rng.integers(-1, 2, (r, c)).astype(np.int8))
        np.save(tmp_path / f"x{i}.npy", rng.integers(-128, 128, c).astype(np.int8))
        src += f'save_ints("{tmp_path}/y{i}.npy", matvec(load_trits("{tmp_path}/w{i}.npy"), load_ints("{tmp_path}/x{i}.npy")))\n'
    build(src, tmp_path / "prog")
    assert subprocess.run([str(tmp_path / "prog")], timeout=60).returncode == 0
    for i in range(len(shapes)):
        w, x = np.load(tmp_path / f"w{i}.npy"), np.load(tmp_path / f"x{i}.npy")
        assert np.load(tmp_path / f"y{i}.npy").tolist() == expect(w, x)
