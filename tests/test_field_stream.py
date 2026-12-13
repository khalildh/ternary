"""Bounded stream invariants. Native tests require a supported Linux CPU."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from scripts.research.field_cpu.audit import STATE, validate_state
from scripts.research.field_cpu.pilot import ROOT

SRC = ROOT / "scripts/research/field_cpu"


def make_state(seen):
    data = np.zeros(1, STATE)
    data["seen"] = seen
    layer = data["layers"]
    layer["mass"][:, :, 0] = seen - 33
    layer["sums"][:, :, 0] = -(seen - 33) // 2
    layer["raw"][:, :, 1] = -1
    return data


def test_state_integrity():
    data = make_state(4194304)
    validate_state(data.tobytes(), 4194304)
    for delta in [1, -1]:
        with pytest.raises(ValueError, match="size"):
            validate_state(data.tobytes()[delta:], 4194304)
    with pytest.raises(ValueError, match="length"):
        validate_state(data.tobytes(), 131072)
    data["layers"]["raw"][0, 5, 1, 3] = 42
    with pytest.raises(ValueError, match="centroid"):
        validate_state(data.tobytes(), 4194304)
    data["layers"]["mass"][0, 7, 1] = 1
    with pytest.raises(ValueError, match="positions"):
        validate_state(data.tobytes(), 4194304)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    if not sys.platform.startswith("linux") or not shutil.which("gcc"):
        pytest.skip("requires Linux and GCC")
    flags = Path("/proc/cpuinfo").read_text().split()
    if not {"avx512_vnni", "avx512bw", "avx512f"}.issubset(flags):
        pytest.skip("requires AVX-512 VNNI")
    folder = tmp_path_factory.mktemp("stream")
    # Test the scan without any model weights or a model forward.
    stub = folder / "search.c"
    stub.write_text('#include "reader.c"\nvoid set_limit(int n) { M.V = 177147; state.seen = n; }\n')
    so = folder / "check.so"
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-fwrapv", "-fPIC", "-shared",
                    "-I", str(SRC), str(stub), "-o", str(so)], check=True)
    return so


def test_archive_boundaries(native, tmp_path):
    lib = ct.CDLL(str(native))
    lib.field_search.restype = ct.c_int64
    path = tmp_path / "archive.i32"
    ids = np.zeros(33000, "<i4")
    phrase = [10, 11, 12, 13, 14, 15]
    for pos in (80, 16382, 32800):
        ids[pos:pos+6] = phrase
    ids[32000:32003] = phrase[:3]
    ids.tofile(path)

    def search(n, query=phrase, weighted=False):
        lib.set_limit(n)
        lib.field_reset_query()
        for token in query:
            assert lib.field_add(token) == 0
        return lib.field_search(os.fsencode(path), int(weighted))

    assert search(64) == -1
    assert search(16384) == 80
    assert search(32768) == 16382  # crosses a page, ties prefer latest, ignores future
    assert search(33000) == 32800
    assert search(32768, [10, 11]) == -1
    assert search(32768, [7, *phrase, 8]) == 16382
    assert search(32768, weighted=True) == 16382
    # A rare three-token phrase beats a longer, very common run of zeros.
    assert search(32768, [0, 0, 0, 0, 0, 7, 11, 12, 13], weighted=True) == 16383
    assert search(34000) == -2  # truncated input


@pytest.mark.real_checkpoint
def test_next6_stream_replay(native, tmp_path):
    """With the local pinned weights, check a split run against one contiguous run."""
    src = os.environ.get("TERN_FIELD_MODEL")
    if not src:
        pytest.skip("set TERN_FIELD_MODEL to the public model directory")
    code = """
from pathlib import Path
import sys
import numpy as np
from scripts.research.field_cpu.pilot import Stream, ptr
from scripts.research.field_cpu.audit import validate_state
d = Stream(Path(sys.argv[1]), Path(sys.argv[2]))
x = np.random.default_rng(29).integers(0, 177147, size=384, dtype=np.int32)
for n in (1, 7, 32, 128):
    assert d.lib.stream_check(ptr(x), n) == 0
assert d.lib.stream_ingest(ptr(x), 127) != 0
assert d.lib.stream_seen() == 0
assert d.lib.stream_ingest(ptr(x), 128) == 0
snap = Path(sys.argv[3])
snap.write_bytes(d.snapshot())
assert d.lib.stream_ingest(ptr(x[128:]), 256) == 0
expected = d.snapshot()
validate_state(expected, 384)
assert d.lib.stream_check(ptr(x), 128) == 0
assert d.lib.stream_next(ptr(x), 17) >= 0
assert d.snapshot() == expected
d.load(snap)
for i in (128, 256):
    assert d.lib.stream_ingest(ptr(x[i:]), 128) == 0
assert d.snapshot() == expected
"""
    subprocess.run([sys.executable, "-c", code, src, native, tmp_path / "saved"], cwd=ROOT, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"), timeout=180)
