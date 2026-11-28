"""The bounded loader preserves storage bytes and conversion validation."""
import numpy as np
import pytest
from test_tensors import compiled, native, test_files_round_trip as files_round_trip
from test_tensors import test_converting_integer_load_still_checks_range as check_range


@native
def test_streamed_exact_storage(monkeypatch, tmp_path):
    monkeypatch.setenv('TERN_TENSOR_STREAM_LOAD', '1')
    monkeypatch.setenv('TERN_GC_STRESS', '1')
    arrays = {d: np.array([np.iinfo(d).min, -1, 0, 1, np.iinfo(d).max], dtype=d)
              for d in ('int8', 'int16', 'int32', 'int64')}
    arrays.update(float32=np.array([np.nan, np.inf, -np.inf, -0., 1.25], dtype='float32'),
                  float64=np.array([np.nan, np.inf, -np.inf, -0., 1.25], dtype='float64'),
                  large=np.arange(1048583, dtype='int16'), empty=np.empty((0, 3), dtype='int16'))
    # Full zero chunks, a nonzero byte late in a chunk, and a partial final
    # chunk. GC stress also exercises recycled destination pages.
    arrays['zeros'] = np.zeros(3 * 1048576 + 17, dtype='int8')
    arrays['sparse'] = arrays['zeros'].copy()
    arrays['sparse'][[1048576 + 31, 3 * 1048576 + 16]] = [-128, 127]
    source = []
    for name, values in arrays.items():
        with (tmp_path / (name + '.npy')).open('wb') as f:
            np.lib.format.write_array(f, values, version=(2, 0))
        source.append(f'save_tensor("{tmp_path}/{name}.out.npy", load_tensor("{tmp_path}/{name}.npy", "{values.dtype}", {values.ndim}))')
    assert compiled('\n'.join(source), tmp_path) == ('', 0)
    for name, values in arrays.items():
        got = np.load(tmp_path / (name + '.out.npy'))
        assert got.shape == values.shape and got.dtype == values.dtype
        assert got.tobytes() == values.tobytes()


@native
def test_streaming_fallbacks(monkeypatch, tmp_path):
    monkeypatch.setenv('TERN_TENSOR_STREAM_LOAD', '1')
    files_round_trip(tmp_path)  # widening, float conversion, npz, and t5


@native
@pytest.mark.parametrize('src,value,dst', [('int16', 128, 'int8'), ('uint8', 255, 'int8'), ('int8', 2, 'trit')])
def test_streaming_preserves_range_errors(monkeypatch, tmp_path, src, value, dst):
    monkeypatch.setenv('TERN_TENSOR_STREAM_LOAD', '1')
    check_range(tmp_path, src, value, dst)


@native
def test_streaming_rejects_truncated_payload(monkeypatch, tmp_path):
    monkeypatch.setenv('TERN_TENSOR_STREAM_LOAD', '1')
    p = tmp_path / 'short.npy'
    np.save(p, np.arange(20, dtype='int16'))
    p.write_bytes(p.read_bytes()[:-1])
    out, status = compiled(f'print(load_tensor("{p}", "int16", 1))', tmp_path)
    assert status != 0 and 'truncated' in out
