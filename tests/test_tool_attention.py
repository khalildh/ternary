"""Native compiled-skill attention matches the independent integer reference."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tern import intref as R


@pytest.fixture(scope="module")
def attention(tmp_path_factory):
    work = tmp_path_factory.mktemp("tool-attention")
    source = Path(__file__).resolve().parents[1] / "space/web/tool_nets.c"
    wrapper = work / "probe.c"
    wrapper.write_text('#include "' + str(source) + '"\n' + r'''
void probe(int m, int nq, int nv, int count, const i64 *query,
           i32 *keys, i32 *values, i64 *output, i64 *probabilities) {
    TNState state = {0};
    TNState *previous = tn_active;
    tn_active = &state;
    state.e = calloc(count, 8); state.s = calloc(count, 8);
    Tool *t = &state.T[0];
    t->q = calloc(nq > nv ? nq : nv, 8);
    t->vals = calloc(nq + nv, 8);
    memcpy(t->vals, query, nq * 8);
    i32 *indices = calloc(nq + nv, 4);
    i64 *coefficients = calloc(nq, 8);
    for (int i = 0; i < nq + nv; i++) indices[i] = i;
    for (int i = 0; i < nq; i++) coefficients[i] = 1;
    Head h = {.m=m, .nq=nq, .nv=nv, .nqt=nq, .qc=indices, .qw=indices,
              .qa=coefficients, .K=keys, .V=values, .o=indices+nq};
    tn_attend(t, &h, count-1);
    memcpy(output, t->vals+nq, nv*8);
    memcpy(probabilities, state.e, count*8);
    free(state.e); free(state.s); free(t->q); free(t->vals);
    free(indices); free(coefficients);
    tn_active = previous;
}
void exponent(int count, const i64 *input, i64 *output) {
    for (int i = 0; i < count; i++) output[i] = tn_iexp(input[i]);
}
''')
    libpath = work / "probe.dylib"
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(wrapper), "-o", str(libpath)], check=True)
    lib = ctypes.CDLL(str(libpath))
    lib.probe.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*5
    lib.probe.restype = None
    lib.exponent.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.exponent.restype = None
    return lib


@pytest.mark.parametrize("distribution", ["dense", "one_hot", "mixed"])
@pytest.mark.parametrize("count,nv", [(1, 1), (17, 33), (257, 257)])
def test_attention_value_accumulation_is_exact(attention, distribution, count, nv):
    rng = np.random.default_rng(92)
    m, nq = 3, 5
    q = rng.integers(-20, 20, nq, dtype=np.int64)
    k = rng.integers(-3000, 3000, (count, nq), dtype=np.int32)
    v = rng.integers(-(2**31), 2**31, (count, nv), dtype=np.int32)
    if distribution == "dense":
        q[:] = 0
    elif distribution == "one_hot":
        q[:] = 0; q[0] = 8192
        k[:] = 0; k[count//2, 0] = 32768
    expected_p = R.isoftmax(R.iscores(q[None] * (1 << (6+m)), k.astype(np.int64), 4**m, exact=True))
    expected = R.rshr(R.sat(R.rshr(R._mm(expected_p, v.astype(np.int64), exact=True),
                                  R.F_P+R.F_H-R.F_X), 32), 5)[0]
    out, probabilities = np.zeros(nv, np.int64), np.zeros(count, np.int64)
    attention.probe(m, nq, nv, count, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                    out.ctypes.data, probabilities.ctypes.data)
    np.testing.assert_array_equal(probabilities, expected_p[0])
    np.testing.assert_array_equal(out, expected)
    if distribution == "dense":
        assert np.count_nonzero(probabilities) == count
    if distribution == "one_hot":
        assert np.count_nonzero(probabilities) == 1


def test_integer_exponent_cutoff_matches_reference(attention):
    values = np.array(sorted({min(0, -z*R.LN2_S+d) for z in range(44) for d in (-1, 0, 1)}
                             | {-(2**50)}), dtype=np.int64)
    got = np.zeros_like(values)
    attention.exponent(len(values), values.ctypes.data, got.ctypes.data)
    np.testing.assert_array_equal(got, R.iexp(values))
