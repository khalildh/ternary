"""Packed trit tensors, dtype "ptrit" (docs/LANGUAGE.md §31, tern/README.md "Tensors"): stored in the matmul
kernels' layout (3 trits per byte, rows interleaved in blocks of 64), read and written by the tensor ops.
Interpreter == compiled for every element value and position at odd sizes (block and byte-group edges), views
(rows, slices, transposes) and writes through them, assignment, conversions, sharing with the builtin `trits`
values, `@` on the kernels, every thread count and device; and the integer trit update written with them
(examples/trit_update.tern) == the spec, tern/intref_update.py, step by step."""

import os
import subprocess

import pytest

from tern import target
from tern.compiler import build
from test_tensors import compiled, interpret, native

from ternary.paths import ROOT

SHAPES = [(1, 1), (1, 5), (3, 1), (5, 7), (64, 3), (65, 4), (63, 66), (67, 130), (130, 67), (2, 200)]

HELPERS = """
fn rtrits(R, C, seed) -> tensor[trit, 2] { return cast(floordiv(rand32([R, C], seed, 1), 1431655766) - 1, "trit") }
fn ri8(shape0, n, seed) { return cast(floordiv(rand32([shape0 * n], seed, 2), 16843009) - 128, "int8") }
fn ck(t: tensor[int64, 2]) -> int {   # a position-sensitive checksum
    let f = reshape(t, [-1])
    return tsum(f * (rand32([len(f)], 99, 1) - 2147483648)) % 1000000007
}
fn eqi(a: ints, b: ints) {
    if len(a) != len(b) { return false }
    for i in 0..len(a) {
        if a[i] != b[i] { return false }
    }
    return true
}
fn diff(p: tensor[ptrit, 2], d: tensor[trit, 2]) -> int {   # element by element, through p[i][j]
    let n = 0
    for i in 0..shape(d)[0] {
        for j in 0..shape(d)[1] {
            if p[i][j] != d[i][j] { n = n + 1 }
        }
    }
    return n
}
"""


def shape_block(R, C, k):
    s = 10 * k + 1
    lo, hi = R // 3, R - R // 3
    j = C // 2
    return f"""
let d{k} = rtrits({R}, {C}, {s})
let p{k} = cast(d{k}, "ptrit")
print(shape(p{k}), len(p{k}), diff(p{k}, d{k}), to_ints(cast(p{k}, "int8")))
let q{k} = transpose(p{k})
let dq{k} = transpose(d{k})
let nq{k} = 0
for i in 0..{C} {{
    for r in 0..{R} {{
        if q{k}[i][r] != dq{k}[i][r] {{ nq{k} = nq{k} + 1 }}
    }}
}}
print(nq{k}, cast(p{k}[{R - 1}], "int8") == cast(d{k}[{R - 1}], "int8"), cast(q{k}[{j}], "int8") == cast(dq{k}[{j}], "int8"))
print(cast(p{k}[{lo}..{hi}], "int8") == cast(d{k}[{lo}..{hi}], "int8"), cast(q{k}[1..{C}], "int8") == cast(dq{k}[1..{C}], "int8"))
# writes through views: an element of a transposed view, a row, a slice, a column (assign), a scalar fill
q{k}[{j}][{R - 1}] = '-'
dq{k}[{j}][{R - 1}] = '-'
p{k}[{lo}] = tensor_of_row(d{k}, {R - 1 - lo})
d{k}[{lo}] = d{k}[{R - 1 - lo}]
assign(p{k}[{lo}..{hi}], rot(d{k}[{lo}..{hi}]))
assign(d{k}[{lo}..{hi}], rot(d{k}[{lo}..{hi}]))
assign(q{k}[{C - 1}], tensor_of_col(d{k}, 0))
assign(dq{k}[{C - 1}], contiguous(dq{k}[0]))
assign(q{k}[0..{(C + 1) // 2}], '+')
assign(dq{k}[0..{(C + 1) // 2}], '+')
print(diff(p{k}, d{k}), ck(cast(p{k}, "int64")) == ck(cast(d{k}, "int64")))
# elementwise ops read the trits (trit results), mixed with dense trits
print(cast(p{k} + d{k}, "int8") == cast(d{k} + d{k}, "int8"), cast(-p{k} & d{k}, "int8") == cast(-d{k} & d{k}, "int8"),
      tsum(tsum(cast(abs(p{k}), "int64"))) == tsum(tsum(cast(abs(d{k}), "int64"))), cast(p{k}, "ptrit") == p{k})
# fused chains read a ptrit leaf in place (whole, transposed, sliced, a row broadcast over rows, a column)
print(tsum(tsum(cast(p{k}, "int64") * 3 - cast(d{k}, "int64") * 3)), tsum(tsum(cast(q{k}, "int64") * 2 - cast(dq{k}, "int64") * 2)),
      tsum(tsum(cast(q{k}[{C // 3}..{C}], "int64") - cast(dq{k}[{C // 3}..{C}], "int64"))),
      tsum(tsum(cast(p{k}, "int64") + cast(p{k}[{R // 2}], "int64") * 5)) == tsum(tsum(cast(d{k}, "int64") + cast(d{k}[{R // 2}], "int64") * 5)),
      tsum(cast(q{k}[{C - 1}], "int64") * 7 + 1) == tsum(cast(dq{k}[{C - 1}], "int64") * 7 + 1))
# @ on the packed matrix (W x, W^T e, x W^T, e W, W X, W^T E) against the dense trits
let x{k} = ri8(1, {C}, {s})
let e{k} = ri8(1, {R}, {s + 1})
let X{k} = reshape(ri8(5, {C}, {s + 2}), [5, {C}])
let E{k} = reshape(ri8(3, {R}, {s + 3}), [3, {R}])
print(p{k} @ x{k} == d{k} @ x{k}, transpose(p{k}) @ e{k} == transpose(d{k}) @ e{k}, X{k} @ transpose(p{k}) == X{k} @ transpose(d{k}))
print(E{k} @ p{k} == E{k} @ d{k}, p{k} @ transpose(X{k}) == d{k} @ transpose(X{k}), transpose(p{k}) @ transpose(E{k}) == transpose(d{k}) @ transpose(E{k}))
print(cast(X{k} @ transpose(p{k}), "int16") == cast(X{k} @ transpose(d{k}), "int16"), x{k} @ transpose(p{k}) == x{k} @ transpose(d{k}),
      p{k}[0..1] @ x{k} == d{k}[0..1] @ x{k}, cast(X{k}, "int64") @ transpose(p{k}) == X{k} @ transpose(d{k}))
print(ck(X{k} @ transpose(p{k})), ck(E{k} @ p{k}))
"""


def program():
    src = HELPERS + """
fn tensor_of_row(d: tensor[trit, 2], i) -> tensor[ptrit, 1] { return cast(d[i], "ptrit") }
fn tensor_of_col(d: tensor[trit, 2], j) -> tensor[trit, 1] { return contiguous(transpose(d)[j]) }
"""
    for k, (R, C) in enumerate(SHAPES):
        src += shape_block(R, C, k)
    # sharing with the builtin trits values: packed(w) and to_trits of a whole ptrit matrix are the same storage
    src += """
let w = to_trits(rtrits(70, 9, 5))
let pw = packed(w)
pw[69][8] = '+'
pw[0][0] = '-'
assign(transpose(pw)[4], '0')
let back = to_trits(pw)
print(eqi(trits_ints(w), trits_ints(back)), trits_ints(w)[0], trits_ints(w)[629], trits_ints(w)[4], trits_ints(w)[67 * 9 + 4])
let mv = matvec(w, to_ints(ri8(1, 9, 3)))
print(eqi(to_ints(pw @ ri8(1, 9, 3)), mv), eqi(to_ints(tensor_of(w)), to_ints(cast(pw, "int8"))))
let part = to_trits(pw[1..70])   # a view of part of the matrix: a copy
pw[1][1] = rot(pw[1][1])
print(trits_ints(part)[1] != trits_ints(w)[10])
let all = to_trits(transpose(transpose(pw[0..70])))   # a view of all of it: the matrix itself
pw[2][2] = rot(pw[2][2])
print(trits_ints(all)[20] == trits_ints(w)[20], trits_ints(to_trits(tensor([['+', '-']], "ptrit")))[1])
# construction, rank 1, printing, files
let z = zeros("ptrit", [2, 3])
z[1][2] = '+'
let r1 = tensor(['+', '-', '0', '+'], "ptrit")
r1[3] = '-'
print(z, r1, cast(tensor([5, -7, 0], "int64"), "ptrit"), r1 @ tensor([1, 2, 3, 4], "int8"))
save_tensor("ptrit_test.npy", pw)
print(load_tensor("ptrit_test.npy", "ptrit", 2) == pw, cast(load_tensor("ptrit_test.npy", "trit", 2), "int8") == cast(pw, "int8"))
"""
    return src


def run_both(src, tmp_path, envs=({},)):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        want, code = interpret(src)
        assert code == 0, want
        outs = [compiled(src, tmp_path, env) for env in envs]
    finally:
        os.chdir(cwd)
    return want, outs


@native
def test_dense_int8_packing(tmp_path):
    src = (ROOT / "tests/wasm_pack_int8.tern").read_text()
    expected = interpret(src)
    assert expected == ("int8 packing exact\n", 0)
    assert compiled(src, tmp_path) == expected


def test_ptrit_interpreter_checks(tmp_path, monkeypatch):
    """the interpreter's own comparisons with dense trits all hold"""
    monkeypatch.chdir(tmp_path)  # (save_tensor writes a scratch .npy)
    out, code = interpret(program())
    assert code == 0, out
    lines = out.splitlines()
    assert not any("false" in line for line in lines if not line.startswith("[")), out[-3000:]
    for k, (R, C) in enumerate(SHAPES):  # no element differs, read or after the writes
        assert lines[k * 10].startswith(f"[{R}, {C}] {R} 0 "), lines[k * 10][:80]
        assert lines[k * 10 + 5].startswith("0 0 0 true true"), lines[k * 10 + 5]


@native
def test_ptrit_compiled_equals_interpreter(tmp_path):
    """every printed value, for 1, 2 and 8 threads"""
    src = program()
    want, outs = run_both(src, tmp_path, ({"TERN_THREADS": "1"}, {"TERN_THREADS": "2"}, {"TERN_THREADS": "8"}))
    for got, code in outs:
        assert code == 0, got
        assert got == want


@native
@pytest.mark.skipif(not target.METAL, reason="needs Metal")
def test_ptrit_matmul_gpu(tmp_path):
    """@ on packed matrices on the GPU (the BitLinear kernels and the transposed walk on Metal) == CPU ==
    interpreter, matrices large enough to route there with TERN_DEVICE=gpu"""
    src = HELPERS + """
let d = rtrits(300, 257, 1)
let p = cast(d, "ptrit")
let X = reshape(ri8(40, 257, 2), [40, 257])
let E = reshape(ri8(40, 300, 3), [40, 300])
print(ck(X @ transpose(p)), ck(E @ p), ck(p @ transpose(X)), ck(transpose(p) @ transpose(E)))
print(X @ transpose(p) == X @ transpose(d), E @ p == E @ d, p @ ri8(1, 257, 4) == d @ ri8(1, 257, 4))
let E2 = reshape(ri8(70, 300, 5), [70, 300])                  # past the CPU's batch thresholds: decoded + SDOT
let X2 = reshape(ri8(20, 257, 6), [20, 257])                  # below: the kernels on the packed bytes
print(E2 @ p == E2 @ d, transpose(p) @ transpose(E2) == transpose(d) @ transpose(E2), ck(E2 @ p),
      cast(X2 @ transpose(p), "int32") == cast(X2 @ transpose(d), "int32"), p @ transpose(X2) == d @ transpose(X2))
"""
    want, _ = interpret(src)
    exe = tmp_path / "mm"
    build(src, exe)
    outs = {}
    for dev in ("cpu", "gpu", "auto"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                           env={**os.environ, "TERN_DEVICE": dev, "TERN_METAL_LOG": "1"})
        assert r.returncode == 0, r.stderr
        outs[dev] = r
    for dev, r in outs.items():
        assert r.stdout == want, dev
    assert "false" not in want
    log = outs["gpu"].stderr
    assert log.count("matmul") + log.count("tmm") >= 4, log[-2000:]


def test_ptrit_errors():
    for src, msg in [
        ('let z = zeros("ptrit", [2, 3, 4])', "a ptrit tensor has rank 1 or 2"),
        ('let p = cast(zeros("trit", [2]), "ptrit")\np[2] = \'+\'', "index 2 out of range"),
        ('let p = zeros("ptrit", [2, 3])\nassign(p, zeros("trit", [3, 3]))', "does not fit"),
    ]:
        out, code = interpret(src)
        assert code == 1 and msg in out, out


# ---------------------------------------------------------------- the trit update written with ptrit tensors

# Every step's inputs and results are saved (save_ints) into the directory {o}; the test replays the same steps
# with tern/intref_update.py (the spec) and compares the flips, trits, accumulators and statistics after each.
TU = """
import trit_update as U

fn rnd_trits(R, C, seed) -> tensor[trit, 2] { return cast(floordiv(rand32([R, C], seed, 1), 1431655766) - 1, "trit") }

fn put(name, v: ints) { save_ints("{o}/" + name + ".npy", v) }

# gradients: a scale per step (1: the whole int32 range; a spike after small steps saturates the pressure)
fn check(k, R, C, scales, fused, frac) {
    let w0 = rnd_trits(R, C, R * 7 + C)
    let wt = cast(w0, "ptrit")
    let seed = 123456789 + R * 4294967296
    let st = U.state_frac(wt, seed, frac)
    put(format("{}_w0", k), to_ints(cast(w0, "int8")))
    let fl = ints_zeros(len(scales))
    for t in 1..len(scales) + 1 {
        let eta = 7864 * t
        let gamma = 200 * t
        let p = format("{}_{}_", k, t)
        if fused {
            let T = 5 + t
            let tau = cast(floordiv(rand32([T, R], 8, t), 1431655766) - 1, "trit")
            let s = floordiv(rand32([T], 9, t), 8388608 * scales[t - 1]) - 256 / scales[t - 1]
            let x = cast(floordiv(rand32([T, C], 10, t), 33554432) - 64, "int8")
            put(p + "tau", to_ints(cast(tau, "int8")))
            put(p + "s", to_ints(s))
            put(p + "x", to_ints(x))
            fl[t - 1] = U.update_fused(wt, st, tau, s, x, eta, gamma)
        } else {
            let G = (rand32([R, C], 77, t) - 2147483648) / scales[t - 1]
            put(p + "g", to_ints(G))
            fl[t - 1] = U.update(wt, st, G, eta, gamma)
        }
        put(p + "w", to_ints(cast(wt, "int8")))
        put(p + "a", U.acc_ints(st))
        put(p + "st", U.stats(st))
    }
    put(format("{}_flips", k), fl)
    print(R, C, fused, U.stats(st))
}

check(0, 5, 7, [1, 1, 1, 1], false, 0)
check(1, 64, 3, [1000, 1000, 1000], false, 0)
check(2, 130, 67, [30, 30, 30, 30, 30], false, 0)
check(3, 1, 1, [1, 1, 1], false, 0)
check(4, 100, 200, [100000000, 100000000, 100000000], false, 0)
check(5, 66, 129, [1000000, 1000000, 1000000, 1, 1000000, 1000000], false, 0)
check(6, 65, 70, [1, 1, 2, 4], true, 0)
check(7, 3, 300, [1, 8, 1], true, 0)
check(8, 130, 67, [30, 30, 30, 30, 30], false, 5)
check(9, 66, 129, [1000000, 1000000, 1000000, 1, 1000000, 1000000], false, 5)
check(10, 65, 70, [1, 1, 2, 4], true, 5)
check(11, 64, 3, [1000, 1000, 1000], false, 2)
"""
TU_CASES = [(5, 7, 4, False, 0), (64, 3, 3, False, 0), (130, 67, 5, False, 0), (1, 1, 3, False, 0),
            (100, 200, 3, False, 0), (66, 129, 6, False, 0), (65, 70, 4, True, 0), (3, 300, 3, True, 0),
            (130, 67, 5, False, 5), (66, 129, 6, False, 5), (65, 70, 4, True, 5),
            (64, 3, 3, False, 2)]  # rows, cols, steps, fused, accumulator fraction bits


def tu_check(o):
    """Replay every step of TU's saved inputs with the spec (tern/intref_update.py), against its saved results:
    step by step, full-range gradients, the spike (case 5, step 4: a full-range gradient after small ones), step
    1's two-pass path (every case), the fused gradient from (tau, s, x), finer accumulators (cases 8-11: 5 and 2
    fractional bits; their values span more than whole levels). Returns the number of flips seen."""
    from tern import intref_update as IU
    np = pytest.importorskip("numpy")
    ld = lambda name: np.load(o / f"{name}.npy")
    total = 0
    for k, (R, C, steps, fused, frac) in enumerate(TU_CASES):
        W = ld(f"{k}_w0").reshape(R, C).astype(np.int8)
        st = IU.TrainState(R, C, 123456789 + R * 4294967296, frac)
        flips = ld(f"{k}_flips")
        for t in range(1, steps + 1):
            p = f"{k}_{t}_"
            if fused:
                T = 5 + t
                G = IU.outer_grad(ld(p + "tau").reshape(T, R), ld(p + "s"), ld(p + "x").reshape(T, C))
            else:
                G = ld(p + "g").reshape(R, C)
            f = IU.apply_update(W, st, G, 7864 * t, 200 * t)
            assert flips[t - 1] == f, (k, t, "flips")
            assert np.array_equal(ld(p + "w").reshape(R, C), W), (k, t, "trits")
            assert np.array_equal(ld(p + "a").reshape(R, C), st.acc), (k, t, "accumulators")
            assert ld(p + "st").tolist() == st.stats(), (k, t, "stats")
            total += f
    assert np.abs(ld("5_4_g")).max() > 1 << 30 and np.abs(ld("5_3_g")).max() < 1 << 12  # the spike
    assert np.abs(ld("8_5_a")).max() > 4 and len(np.unique(ld("8_5_a"))) > 9   # finer than whole levels
    return total


def test_trit_update_tern_equals_spec_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    out, code = interpret(TU.replace("{o}", str(tmp_path)))
    assert code == 0, out
    assert len(out.splitlines()) == len(TU_CASES)
    assert tu_check(tmp_path) > 1000


@native
def test_trit_update_tern_equals_spec_compiled(tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    o = tmp_path / "o"
    o.mkdir()
    src = TU.replace("{o}", str(o))
    want, code = interpret(src)
    assert code == 0, want
    for env in ({"TERN_THREADS": "1"}, {"TERN_THREADS": "8"}, {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}):
        for f in o.glob("*.npy"):
            f.unlink()
        got, code = compiled(src, tmp_path, env)
        assert code == 0 and got == want, (env, got)
        tu_check(o)


def test_trit_update_errors(monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    head = 'import trit_update as U\nlet w = zeros("ptrit", [2, 3])\nlet st = U.state(w, 1)\n'
    for body, msg in [
        ('U.update(w, st, tensor([[0, 0, 2147483648], [0, 0, 0]], "int64"), 1, 1)', "trit_update: gradient must fit int32"),
        ('U.update(w, st, zeros("int64", [2, 3]), -1, 1)', "trit_update: eta must be in [0, 2^31)"),
        ('U.update(w, st, zeros("int64", [2, 3]), 1, 65537)', "trit_update: gamma must be in [0, 65536]"),
        ('U.update(w, st, zeros("int64", [3, 2]), 1, 1)', "trit_update: a gradient of shape [3, 2] for weights [2, 3]"),
        ('U.state_frac(w, 1, 6)', "trit_update: accumulator fraction bits must be in 0..5"),
    ]:
        out, code = interpret(head + body)
        assert code == 1 and msg in out, out


# ---------------------------------------------------------------- the integer model as tensors (examples/imodel_tensor.tern)

IM_PROG = """
import imodel_tensor as IM

let a = args()
let M = IM.load(a[0])
let B = load_imodel(a[0])
let L = M.layers[1]
let x = cast(floordiv(rand32([shape(L.down.w)[1]], 3, 1), 16843009) - 128, "int8")
print(len(M.layers), M.n_heads, shape(L.down.w), L.down.scale, L.down.shift, L.down.bits, shape(M.embed_q), len(M.silu))
print(L.down.w @ x == tensor_of(matvec(B.layers[1].down.w, to_ints(x))))
if len(a) > 1 {
    IM.save(a[1], M)
    IM.save(a[2], IM.of_builtin(B))
    save_imodel(a[3], B)
}
"""


def _imodel(tmp_path):
    from tern import intref as R
    from test_int_forward import random_float_model
    np = pytest.importorskip("numpy")
    m = R.quantize_model(random_float_model(4, vocab=37, dim=32, heads=2, ffn=67))
    np.savez(tmp_path / "m.npz", **m)
    return tmp_path / "m.npz"


@native
def test_imodel_tensor_load_save(tmp_path, monkeypatch):
    """load in tern (ptrit weights) == load_imodel; save in tern == save_imodel's arrays, interpreted (load) and
    compiled (load and save)"""
    from phase2.check_train_int import compare_models
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    path = _imodel(tmp_path)
    (tmp_path / "im.tern").write_text(IM_PROG)
    r = subprocess.run([os.sys.executable, "-m", "tern", str(tmp_path / "im.tern"), str(path)], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    build(IM_PROG, tmp_path / "im", str(tmp_path / "im.tern"))
    outs = [tmp_path / f"o{i}.npz" for i in range(3)]
    c = subprocess.run([str(tmp_path / "im"), str(path), *map(str, outs)], capture_output=True, text=True, timeout=120)
    assert c.returncode == 0, c.stderr
    assert c.stdout == r.stdout and r.stdout.splitlines()[1] == "true", (r.stdout, c.stdout)
    for o in outs[:2]:
        bad, n = compare_models(o, outs[2])
        assert not bad and n == 71, bad
        bad, _ = compare_models(o, path)
        assert not bad
