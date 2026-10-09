import math
import random

import pytest

from tern.interp import Interpreter
from tern.runtime import FALSE, INT_MAX, NEG, POS, TRUE, ZERO, TernError, bdivmod, digits, from_digits, to_ternary


def run(src):
    out = []
    result = Interpreter(out=out.append).run(src)
    return result, out


def ev(src):
    return run(src)[0]


# ----------------------------------------------------------- runtime


def test_digit_roundtrip():
    for x in [0, 1, -1, 19, -55, INT_MAX, -INT_MAX] + [random.Random(i).randint(-INT_MAX, INT_MAX) for i in range(200)]:
        assert from_digits(digits(x)) == x


def test_literals():
    assert ev("0t+-0+") == 19
    assert ev("0t+-00+") == 55
    assert ev("0t0") == 0 and ev("0t-") == -1
    assert to_ternary(55) == "0t+-00+"


def test_balanced_remainder():
    rng = random.Random(1)
    for _ in range(2000):
        a, b = rng.randint(-10**6, 10**6), rng.choice([i for i in range(-50, 51) if i])
        q, r = bdivmod(a, b)
        assert a == q * b + r and 2 * abs(r) <= abs(b)
    assert bdivmod(5, 2) == (2, 1) and bdivmod(-5, 2) == (-2, -1)  # ties toward zero


def test_shift_right_is_round_to_nearest():
    for x in range(-500, 501):
        assert ev(f"({x}) >> 2") == round(x / 9)  # 9 is odd, so there are no ties
    assert ev("100 >> 2") == 11 and ev("104 >> 2") == 12 and ev("-104 >> 2") == -12


def test_symmetric_overflow():
    assert ev("INT_MAX + 1") == -INT_MAX
    assert ev("-INT_MAX - 1") == INT_MAX
    assert ev("0t" + "+" * 40) == INT_MAX
    assert ev("1 << 40") == 0  # the only trit shifted out of range


# ------------------------------------------------------------ trits


def test_kleene_tables():
    names = {"'-'": NEG, "'0'": ZERO, "'+'": POS}
    order = [NEG, ZERO, POS]
    for a, va in names.items():
        assert ev(f"-{a}") == order[2 - order.index(va)]
        for b, vb in names.items():
            assert ev(f"{a} & {b}") == min(va, vb, key=order.index)
            assert ev(f"{a} | {b}") == max(va, vb, key=order.index)


def test_rotate_cycles():
    assert [ev(f"rot '{t}'") for t in "-0+"] == [ZERO, POS, NEG]
    assert ev("rot rot rot 0t+-0+") == 19


def test_tritwise_ints_match_digitwise():
    assert ev("tern(0t+-0+ & 0t0+-+)") == "0t--+"
    assert ev("tern(0t+-0+ | 0t0+-+)") == "0t++0+"


def test_comparisons_return_logic():
    assert ev("3 < 5") == TRUE and ev("3 == 5") == FALSE
    assert [ev(f"{a} <=> 5") for a in (3, 5, 7)] == [NEG, ZERO, POS]
    assert ev("1 < 2 & 3 > 4") == FALSE


# ------------------------------------------------------- control flow


def test_match_and_functions():
    src = """
    fn cmp(a, b) {
        return match a <=> b { '-' => "lt", '0' => "eq", '+' => "gt" }
    }
    print(cmp(1, 2), cmp(2, 2), cmp(3, 2))
    """
    assert run(src)[1] == ["lt eq gt"]


def test_closures_and_recursion():
    src = """
    fn fact(n) { if n <= 1 { return 1 } else { return n * fact(n - 1) } }
    fn adder(k) { fn add(x) { return x + k }; return add }
    print(fact(20), adder(5)(10))
    """
    assert run(src)[1] == ["2432902008176640000 15"]


@pytest.mark.parametrize("src, msg", [
    ("match 1 <=> 2 { '-' => 1, '+' => 2 }", "missing '0'"),
    ("match 3 { 1 => 1 }", "add a _ arm"),
    ("if unknown { 1 }", "unknown"),
    ("if '+' { 1 }", "must be logic, got trit"),
    ("if 1 { 1 }", "must be logic, got int"),
    ("1 + '+'", "between int and trit"),
    ("'+' + '+'", "not defined on trits"),
    ("1 / 0", "division by zero"),
    ("1 < 2 < 3", "don't chain"),
    ("y", "undefined name"),
    ("0t", "after 0t"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        ev(src)


# ------------------------------------------------------------ tensors


def test_bitplane_matvec_matches_numpy(tmp_path):
    import numpy as np
    from tern import tensors

    rng = np.random.default_rng(0)
    for rows, cols in [(1, 1), (5, 63), (7, 64), (3, 129), (16, 768)]:
        w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
        x = rng.integers(-128, 128, cols).astype(np.int8)
        x[:2] = [-128, 127][: min(2, cols)]
        np.save(tmp_path / "w.npy", w)
        np.save(tmp_path / "x.npy", x)
        _, out = run(f'print(matvec(load_trits("{tmp_path}/w.npy"), load_ints("{tmp_path}/x.npy")))')
        got = tensors.matvec(tensors.load_trits(tmp_path / "w.npy"), tensors.load_ints(tmp_path / "x.npy"))
        assert got.values == (w.astype(np.int64) @ x.astype(np.int64)).tolist()
        assert out[0].startswith("<ints")


# ------------------------------------------------------ floats, lists


def test_float_semantics():
    assert ev("1.5 + 2.25") == 3.75 and ev("7.0 / 2.0") == 3.5 and ev("-1.5") == -1.5
    assert ev("1.5 < 2.0") == TRUE and ev("2.0 <=> 2.0") == ZERO
    assert ev("int(2.5)") == 2 and ev("int(3.5)") == 4 and ev("int(-0.6)") == -1
    assert ev("float(7)") == 7.0


def test_float_division_by_zero_is_ieee():
    assert ev("1.0 / 0.0") == math.inf and ev("-1.0 / 0.0") == -math.inf and ev("1.0 / -0.0") == -math.inf
    assert math.isnan(ev("0.0 / 0.0"))


@pytest.mark.parametrize("src, msg", [
    ("1 + 1.5", "between int and float"),
    ("1.5 % 2.0", "not defined on floats"),
    ("1.5 & 2.0", "not defined on floats"),
    ("[1, 2][2]", "out of range"),
    ("[1, 2][1.0]", "index must be an int"),
])
def test_float_and_list_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        ev(src)


def test_lists_and_push():
    _, out = run("let a = []\npush(a, 3)\npush(a, [4, 5])\nprint(len(a), a[0], a[1][1])")
    assert out == ["2 3 5"]


# ------------------------------------------------- decoder builtins vs MLX


def test_decoder_builtins_match_mlx():
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from tern import tensors

    rng = np.random.default_rng(0)
    heads, hd, T = 4, 16, 5
    x = rng.standard_normal(heads * hd).astype(np.float32)

    # RoPE at position 3 equals MLX's non-traditional RoPE on the 4th row of a sequence.
    seq = mx.array(rng.standard_normal((1, heads, T, hd)).astype(np.float32))
    ref = np.array(nn.RoPE(hd)(seq))[0, :, 3].reshape(-1)
    got = tensors.rope(tensors.FloatVector(np.array(seq)[0, :, 3].reshape(-1)), 3, heads).data
    assert np.allclose(got, ref, atol=1e-5)

    # Attention of the last query over all keys equals causal SDPA's last row.
    q, k, v = (mx.array(rng.standard_normal((1, heads, T, hd)).astype(np.float32)) for _ in range(3))
    ref = np.array(mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask="causal"))[0, :, -1]
    rows = lambda a: [tensors.FloatVector(np.array(a)[0, :, t].reshape(-1)) for t in range(T)]
    got = tensors.attend(rows(q)[-1], rows(k), rows(v), heads).data.reshape(heads, hd)
    assert np.allclose(got, ref, atol=1e-5)

    # rmsnorm and int8 quantization.
    w = rng.standard_normal(x.size).astype(np.float32)
    ref = np.array(mx.fast.rms_norm(mx.array(x), mx.array(w), 1e-5))
    assert np.allclose(tensors.rmsnorm(tensors.FloatVector(x), tensors.FloatVector(w)).data, ref, atol=1e-5)
    qr = tensors.quantize(tensors.FloatVector(x))
    assert max(map(abs, qr.fields["ints"].values)) == 127
    assert np.allclose(np.array(qr.fields["ints"].values) / qr.fields["scale"], x, atol=0.5 / qr.fields["scale"] + 1e-9)
