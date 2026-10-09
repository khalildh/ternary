"""Narrow integer dtypes in tensor code (tern/README.md "Tensors"): integer `@` of any dtypes by int8 limbs
and SDOT (no int64 copies) gives the exact int64 (wrapping) products of the interpreter, for every layout,
batch broadcast, value range and thread count."""

import pytest

from test_tensors import compiled, interpret, native

DTYPES = ["trit", "int8", "int16", "int32", "int64"]


def vals(name, dtype, shape, seed, bits):
    """a tern line: `name` = a tensor of dtype with values in about [-2^bits, 2^bits) (saturated to the dtype)."""
    n = 1
    for s in shape:
        n *= s
    if bits <= 31:
        v = f"floordiv(rand32([{n}], {seed}, {bits}), {2 ** (31 - bits)}) - {2 ** bits}"
    else:  # wide values: products of 32-bit draws (63: wrapping, any int64)
        v = f"rand32([{n}], {seed}, 1) * rand32([{n}], {seed}, 2) * {2 ** (bits - 63) if bits > 63 else 1}"
        if bits < 63:
            v = f"rshr({v}, {63 - bits})"
        v = f"{v} - rand32([{n}], {seed}, 3)"
    return f"let {name} = cast(reshape({v}, {list(shape)}), \"{dtype}\")"


def matmul_program():
    lines, k = [], 0
    bits = {"trit": [1], "int8": [7], "int16": [5, 15], "int32": [12, 31], "int64": [6, 30, 40, 63]}
    for da in DTYPES:
        for db in DTYPES:
            for ba in bits[da]:
                for bb in bits[db][-1:] if da != "int64" else bits[db]:
                    k += 1
                    lines.append(vals(f"a{k}", da, (5, 37), k, ba))
                    lines.append(vals(f"b{k}", db, (37, 6), 1000 + k, bb))
                    lines.append(vals(f"v{k}", db, (37,), 2000 + k, bb))
                    lines.append(f"print(a{k} @ b{k}, a{k} @ v{k}, a{k}[1] @ b{k}, a{k}[2] @ v{k})")
                    # transposed views and copies on both sides
                    lines.append(f"print(transpose(b{k}) @ transpose(a{k}), a{k} @ transpose(contiguous(transpose(b{k}))),"
                                 f" transpose(contiguous(transpose(a{k}))) @ b{k})")
    # batched, broadcast batch axes, strided (permuted) operands
    lines.append(vals("A", "int16", (2, 3, 4, 33), 7, 15))
    lines.append(vals("Bm", "int32", (3, 33, 5), 8, 20))
    lines.append(vals("C", "int64", (1, 3, 5, 33), 9, 40))
    lines.append("print(A @ Bm, A @ transpose(C, [0, 1, 3, 2]), transpose(A, [1, 0, 2, 3]) @ Bm[0])")
    lines.append("print(transpose(A, [0, 1, 3, 2])[1] @ A[0], A[1][2] @ Bm, A[0][0][1] @ Bm[1])")
    # long dot products (int32 partial sums are flushed every 2^16 products) and the int64 fallback
    lines.append(vals("L", "int16", (2, 70001), 10, 15))
    lines.append(vals("R", "int16", (70001, 3), 11, 15))
    lines.append(vals("W", "int64", (3, 70), 12, 63))
    lines.append("print(L @ R, L[0] @ R, W @ transpose(W), cast(L, \"int32\")[1] @ cast(R, \"int64\"))")
    lines.append(vals("Z", "int32", (0, 4), 13, 31))
    lines.append("print(Z @ cast(R[0..4], \"int32\"), shape(transpose(Z) @ Z))")
    return "\n".join(lines) + "\n"


@native
def test_integer_matmul_any_dtypes(tmp_path):
    src = matmul_program()
    want, code = interpret(src)
    assert code == 0, want
    for env in ({}, {"TERN_THREADS": "1"}, {"TERN_THREADS": "7", "TERN_PAR_MIN": "0"}, {"TERN_MM_LIMBS": "0"}):
        got, code = compiled(src, tmp_path, env)
        assert code == 0, got
        assert got == want, env
