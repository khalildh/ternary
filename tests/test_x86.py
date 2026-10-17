"""The x86-64 target (tern/x86.py, tern/rt_x86.c; docs/linux.md "x86-64"): the translation of the compiler's ARM64
assembly. The rest of the suite runs every compiled program natively on an x86-64 Linux host; these tests pin the
translator's own invariants and run the cases most likely to break (flags, calls, wide constants) where they can."""

import glob
import re
import subprocess
from pathlib import Path

import pytest

from tern import compiler, target
from tern.interp import Interpreter
from tern.runtime import TernError
from tern.x86 import STACK_ARGS, to_x86

ROOT = Path(__file__).resolve().parent.parent

needs_x86 = pytest.mark.skipif(not (target.X86 and target.RUNS_COMPILED), reason="needs an x86-64 Linux host")


def c_functions_with_stack_args():
    """The runtime's non-static C functions with more than 6 integer (non-floating-point) parameters."""
    txt = "".join(Path(f).read_text() for f in sorted(glob.glob(str(ROOT / "tern" / "rt*.[cm]"))))
    out = set()
    for m in re.finditer(r"^(?!static)[A-Za-z_][\w \*]*?\b(\w+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*\{", txt, re.M):
        params = m[2].strip()
        if params in ("", "void"):
            continue
        ps = [p.strip() for p in re.split(r",(?![^()]*\))", params)]
        if len([p for p in ps if not re.match(r"(const )?(double|float)\b", p)]) > 6:
            out.add(m[1])
    return out


def test_stack_args_list_matches_the_runtime():
    assert STACK_ARGS == c_functions_with_stack_args()


def test_translation_of_snippets():
    """Hand-written ARM64 (the forms the code generators emit) translates; the matvec kernel is dropped."""
    asm = "\n".join([
        ".section __TEXT,__text,regular,pure_instructions", ".globl _f", ".p2align 2", "_f:",
        "    stp x29, x30, [sp, #-32]!", "    mov x29, sp",
        "    movz x24, #0, lsl #48", "    movk x24, #0x7ff0, lsl #48",  # (+inf's bits: past tern's int range)
        "    movn x25, #0", "    mov x6, #5", "    ldr x7, [x24, x25, lsl #3]",
        "    cmp x0, x28", "    ccmn x0, x28, #8, le", "    b.lt Lslow",
        "    fmov d0, x0", "    fmov d1, x1", "    fcmp d0, d1", "    cset x0, eq", "    csel x1, x2, x3, mi",
        "    sdiv x2, x2, x10", "    smulh x3, x2, x15", "    msub x0, x1, x2, x0",
        "Lslow:", "    ldp x29, x30, [sp], #32", "    ret",
        ".globl _tern_matvec_kernel", "_tern_matvec_kernel:", "Lmv_block:", "    movi v16.16b, #0", "Lmv_next:",
        "    ret", ".subsections_via_symbols"])
    out = to_x86(asm)
    assert "movabsq $0x7ff0000000000000," in out
    assert "%fs:tern_xr@tpoff+192" in out  # x24
    assert "tern_matvec_kernel" not in out and "movi" not in out
    assert "_f" not in out.split("f:")[0].replace(".globl f", "")  # (C symbols lose their underscore)
    assert out.count("ucomisd") == 2  # eq and mi read the float compare in their own operand orders
    with pytest.raises(ValueError, match="cannot translate"):
        to_x86("    mul x0, x1, x8")  # (x8 is not mapped: the code generators never use it)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path):
    p = tmp_path / "prog.tern"
    p.write_text(src)
    exe = tmp_path / "prog"
    compiler.build(src, exe, str(p))
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True)
    return r.stdout, r.returncode


CASES = {
    # flags live across instructions x86 would let clobber them; float compares with NaN (unordered)
    "compares": """
        let nan = 0.0 / 0.0
        let xs = [1.5, -2.0, nan, 0.0, 3.25]
        for a in xs {
            let row = []
            for b in xs { push(row, [a < b, a <= b, a > b, a >= b, a == b, a != b]) }
            print(row)
        }
        let big = INT_MAX
        print(big - 1 < big, -big < big - 7, big * 0 == 0)
    """,
    # division and remainder signs, wide multiplications that wrap (smulh), shifts
    "arith": """
        let vs = [7, -7, 3, -3, 1, -1, INT_MAX, -INT_MAX, 12345678901234, -98765432109876]
        for a in vs {
            let row = []
            for b in vs { push(row, [a / b, a % b, a * b]) }
            print(row)
        }
    """,
    # 7 and 8 arguments, closures called through rt_call_closure in tasks, deep recursion
    "calls": """
        fn f8(a, b, c, d, e, f, g, h) { return a - b + c * d - e + f * g - h }
        fn f7(a, b, c, d, e, f, g) { return f8(g, f, e, d, c, b, a, 1) }
        fn rec(n) { if n == 0 { return 0 }; return 1 + rec(n - 1) }
        fn mk(k) { fn add(x) { return x + k }; return add }
        let t = spawn f7(1, 2, 3, 4, 5, 6, 7)
        let add = mk(10)
        print(join(t), f8(1, 2, 3, 4, 5, 6, 7, 8), rec(100000), add(5))
    """,
    # float math: rounding modes, sqrt, neg, abs, conversions
    "floats": """
        let xs = [2.5, -2.5, 0.49999, -0.5, 1000000.0 * 1000000.0, -0.0000001, 3.0]
        for x in xs { print(floor(x), ceil(x), round(x), sqrt(abs(x)), -x, abs(x), int(x / 3.0)) }
    """,
}


@needs_x86
@pytest.mark.parametrize("name", sorted(CASES))
def test_programs_match_the_interpreter(name, tmp_path):
    src = CASES[name]
    assert native(src, tmp_path) == interpret(src)
