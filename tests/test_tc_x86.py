"""The x86-64 translation written in tern (tern/tc/x86.tern) against tern/x86.py.

`tern/tc/main.tern prog.ast PATH CWD ROOT --x86` prints the x86-64 translation of the assembly it
generates; it must be byte-identical to `tern.x86.to_x86` of compiler.py's assembly. The tern compiler
runs in the interpreter here (slowly), as in tests/test_tc.py. A direct test runs x86.to_x86 (in the
interpreter) on hand-written ARM snippets covering every instruction handler.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tern import astdump
from tern import compiler as C
from tern import ffi
from tern.x86 import to_x86

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "tests" / "tc_corpus"
# floats, closures, calls with many arguments, parallel loops (CPU and GPU), data, maps, strings, tasks, a big frame,
# and the BitLinear matvec (examples/bitlinear.tern: the NEON kernel dropped)
PROGRAMS = [CORPUS / f"{n}.tern" for n in ("floats", "closures", "closures2", "functions", "parallel", "gpu_parallel",
                                           "ints", "control", "data", "strings", "tasks", "sums", "extern", "big_frame")]
PROGRAMS += [ROOT / "examples" / "bitlinear.tern"]


@pytest.fixture(autouse=True)
def c_symbols_resolve(monkeypatch):
    """(as in tests/test_tc.py: extern declarations' C symbols are assumed to exist)"""
    monkeypatch.setattr(ffi, "resolve", lambda decl, lib, framework: ffi.check_decl(decl))


@pytest.mark.parametrize("path", PROGRAMS, ids=[p.stem for p in PROGRAMS])
def test_same_x86(path, tmp_path):
    want = to_x86(C.compile_source(path.read_text(), str(path)))
    ast = tmp_path / f"{path.stem}.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), str(ast), str(path),
                        os.getcwd(), str(ROOT), "--x86"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout == want


# ARM snippets: (name, assembly). Registers x6 x7 x10 x15 x24-x28 live in the TLS array.
TLS = ["x6", "x7", "x10", "x15", "x24", "x25", "x26", "x27", "x28"]


def _per_tls(fmt):
    return "\n".join(fmt.format(r=r) for r in TLS)


SNIPPETS = [
    ("wide_constants", """
_f:
    movz x0, #0
    movk x0, #32752, lsl #48
    movz x1, #65535
    movk x1, #65535, lsl #16
    movz x2, #1, lsl #32
    movn x3, #0
    movn x4, #5, lsl #16
    movk x4, #7
    movz x5, #32768, lsl #16
    movn x9, #32767, lsl #16
    movn x19, #32768, lsl #16
    movz x20, #4660, lsl #48
    movk x20, #22136
    movn x21, #0, lsl #48
    movk x21, #1, lsl #16
    movz x6, #0
    movk x6, #32752, lsl #48
    movn x24, #0
    movz x25, #43981, lsl #32
    movk x25, #4660, lsl #16
    mov x0, #-2147483648
    mov x1, #2147483648
    mov x2, #4294967295
    mov x3, #4294967296
    mov x4, #0x7fffffffffffffff
    mov x5, #-0x8000000000000000
    mov x9, #-2147483649
    mov x26, #0xffffffff80000000
    mov x7, #-1
    mov x10, #0
    ret
"""),
    ("movk", """
_f:
    mov x0, x1
    movk x0, #4660, lsl #32
    movk x1, #65535, lsl #48
    movk x2, #1
    movk x25, #255, lsl #16
    movk x6, #0, lsl #48
    ret
"""),
    ("moves", _per_tls("    mov {r}, x0\n    mov x1, {r}\n    mov {r}, x27\n    mov {r}, xzr\n    mov {r}, #5")
     + "\n    mov x0, sp\n    mov sp, x29\n    mov x24, sp\n    mov sp, x25\n    mov x0, x0\n    mov x19, xzr\n    ret"),
    ("adrp", """
_f:
    adrp x0, _g@PAGE
    add x0, x0, _g@PAGEOFF
    adrp x24, _str.3@PAGE
    add x1, x24, _str.3@PAGEOFF
    adrp x9, Lconst@PAGE
    add x9, x9, Lconst@PAGEOFF
    ldr x0, [x9, Lconst@PAGEOFF]
    ret
"""),
    ("loads_stores", _per_tls("""    ldr {r}, [x0, #8]
    ldr x0, [{r}, #16]
    ldr x1, [x2, {r}]
    ldr x1, [x2, {r}, lsl #3]
    ldr {r}, [{r}], #16
    str {r}, [x0, #-8]!
    str x0, [{r}]
    str {r}, [{r}, x1, lsl #3]
    str x0, [sp, {r}]
    ldrb w1, [{r}, #3]
    ldrb {r}, [x0, x1]
    ldr w3, [{r}]
    str w4, [{r}, #4]
    ldr d0, [{r}, #8]
    str d1, [{r}], #8""") + """
    ldr x0, [sp], #16
    str x0, [sp, #-16]!
    ldr x0, [x1, #24]!
    str xzr, [x0]
    str wzr, [x0, #4]
    ldr d3, [sp, #32]
    str d7, [x0, x1, lsl #3]
    ldr w0, [x1]
    ret
"""),
    ("pairs", _per_tls("""    stp {r}, x1, [sp, #16]
    ldp x0, {r}, [sp, #16]
    ldp {r}, x1, [{r}]
    stp x0, x1, [{r}, #-32]!
    ldp x0, x1, [{r}], #32""") + """
_g:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    stp x29, x30, [sp, #-32]!
    stp x29, x30, [sp, #-80]!
    stp x19, x20, [sp, #16]
    stp d0, d1, [sp, #32]
    stp xzr, x0, [sp, #48]
    stp wzr, x0, [sp, #48]
    ldp d0, d1, [sp, #32]
    ldp x0, x1, [x0]
    ldp x1, x0, [x0, #8]
    ldp x29, x30, [sp], #80
    ldp x29, x30, [sp], #32
    ldp x29, x30, [sp], #16
    ret
"""),
    ("arith", _per_tls("""    add {r}, {r}, #1
    add x0, {r}, x1
    add {r}, x0, x1, lsl #3
    sub {r}, {r}, #4096
    sub x0, x1, {r}
    sub x0, x1, {r}, lsl #2
    and {r}, x0, #0xff
    orr x0, {r}, x1
    eor x0, x1, {r}
    eor {r}, {r}, {r}, lsr #30
    and x0, x1, {r}, asr #7
    orr x0, x0, {r}, lsl #12
    mul {r}, x0, x1
    mul x0, {r}, {r}
    smulh {r}, x2, x3
    smulh x0, {r}, x2
    sdiv {r}, x0, {r}
    sdiv x0, x2, x1
    msub {r}, x0, x1, {r}
    neg {r}, x0
    neg x0, {r}
    lsl {r}, x0, #3
    lsr x0, {r}, #1
    asr {r}, {r}, #63
    sxtw {r}, w1""") + """
    sxtw x0, w7
    sxtw x24, w24
    sxtw x0, w28
    add sp, sp, #32
    sub sp, sp, #4432
    add x0, sp, #16
    sub x0, x1, #5
    add x0, x1, #1, lsl #12
    sub x0, x1, #1, lsl #12
    add x0, x1, x2
    sub x0, x1, x2
    sub x0, x1, x2, lsl #3
    sub x1, x2, x1
    and x0, x0, #0xffffffffffff
    and x0, x0, #-4294967296
    orr x0, x0, #0x8000000000000000
    eor x0, x0, #0x80000000
    and x0, x0, #2147483647
    sdiv x2, x1, x2
    smulh x2, x1, x2
    mul x0, x1, x0
    ret
"""),
    ("compare_select", _per_tls("""    cmp {r}, #0
    cset {r}, gt
    cmp x0, {r}
    csetm {r}, lt
    cmp {r}, {r}
    csel {r}, x0, {r}, eq
    tst {r}, #0xff
    cneg {r}, {r}, mi
    cmn {r}, x1
    cinc {r}, {r}, vs
    subs {r}, {r}, #1
    csel x0, xzr, {r}, ne
    adds {r}, x0, {r}
    csel x0, {r}, xzr, hs
    cmp {r}, x0, lsl #2
    ccmn {r}, x1, #4, ne
    cset x0, eq""") + """
    cmp x0, #4096
    cmp x0, #0x100000000
    cmn x0, #1
    cset x0, lo
    cmp x0, #1, lsl #12
    tst x0, x1
    cset x1, hs
    cset x1, ls
    cset x1, hi
    cset x1, cc
    cset x1, cs
    cset x1, pl
    cset x1, vc
    cset x1, le
    cset x1, ge
    adds x0, x0, #1
    cset x1, vs
    ccmn x0, x2, #0, eq
    ccmn x0, #1, #15, vc
    ccmn x0, x2, #8, lt
    ccmn x0, x2, #2, ge
    cset x0, eq
    ret
"""),
    ("float_compare", """
_f:
    fcmp d0, d1
    cset x0, gt
    cset x1, ge
    cset x2, lt
    cset x3, le
    cset x4, mi
    cset x5, ls
    cset x6, hi
    cset x7, pl
    cset x9, hs
    cset x10, lo
    cset x15, vs
    cset x19, vc
    cset x20, eq
    cset x21, ne
    csetm x22, eq
    csetm x23, ne
    csel x24, x0, x1, eq
    csel x25, x0, x1, ne
    csel x26, x0, x1, mi
    cneg x27, x0, ne
    cinc x28, x0, eq
    fcmp d2, d3
    b.eq Lx
    fcmp d2, d3
    b.ne Lx
    fcmp d2, d3
    b.mi Lx
    fcmp d2, d3
    b.gt Lx
    fcmp d2, d3
    b.vs Lx
    csel x0, xzr, x1, lo
Lx:
    ret
"""),
    ("branches", """
_f:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    cmp x0, #3
    b.eq L1
    b.ne L1
    b.lt L1
    b.ge L1
    b.gt L1
    b.le L1
    b.hs L1
    b.lo L1
    b.hi L1
    b.ls L1
    b.vs L1
    b.mi L1
    b.pl L1
    cmn x0, #3
    b.vc L1
    b.lo L1
    b.cs L1
L1:
    cbz x0, L2
    cbnz w1, L2
    cbz x24, L2
    cbnz w25, L2
    cbz x7, L3
    cbnz w6, L3
    cbz xzr, L3
L2:
    bl _g
Lpc1:
    bl _rt_alloc
Lpc2:
    bl _printf
    mov x6, #1
    mov x7, x0
    bl _rt_qsort
    bl _rt_spawn
    bl _rt_tmm_gpu
    mov x6, x0
    bl _tern_helper
    blr x9
Lpc3:
    blr x24
    blr x10
    b L3
    brk #1
L3:
    ldp x29, x30, [sp], #16
    ret
_g:
    mov x0, #0
    ret
"""),
    ("floats", """
_f:
    fmov d0, x0
    fmov d1, x24
    fmov x0, d1
    fmov x7, d2
    fmov x25, d3
    fmov d4, d5
    fmov d4, d4
    scvtf d0, x0
    scvtf d1, x26
    fadd d0, d0, d1
    fadd d0, d1, d0
    fadd d2, d0, d1
    fsub d0, d0, d1
    fsub d0, d1, d0
    fsub d2, d0, d1
    fmul d1, d0, d1
    fmul d3, d4, d5
    fdiv d0, d1, d0
    fdiv d0, d0, d1
    fdiv d6, d7, d8
    fsqrt d0, d1
    fneg d0, d0
    fneg d0, d1
    fabs d2, d2
    fabs d2, d3
    frintm d0, d1
    frintp d2, d2
    frintn d3, d14
    fcvt s0, d0
    fcvt d1, s1
    ret
"""),
    ("directives", """
    .section __TEXT,__text,regular,pure_instructions
    .build_version macos, 14, 0
    .globl _main
    .p2align 2
    .file 1 "/x/y.tern"
_main:
    .loc 1 2 3
    mov x0, #0 // a comment with _sym and "quotes"
    ret
    .section __TEXT,__cstring,cstring_literals
Lstr1: .asciz "a _b // c \\" _d"
Lstr2:
    .asciz "x\\\\"
    .section __DATA,__data
    .p2align 3
_g:
    .quad _main
    .quad Lstr1
    .quad __double_underscore
    .quad a_b+_c
    .section __TEXT,__const
    .quad 0x7ff0000000000000
    .section __DATA,__const
    .quad _main
    .section __DATA,__bss
    .zero 8
    .section __DWARF,__debug_line,regular,debug
Ldebug:
    .quad _main
    mov x8, x8
    .section __DATA,__data
    .quad _g@PAGE
    .quad _g@GOTPAGEOFF
    .quad _g@GOTPAGE
    .quad _g@PAGEOFFX
    .quad 1_x@PAGE
    .subsections_via_symbols
"""),
    ("matvec_dropped", """
    .text
    .globl _tern_matvec_kernel
    .p2align 2
_tern_matvec_kernel:
    ld1 {v0.16b}, [x0], #16
Lmv_next:
    ld1 {v1.16b}, [x1]
    ret
    .globl _after
_after:
    mov x0, #1
    ret
"""),
    ("flags_across_labels", """
_f:
    cmp x0, x1
    b L1
L2:
    cset x0, eq
    ret
L1:
    mov x2, #1
    b L2
"""),
]

# what x86.py refuses (ValueError): the tern translation answers `ERROR x86: ...`
ERRORS = [
    ("movk_live", "_f:\n    cmp x0, x1\n    movk x2, #1\n    cset x0, eq\n    ret\n"),
    ("add_live_reg", "_f:\n    cmp x0, x1\n    and x2, x2, x3\n    cset x0, eq\n    ret\n"),
    ("unmapped", "_f:\n    mov x8, x0\n    ret\n"),
    ("unknown", "_f:\n    ld1 {v0.16b}, [x0]\n    ret\n"),
    ("flags_unknown", "_f:\n    cset x0, eq\n    ret\n"),
    ("add_hi", "_f:\n    cmn x0, x1\n    cset x0, hi\n    ret\n"),
    ("ccmn_fcmp", "_f:\n    fcmp d0, d1\n    ccmn x0, x1, #0, eq\n    ret\n"),
    ("vector_store", "_f:\n    stp q0, q1, [sp]\n    ret\n"),
    ("section", "    .section __FOO,__bar\n"),
    ("sdiv_live", "_f:\n    cmp x0, x1\n    sdiv x2, x3, x4\n    cset x0, eq\n    ret\n"),
    ("shift_reg", "_f:\n    lsl x0, x1, x2\n    ret\n"),
    ("lea_imm", "_f:\n    add sp, sp, #0x100000000\n    ret\n"),
]

DRIVER = """import x86
let parts = split(read_file(args()[0]), "\\n=====\\n")
for p in parts {
    print(x86.to_x86(p) + "=====")
}
"""


def tern_x86(texts, tmp_path):
    """x86.to_x86 (tern, interpreted) of each text."""
    (tmp_path / "drv.tern").write_text(DRIVER)
    (tmp_path / "in.s").write_text("\n=====\n".join(texts))
    r = subprocess.run([sys.executable, "-m", "tern", str(tmp_path / "drv.tern"), str(tmp_path / "in.s")],
                       capture_output=True, text=True, timeout=900,
                       env={**os.environ, "TERN_PATH": str(ROOT / "tern" / "tc")})
    assert r.returncode == 0, r.stderr[-3000:]
    outs = r.stdout.split("=====\n")
    assert outs[-1] == ""
    return outs[:-1]


def test_snippets(tmp_path):
    got = tern_x86([s for _, s in SNIPPETS] + [s for _, s in ERRORS], tmp_path)
    for (name, text), out in zip(SNIPPETS, got):
        assert out == to_x86(text), name
    for (name, text), out in zip(ERRORS, got[len(SNIPPETS):]):
        with pytest.raises(ValueError):
            to_x86(text)
        assert out.startswith("ERROR x86: "), (name, out)


def test_tc_compiles_x86(tmp_path):
    """The tern compiler covers x86.tern itself (so it still compiles itself): a program importing it
    compiles to compiler.py's assembly."""
    (tmp_path / "x86.tern").write_text((ROOT / "tern" / "tc" / "x86.tern").read_text())
    path = tmp_path / "drv.tern"
    path.write_text("import x86\nlet t = x86.to_x86(read_file(args()[0]))\nprint(t[0..len(t) - 1])\n")
    want = C.compile_source(path.read_text(), str(path))
    ast = tmp_path / "drv.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), str(ast), str(path),
                        os.getcwd(), str(ROOT)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout == want


def test_compiler_type_checks():
    """main.tern with x86.tern passes the Python compiler's checker and code generation."""
    r = subprocess.run([sys.executable, "-m", "tern.check", str(ROOT / "tern" / "tc" / "x86.tern")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout + r.stderr
