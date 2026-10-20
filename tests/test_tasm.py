"""tern's ARM64 assembler (tern/tc/asm.tern, `main.tern --asm`, docs/selfhost.md track 4) against clang -c.

Each assembly text is assembled by clang and by the assembler (compiled natively by compiler.py); the objects
must be byte-identical. Random operands for every instruction form, each directive, the relocations, errors,
a whole program end to end (assembled, linked, run), the interpreter on the same input, and tc compiling the
assembler. macOS only (Mach-O, clang); scripts/tasm_check.py runs the larger checks.
"""

import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import macho_cmp  # noqa: E402
import tasm_check  # noqa: E402

from tern import astdump  # noqa: E402
from tern import compiler as C  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("clang") is None,
                                reason="Mach-O objects: macOS with clang")


@pytest.fixture(scope="module")
def tasm(tmp_path_factory):
    """tern/tc/main.tern compiled by compiler.py (the bootstrap's tc0), which assembles with --asm."""
    out = tmp_path_factory.mktemp("tasm") / "tc"
    main = ROOT / "tern" / "tc" / "main.tern"
    C.python_build(main.read_text(), out, str(main))
    return out


@pytest.fixture(scope="module")
def minos():
    return tasm_check.clang_minos()


def assemble(text, tmp_path, tasm, minos):
    s = tmp_path / "t.s"
    s.write_text(text)
    return tasm_check.assemble_both(s, tmp_path, tasm, minos)


def same(text, tmp_path, tasm, minos):
    c, cerr, t, terr = assemble(text, tmp_path, tasm, minos)
    assert c is not None, cerr
    assert t is not None, terr
    assert tasm_check.compare(c, t) == []
    return t


def test_forms(tmp_path, tasm, minos):
    """Random operands for every instruction form (422 lines a round), the data and line-table directives
    around them: identical objects, instruction by instruction."""
    r = random.Random(7)
    for _ in range(3):
        lines = tasm_check.forms(r)
        c, cerr, t, terr = assemble(tasm_check.forms_text(lines), tmp_path, tasm, minos)
        assert c is not None and t is not None, cerr + terr
        tc = macho_cmp.parse(t)["sections"][0]["data"]
        cc = macho_cmp.parse(c)["sections"][0]["data"]
        wrong = [f"{lines[i // 4]}: {tc[i:i + 4][::-1].hex()} != {cc[i:i + 4][::-1].hex()}"
                 for i in range(0, min(len(tc), len(cc)), 4) if tc[i:i + 4] != cc[i:i + 4] and i // 4 < len(lines)]
        assert wrong == []
        assert tasm_check.compare(c, t) == []


DIRECTIVES = """\
.file 1 "/tmp/a dir/src/prog.tern"
.file 2 "/tmp/a dir/src/lib.tern"
.file 3 "rel.tern"
.file 4 "/tmp/other/x.tern"
.text
.globl _main
.p2align 2
Ltext_start:
_main:
    .loc 1 1 1
    .loc 1 2 3
    mov x0, #0
    .loc 2 40 1
    bl _f
    .loc 1 3 0
    .loc 3 1 7
    .loc 1 900 2
    nop
    .loc 4 2 2
    nop
    .loc 1 1 1
    b Lend
    .p2align 5
    .loc 1 2 1
    ret
Lend:
    ret
_f:
    ret
Ltext_end:
.section __TEXT,__cstring
l_str0: .asciz "plain"
l_str1: .asciz "esc \\"q\\" \\\\ \\t\\n\\r\\b\\f \\101\\0\\x7e"
l_str2: .ascii "no nul"
    .asciz "a", "b"
.section __TEXT,__const
.p2align 3
_k: .quad 0, 1, -1, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0x123456789abcdef0
    .long 4294967295, -2147483648, 0x7f
    .short 65535, -32768
    .byte 0, 255, -128, 0x7f
    .zero 5
    .p2align 2
    .byte 1
.section __DATA,__const
.p2align 3
.globl _table
_table:
    .quad _main, _f, Lend, l_str1, _undef_sym, _k+8, _table
    .long Llen, Lsum
.set Llen, Lend-_main
.set Lsum, Ltext_end-Ltext_start
.section __DATA,__mine,regular,no_dead_strip
    .byte 7
.section __DWARF,__debug_abbrev,regular,debug
Ldebug_abbrev:
    .byte 1, 0x11, 0
    .byte 0
.section __DWARF,__debug_info,regular,debug
    .quad _f
    .quad Ltext_start
    .long Llen
.section __DWARF,__debug_line,regular,debug
Ldebug_line:
.data
.p2align 3
_globals: .quad 0
.globl _gvar
_gvar: .quad 3
"""


def test_directives(tmp_path, tasm, minos):
    """.file / .loc (the DWARF 5 line table: rows at every .loc, files in several directories, an address step
    past a special opcode, a big line jump), strings with escapes, numbers of every width (64-bit unsigned
    and negative), alignment in code (nops) and data, .set differences, sections with attributes."""
    same(DIRECTIVES, tmp_path, tasm, minos)


RELOCS = """\
.text
.globl _main
_main:
    bl _ext
    b _ext
    bl _local
    adrp x0, _ext_data@PAGE
    add x0, x0, _ext_data@PAGEOFF
    adrp x1, l_str@PAGE
    add x1, x1, l_str@PAGEOFF
    adrp x2, _g@PAGE
    ldr x2, [x2, _g@PAGEOFF]
    ldr w3, [x2, _g@PAGEOFF]
    str x3, [x2, _g@PAGEOFF]
    adrp x4, Lafter@PAGE
    add x4, x4, Lafter@PAGEOFF
    adrp x5, _local@PAGE
    add x5, x5, _local@PAGEOFF
    adr x6, Lnear
Lnear:
    cbz x0, Lnear
    b.ne _main
    ret
_local:
    ret
.section __TEXT,__cstring
l_str: .asciz "s"
.data
.p2align 3
_g: .quad 1
    .quad 2
Lafter: .quad Lnear
    .quad _main
    .quad _ext
    .quad l_str
"""


def test_relocations(tmp_path, tasm, minos):
    """BRANCH26 / PAGE21 / PAGEOFF12 to undefined, defined and temporary symbols (a temporary one goes through
    its atom with an ADDEND relocation), branches resolved within the section, UNSIGNED pointers."""
    t = same(RELOCS, tmp_path, tasm, minos)
    o = macho_cmp.parse(t)
    types = {r["type"] for sec in o["sections"] for r in sec["relocs"]}
    assert {"BRANCH26", "PAGE21", "PAGEOFF12", "ADDEND", "UNSIGNED"} <= types


ERRORS = ["sub sp, sp, #4432", "ldr x0, [x1, #32768]", "ldp x0, x1, [x2, #4]", "mov x0, #0x123456789",
          "and x0, x1, #5", "movz x0, #65536", "lsl x0, x1, #64", "ldr x0, [x0], #8", "ldp x0, x0, [x1]",
          "frob x0, x1", "b.eq _undefined", "adrp x0, Lundef@PAGE", ".quad 18446744073709551616", ".byte 256",
          ".loc 5 1 1", "add w0, x1, x2", "csel x0, x1, x2, xx", "sub x0, x1, _s@PAGEOFF", ".weird 1"]


def test_errors(tmp_path, tasm, minos):
    """What clang rejects, the assembler rejects: ERROR file:line: message, exit status 1, no object."""
    for line in ERRORS:
        c, _, t, terr = assemble(f".text\n_main:\n    nop\n    {line}\n", tmp_path, tasm, minos)
        assert c is None, line
        assert t is None and terr.startswith("ERROR ") and ":4: " in terr, (line, terr)


def test_shifted_immediates(tmp_path, tasm, minos):
    """Frames over 4095 bytes: `sub dst, src, #hi, lsl #12` then `sub dst, dst, #lo` (the sh bit), and the same
    immediates written as plain multiples of 4096."""
    lines = ["sub sp, sp, #1, lsl #12", "sub sp, sp, #336", "sub x9, x29, #1, lsl #12", "sub x9, x9, #8",
             "add sp, sp, #4095, lsl #12", "add x0, sp, #0, lsl #12", "subs x1, x2, #7, lsl #12", "cmp x3, #2, lsl #12",
             "cmn x3, #4, lsl #12", "add x4, x5, #8192", "sub w6, w7, #3, lsl #12"]
    t = same(".text\n_main:\n" + "".join(f"    {ln}\n" for ln in lines), tmp_path, tasm, minos)
    words = macho_cmp.parse(t)["sections"][0]["data"]
    assert int.from_bytes(words[0:4], "little") == 0xD14007FF  # sub sp, sp, #1, lsl #12


def test_program(tmp_path, tasm, minos):
    """A whole program: compiler.py's assembly assembled by both, the same object; linked with the runtime, it
    runs and prints what the interpreter prints."""
    for path in (ROOT / "tests" / "tc_corpus" / "strings.tern", ROOT / "tests" / "tc_corpus" / "big_frame.tern"):
        run_program(path, tmp_path, tasm, minos)


def run_program(path, tmp_path, tasm, minos):
    text = tasm_check.tern_asm(path)
    t = same(text, tmp_path, tasm, minos)
    (tmp_path / "p.o").write_bytes(t)
    code, out = tasm_check.link_run(tmp_path / "p.o", tmp_path, "p", text)
    want = subprocess.run([sys.executable, "-m", "tern", str(path)], capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, "TERN_NO_GPU": "1"})
    assert code == 0 and out == want.stdout + want.stderr


def test_interpreter(tmp_path, tasm, minos):
    """asm.tern in the interpreter (the reference semantics) writes the same object as compiled."""
    s = tmp_path / "d.s"
    s.write_text(RELOCS + "\n.text\n" + "\n".join("    " + ln for ln in tasm_check.forms(random.Random(3))[:120]))
    want = same(s.read_text(), tmp_path, tasm, minos)
    out = tmp_path / "i.o"
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), "--asm", str(s),
                        str(out), "--comp-dir", os.path.realpath(tmp_path), "--minos", minos],
                       capture_output=True, text=True, timeout=600, env={**os.environ, "TERN_NO_GPU": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.read_bytes() == want


def test_tc_compiles_asm(tmp_path, tasm):
    """tc (compiled) compiles the assembler to compiler.py's assembly (so it still compiles itself)."""
    (tmp_path / "asm.tern").write_text((ROOT / "tern" / "tc" / "asm.tern").read_text())
    path = tmp_path / "drv.tern"
    path.write_text('import asm\nlet o = asm.assemble(read_file(args()[0]), "/", "26.0")\nprint(len(o))\n')
    want = C.compile_source(path.read_text(), str(path))
    ast = tmp_path / "drv.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    env = {k: v for k, v in os.environ.items() if k != "TERN_GC_STRESS"}  # a whole compile: minutes under stress
    r = subprocess.run([str(tasm), str(ast), str(path), os.getcwd(), str(ROOT)], capture_output=True, text=True,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout == want
