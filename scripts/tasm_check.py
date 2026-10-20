"""Check tern's assembler (tern/tc/asm.tern, `main.tern --asm`) against `clang -c` (docs/selfhost.md "Track 4").

    uv run python scripts/tasm_check.py forms [--n 20] [--seed 1]     random operands for every instruction form
    uv run python scripts/tasm_check.py corpus [FILES...] [--run]     .tern programs (default: tests/tc_corpus and
                                                                      examples) or .s files
    uv run python scripts/tasm_check.py file prog.s                   one assembly file

Each assembly text is assembled by clang and by the assembler; the two objects must be byte-identical
(scripts/macho_cmp.py names the parts that differ). `forms` maps a differing instruction back to its line.
`corpus --run` also links the program from each object with the C runtime and runs it (TERN_NO_GPU=1, 60 s cap):
both executables must print the same. The assembler is built from tern/tc/main.tern with compiler.py
(build/tasm/tc, rebuilt when a tern/tc source is newer; --tasm PATH uses another binary).
"""

import argparse
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import macho_cmp  # noqa: E402

TASM = ROOT / "build" / "tasm" / "tc"


def build_tasm(out=TASM):
    """build/tasm/tc: tern/tc/main.tern compiled by compiler.py (only when a tern/tc source is newer)."""
    srcs = list((ROOT / "tern" / "tc").glob("*.tern"))
    if out.exists() and all(s.stat().st_mtime < out.stat().st_mtime for s in srcs):
        return out
    from tern import compiler
    out.parent.mkdir(parents=True, exist_ok=True)
    main = ROOT / "tern" / "tc" / "main.tern"
    compiler.python_build(main.read_text(), out, str(main))
    return out


def clang_minos():
    """The minimum OS version clang writes into LC_BUILD_VERSION (from an empty object)."""
    with tempfile.TemporaryDirectory() as tmp:
        s = Path(tmp) / "e.s"
        s.write_text(".text\n")
        subprocess.run(["clang", "-c", "-o", str(Path(tmp) / "e.o"), str(s)], check=True)
        o = macho_cmp.parse((Path(tmp) / "e.o").read_bytes())
        v = dict(o["commands"])["LC_BUILD_VERSION"]["minos"]
        return f"{v >> 16}.{(v >> 8) & 255}.{v & 255}"


def assemble_both(s_path, tmp, tasm, minos):
    """(clang's object or None, its stderr, tasm's object or None, its stdout) for an assembly file; both run in tmp."""
    c_o = Path(tmp) / "clang.o"
    t_o = Path(tmp) / "tasm.o"
    for p in (c_o, t_o):
        p.unlink(missing_ok=True)
    rc = subprocess.run(["clang", "-c", "-o", str(c_o), str(s_path)], capture_output=True, text=True, cwd=tmp)
    rt = subprocess.run([str(tasm), "--asm", str(s_path), str(t_o), "--comp-dir", os.path.realpath(tmp), "--minos", minos],
                        capture_output=True, text=True, cwd=tmp, timeout=300)
    c = c_o.read_bytes() if rc.returncode == 0 else None
    t = t_o.read_bytes() if rt.returncode == 0 else None
    return c, rc.stderr, t, rt.stdout + rt.stderr


def compare(c, t):
    """The differences between two objects (empty when byte-identical)."""
    if c == t:
        return []
    d = macho_cmp.compare(macho_cmp.parse(t), macho_cmp.parse(c), verbose=True)
    return d or ["the files differ outside the parts compared"]


# ------------------------------------------------------------------ instruction forms

X = [f"x{i}" for i in range(31)]
W = [f"w{i}" for i in range(31)]
CONDS = ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "cs", "cc"]
CONDS_AL = CONDS + ["al"]


def bitmask(r, size=64):
    """A random logical immediate for a register of `size` bits (as a signed 64-bit value)."""
    e = r.choice([e for e in (2, 4, 8, 16, 32, 64) if e <= size])
    n = r.randrange(1, e)
    rot = r.randrange(e)
    elem = (1 << n) - 1
    elem = ((elem >> rot) | (elem << (e - rot))) & ((1 << e) - 1)
    v = 0
    for k in range(64 // e):
        v |= elem << (k * e)
    if size == 32:
        v &= 0xFFFFFFFF
        return v
    return v - (1 << 64) if v >= 1 << 63 else v


def regnum(reg):
    return int(reg[1:]) if reg[1:].isdigit() else 31


def base_not(r, *regs):
    """A base register (x0..x30 or sp) other than the transfer registers (a writeback onto one is unpredictable)."""
    nums = {regnum(t) for t in regs if t[0] in "xw"}
    return r.choice([b for b in X + ["sp"] if regnum(b) not in nums])


def two(r, t):
    """Two different registers from the generator t (ldp's must differ)."""
    a = t()
    b = t()
    while regnum(b) == regnum(a):
        b = t()
    return a, b


def forms(r):
    """One random line of every instruction form the assembler takes."""
    x, w = (lambda: r.choice(X)), (lambda: r.choice(W))
    xz = lambda: r.choice(X + ["xzr"])  # noqa: E731
    xs = lambda: r.choice(X + ["sp"])  # noqa: E731
    v = lambda: f"v{r.randrange(32)}"  # noqa: E731
    d, s, q = (lambda: f"d{r.randrange(32)}"), (lambda: f"s{r.randrange(32)}"), (lambda: f"q{r.randrange(32)}")
    imm12 = lambda: r.choice([0, 1, 7, 8, 16, 255, 4095, r.randrange(4096)])  # noqa: E731
    sh = lambda n: f"{r.choice(['lsl', 'lsr', 'asr'])} #{r.randrange(n)}"  # noqa: E731
    c = lambda: r.choice(CONDS)  # noqa: E731
    out = []
    a = out.append
    # moves
    a(f"mov {x()}, {xz()}")
    a(f"mov {w()}, {r.choice(W + ['wzr'])}")
    a(f"mov {x()}, sp")
    a(f"mov sp, {x()}")
    a(f"mov {x()}, #{r.choice([0, 1, -1, 1360, 65535, 65536, -65536, 0x12340000, 0xFFFF00000000, -2, -4096, r.randrange(-65536, 65536)])}")
    a(f"mov {x()}, #{bitmask(r)}")
    a(f"mov {w()}, #{r.choice([0, 1, -1, 65535, 0x10000, 0x7FFFFFFF, r.randrange(65536)])}")
    a(f"mov {w()}, #{bitmask(r, 32)}")
    for op in ("movz", "movk", "movn"):
        a(f"{op} {x()}, #{r.randrange(65536)}, lsl #{r.choice([0, 16, 32, 48])}")
        a(f"{op} {x()}, #{r.randrange(65536)}")
        a(f"{op} {w()}, #{r.randrange(65536)}, lsl #{r.choice([0, 16])}")
    # add / sub
    for op in ("add", "sub", "adds", "subs"):
        dst = xs() if op in ("add", "sub") else xz()
        a(f"{op} {dst}, {xs()}, #{imm12()}")
        a(f"{op} {dst}, {xs()}, #{-r.randrange(1, 4096)}")
        a(f"{op} {dst}, {xs()}, #{imm12()}, lsl #12")
        a(f"{op} {dst}, {xs()}, #{4096 * r.randrange(1, 4096)}")
        a(f"{op} {xz()}, {xz()}, {xz()}")
        a(f"{op} {xz()}, {xz()}, {xz()}, {sh(64)}")
        a(f"{op} {w()}, {w()}, {w()}, {sh(32)}")
        a(f"{op} {w()}, {w()}, #{imm12()}")
        a(f"{op} {x()}, sp, {x()}")
    a(f"add {x()}, {x()}, _sym@PAGEOFF")
    a(f"add sp, sp, {x()}")
    a(f"add {x()}, sp, {x()}, lsl #{r.randrange(5)}")
    a(f"add {x()}, {xs()}, {w()}, sxtw")
    a(f"add {x()}, {xs()}, {w()}, uxtw #{r.randrange(5)}")
    for op in ("cmp", "cmn"):
        a(f"{op} {xs()}, #{imm12()}")
        a(f"{op} {x()}, #{-r.randrange(1, 4096)}")
        a(f"{op} {xz()}, {xz()}")
        a(f"{op} {x()}, {x()}, {sh(64)}")
        a(f"{op} {w()}, {w()}")
        a(f"{op} {w()}, #{imm12()}")
    a(f"neg {x()}, {x()}")
    a(f"neg {x()}, {x()}, {sh(64)}")
    a(f"negs {w()}, {w()}")
    # logic
    for op in ("and", "orr", "eor", "ands", "bic", "orn", "eon", "bics"):
        a(f"{op} {xz()}, {xz()}, {xz()}")
        a(f"{op} {x()}, {x()}, {x()}, {r.choice(['lsl', 'lsr', 'asr', 'ror'])} #{r.randrange(64)}")
        a(f"{op} {w()}, {w()}, {w()}, ror #{r.randrange(32)}")
    for op in ("and", "orr", "eor", "ands"):
        dst = xs() if op != "ands" else x()
        a(f"{op} {dst}, {x()}, #{bitmask(r)}")
        a(f"{op} {w()}, {w()}, #{bitmask(r, 32)}")
    a(f"tst {x()}, #{bitmask(r)}")
    a(f"tst {x()}, #{r.choice([1, 0xff, 1023, 0xfff0])}")
    a(f"tst {x()}, {x()}")
    a(f"tst {w()}, {w()}, lsl #3")
    a(f"mvn {x()}, {x()}")
    a(f"mvn {w()}, {w()}, lsr #2")
    # shifts and extends
    for op in ("lsl", "lsr", "asr", "ror"):
        a(f"{op} {x()}, {x()}, #{r.randrange(64)}")
        a(f"{op} {w()}, {w()}, #{r.randrange(32)}")
        a(f"{op} {x()}, {x()}, {x()}")
        a(f"{op} {w()}, {w()}, {w()}")
    a(f"sxtw {x()}, {w()}")
    a(f"sxth {x()}, {w()}")
    a(f"sxtb {r.choice([x(), w()])}, {w()}")
    a(f"uxth {w()}, {w()}")
    a(f"uxtb {w()}, {w()}")
    # multiply / divide
    for op in ("mul", "mneg", "smulh", "umulh", "sdiv", "udiv"):
        a(f"{op} {xz()}, {x()}, {x()}")
    for op in ("madd", "msub"):
        a(f"{op} {x()}, {x()}, {x()}, {xz()}")
        a(f"{op} {w()}, {w()}, {w()}, {w()}")
    a(f"mul {w()}, {w()}, {w()}")
    a(f"sdiv {w()}, {w()}, {w()}")
    # conditional select / compare
    for op in ("csel", "csinc", "csinv", "csneg"):
        a(f"{op} {xz()}, {xz()}, {xz()}, {r.choice(CONDS_AL)}")
        a(f"{op} {w()}, {w()}, {w()}, {c()}")
    for op in ("cset", "csetm"):
        a(f"{op} {x()}, {c()}")
        a(f"{op} {w()}, {c()}")
    for op in ("cinc", "cinv", "cneg"):
        a(f"{op} {x()}, {x()}, {c()}")
    for op in ("ccmn", "ccmp"):
        a(f"{op} {x()}, {xz()}, #{r.randrange(16)}, {c()}")
        a(f"{op} {x()}, #{r.randrange(32)}, #{r.randrange(16)}, {c()}")
        a(f"{op} {w()}, {w()}, #{r.randrange(16)}, {c()}")
    # branches (labels are defined around the forms)
    a(f"b {r.choice(['Lback', 'Lfwd', '_ext_fn', '_local_fn'])}")
    a(f"bl {r.choice(['Lback', 'Lfwd', '_ext_fn', '_local_fn', '_main'])}")
    a(f"b.{r.choice(CONDS_AL)} {r.choice(['Lback', 'Lfwd'])}")
    a(f"cbz {r.choice([x(), w()])}, Lfwd")
    a(f"cbnz {r.choice([x(), w()])}, Lback")
    a(f"tbz {x()}, #{r.randrange(64)}, Lfwd")
    a(f"tbnz {w()}, #{r.randrange(32)}, Lback")
    a(f"br {x()}")
    a(f"blr {x()}")
    a(r.choice(["ret", f"ret {x()}"]))
    a(f"brk #{r.randrange(65536)}")
    a("nop")
    a(f"adr {x()}, {r.choice(['Lback', 'Lfwd'])}")
    # page addressing: undefined, defined, temporary (an ADDEND relocation) symbols
    sym = r.choice(["_ext_data", "_gdata", "l_str", "_tdata"])
    a(f"adrp {x()}, {sym}@PAGE")
    a(f"add {x()}, {x()}, {sym}@PAGEOFF")
    a(f"ldr {x()}, [{x()}, {sym}@PAGEOFF]")
    a(f"ldr {w()}, [{x()}, {sym}@PAGEOFF]")
    a(f"str {xz()}, [{x()}, {sym}@PAGEOFF]")
    a(f"adrp {x()}, Ltdata2@PAGE")
    a(f"add {x()}, {x()}, Ltdata2@PAGEOFF")
    # single loads / stores
    for op, regs, scale in (("ldr", X + ["xzr"], 8), ("str", X + ["xzr"], 8), ("ldr", W, 4), ("str", W, 4),
                            ("ldrb", W, 1), ("strb", W, 1), ("ldrh", W, 2), ("strh", W, 2), ("ldrsb", X, 1),
                            ("ldrsb", W, 1), ("ldrsh", X, 2), ("ldrsh", W, 2), ("ldrsw", X, 4)):
        t = r.choice(regs)
        a(f"{op} {t}, [{xs()}]")
        a(f"{op} {t}, [{xs()}, #{scale * r.randrange(4096)}]")
        a(f"{op} {t}, [{xs()}, #{r.randrange(-256, 256)}]")
        a(f"{op} {t}, [{base_not(r, t)}, #{r.randrange(-256, 256)}]!")
        a(f"{op} {t}, [{base_not(r, t)}], #{r.randrange(-256, 256)}")
        a(f"{op} {t}, [{xs()}, {xz()}]")
        a(f"{op} {t}, [{xs()}, {x()}, lsl #{r.choice([0, scale.bit_length() - 1])}]")
        a(f"{op} {t}, [{xs()}, {w()}, {r.choice(['sxtw', 'uxtw'])}]")
        a(f"{op} {t}, [{xs()}, {x()}, sxtx #{scale.bit_length() - 1}]")
    for t, scale in ((q, 16), (d, 8), (s, 4)):
        a(f"ldr {t()}, [{xs()}, #{scale * r.randrange(4096)}]")
        a(f"str {t()}, [{xs()}, #{r.randrange(-256, 256)}]")
        a(f"ldr {t()}, [{xs()}], #{r.randrange(-256, 256)}")
        a(f"str {t()}, [{xs()}, #{r.randrange(-256, 256)}]!")
    for op in ("ldur", "stur"):
        a(f"{op} {r.choice([x(), w()])}, [{xs()}, #{r.randrange(-256, 256)}]")
    a(f"ldurb {w()}, [{xs()}, #{r.randrange(-256, 256)}]")
    a(f"sturb {w()}, [{xs()}]")
    # pairs
    for op in ("ldp", "stp"):
        for t, scale in ((x, 8), (w, 4), (q, 16), (d, 8), (s, 4)):
            imm = scale * r.randrange(-64, 64)
            t1, t2 = two(r, t)
            a(f"{op} {t1}, {t2}, [{xs()}]")
            a(f"{op} {t1}, {t2}, [{xs()}, #{imm}]")
            a(f"{op} {t1}, {t2}, [{base_not(r, t1, t2)}, #{imm}]!")
            a(f"{op} {t1}, {t2}, [{base_not(r, t1, t2)}], #{imm}")
    # vectors
    arr = lambda: r.choice(["8b", "16b", "4h", "8h", "2s", "4s", "2d"])  # noqa: E731
    a(f"movi {v()}.{r.choice(['8b', '16b'])}, #{r.randrange(256)}")
    for op in ("add", "sub"):
        t = arr()
        a(f"{op} {v()}.{t}, {v()}.{t}, {v()}.{t}")
    for op in ("and", "orr", "eor"):
        t = r.choice(["8b", "16b"])
        a(f"{op} {v()}.{t}, {v()}.{t}, {v()}.{t}")
    t = r.choice(["8b", "16b"])
    a(f"mov {v()}.{t}, {v()}.{t}")
    for op in ("tbl", "tbx"):
        n = r.randrange(1, 5)
        first = r.randrange(32)
        regs = ", ".join(f"v{(first + k) % 32}.16b" for k in range(n))
        t = r.choice(["8b", "16b"])
        a(f"{op} {v()}.{t}, {{{regs}}}, {v()}.{t}")
    for op in ("saddw", "uaddw"):
        wide, narrow = r.choice([("8h", "8b"), ("4s", "4h"), ("2d", "2s")])
        a(f"{op} {v()}.{wide}, {v()}.{wide}, {v()}.{narrow}")
        wide, narrow = r.choice([("8h", "16b"), ("4s", "8h"), ("2d", "4s")])
        a(f"{op}2 {v()}.{wide}, {v()}.{wide}, {v()}.{narrow}")
    for op in ("sshll", "ushll"):
        wide, narrow, bits = r.choice([("8h", "8b", 8), ("4s", "4h", 16), ("2d", "2s", 32)])
        a(f"{op} {v()}.{wide}, {v()}.{narrow}, #{r.randrange(bits)}")
        wide, narrow, bits = r.choice([("8h", "16b", 8), ("4s", "8h", 16), ("2d", "4s", 32)])
        a(f"{op}2 {v()}.{wide}, {v()}.{narrow}, #{r.randrange(bits)}")
    for op in ("sxtl", "uxtl"):
        wide, narrow = r.choice([("8h", "8b"), ("4s", "4h"), ("2d", "2s")])
        a(f"{op} {v()}.{wide}, {v()}.{narrow}")
        wide, narrow = r.choice([("8h", "16b"), ("4s", "8h"), ("2d", "4s")])
        a(f"{op}2 {v()}.{wide}, {v()}.{narrow}")
    for op in ("ld1", "st1"):
        n = r.randrange(1, 5)
        first = r.randrange(32)
        t = arr()
        regs = ", ".join(f"v{(first + k) % 32}.{t}" for k in range(n))
        size = n * (16 if t in ("16b", "8h", "4s", "2d") else 8)
        a(f"{op} {{{regs}}}, [{xs()}]")
        a(f"{op} {{{regs}}}, [{xs()}], #{size}")
        a(f"{op} {{{regs}}}, [{xs()}], {x()}")
    # floating point
    for op in ("fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fnmul"):
        t = r.choice([d, s])
        a(f"{op} {t()}, {t()}, {t()}")
    for op in ("fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx", "frinti"):
        t = r.choice([d, s])
        a(f"{op} {t()}, {t()}")
    for op in ("fcmp", "fcmpe"):
        t = r.choice([d, s])
        a(f"{op} {t()}, {t()}")
        a(f"{op} {t()}, #0.0")
    a(f"fmov {d()}, {d()}")
    a(f"fmov {s()}, {s()}")
    a(f"fmov {d()}, {xz()}")
    a(f"fmov {x()}, {d()}")
    a(f"fmov {s()}, {w()}")
    a(f"fmov {w()}, {s()}")
    a(f"fcvt {d()}, {s()}")
    a(f"fcvt {s()}, {d()}")
    for op in ("scvtf", "ucvtf"):
        a(f"{op} {r.choice([d(), s()])}, {r.choice([x(), w()])}")
    for op in ("fcvtzs", "fcvtzu", "fcvtms", "fcvtps", "fcvtns", "fcvtas"):
        a(f"{op} {r.choice([x(), w()])}, {r.choice([d(), s()])}")
    return out


DATA = """\
.section __TEXT,__cstring
l_str: .asciz "a\\tb\\n\\\\\\"q\\101\\x42\\0end"
.data
.p2align 3
_gdata: .quad 1, -1, 18446744073709551615, 0x7fffffffffffffff, _ext_data, _gdata, _local_fn, Lback
    .long 4294967295, -2147483648, Lsize
    .short 65535, -1
    .byte 255, 0x80, -128
Ltdata: .quad 0
Ltdata2: .quad Ltdata
.section __DATA,__const
.p2align 4
_tdata: .quad Lfwd, l_str, _gdata+8
.set Lsize, Lend_fn-_local_fn
"""


def forms_text(lines):
    body = "\n".join(f"    {ln}" for ln in lines)
    return f""".file 1 "/tmp/forms/src/forms.tern"
.file 2 "rel.tern"
.text
.globl _main
.p2align 2
_main:
Lback:
    .loc 1 3 5
{body}
_local_fn:
    .loc 2 1 1
    nop
    .loc 1 7 2
    .loc 1 2 9
Lfwd:
    ret
Lend_fn:
    .p2align 4
    ret
{DATA}"""


def check_forms(n, seed, tasm, minos):
    """n rounds of random operands for every form: the objects must be identical."""
    r = random.Random(seed)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(n):
            lines = forms(r)
            s = Path(tmp) / "forms.s"
            s.write_text(forms_text(lines))
            c, cerr, t, terr = assemble_both(s, tmp, tasm, minos)
            if c is None or t is None:
                bad += 1
                print(f"round {k}: clang: {cerr.strip()[:500] or 'ok'}\n  tasm: {terr.strip()[:500] or 'ok'}")
                if ":" in terr and terr.split(":")[1].strip().isdigit():
                    print("   ", s.read_text().splitlines()[int(terr.split(":")[1]) - 1])
                continue
            diffs = compare(c, t)
            if diffs:
                bad += 1
                print(f"round {k}: " + "\n".join(diffs)[:2000])
                tc = macho_cmp.parse(t)["sections"][0]["data"]
                cc = macho_cmp.parse(c)["sections"][0]["data"]
                for i in range(0, min(len(tc), len(cc)), 4):
                    if tc[i:i + 4] != cc[i:i + 4] and i // 4 < len(lines):
                        print(f"   {lines[i // 4]}: tasm {tc[i:i + 4][::-1].hex()} clang {cc[i:i + 4][::-1].hex()}")
    print(f"forms: {n} rounds of {len(forms(random.Random(0)))} instructions, {n - bad} identical")
    return bad == 0


# ------------------------------------------------------------------ programs

def tern_asm(path):
    """compiler.py's assembly for a .tern file (as `-S` prints it), or None if it doesn't compile."""
    r = subprocess.run([sys.executable, "-m", "tern.compiler", "-S", str(path)], capture_output=True, text=True,
                       cwd=ROOT, timeout=300, env={**os.environ, "TERN_NO_GPU": "1", "TERN_COMPILER": "python"})
    return r.stdout if r.returncode == 0 else None


def link_run(obj, tmp, name, asm=""):
    """Link obj with the C runtime (and the fused kernels of its assembly) as compiler.build does; run it;
    (exit status, output)."""
    from tern import compiler, target
    exe = Path(tmp) / name
    objs = [str(compiler.runtime_object(rt)) for rt in compiler.RUNTIMES]
    kernels = compiler.fzk_object(asm)
    if kernels is not None:
        objs.append(str(kernels))
    subprocess.run(target.cc(*compiler.CFLAGS, "-o", str(exe), str(obj), *objs,
                             *(a for f in compiler.FRAMEWORKS for a in ("-framework", f)), *target.LINK_FLAGS),
                   check=True, capture_output=True)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, "TERN_NO_GPU": "1"}, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def check_corpus(files, tasm, minos, run=False):
    if not files:
        files = sorted((ROOT / "tests" / "tc_corpus").glob("*.tern")) + sorted((ROOT / "examples").rglob("*.tern"))
    same = differ = both_fail = skipped = ran = varies = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            f = Path(f)
            s = Path(tmp) / "prog.s"
            if f.suffix == ".s":
                s.write_text(f.read_text())
            else:
                text = tern_asm(f)
                if text is None:
                    skipped += 1
                    continue
                s.write_text(text)
            c, cerr, t, terr = assemble_both(s, tmp, tasm, minos)
            if c is None and t is None:
                both_fail += 1
                print(f"{f}: both fail\n  clang: {cerr.strip().splitlines()[0]}\n  tasm: {terr.strip()}")
                continue
            if c is None or t is None:
                differ += 1
                print(f"{f}: clang {'fails' if c is None else 'ok'}, tasm {'fails' if t is None else 'ok'}: "
                      f"{(cerr if c is None else terr).strip()[:300]}")
                continue
            diffs = compare(c, t)
            if diffs:
                differ += 1
                print(f"{f}: " + "\n".join(diffs)[:2000])
                continue
            same += 1
            if run and f.suffix == ".tern":
                (Path(tmp) / "t.o").write_bytes(t)
                (Path(tmp) / "c.o").write_bytes(c)
                asm = s.read_text()
                rt = link_run(Path(tmp) / "t.o", tmp, "prog_t", asm)
                rc = link_run(Path(tmp) / "c.o", tmp, "prog_c", asm)
                ran += 1
                if rt != rc:
                    if link_run(Path(tmp) / "c.o", tmp, "prog_c", asm) != rc:
                        varies += 1  # clang's executable doesn't repeat itself either (timings, threads)
                    else:
                        differ += 1
                        print(f"{f}: the executables behave differently")
    print(f"corpus: {same} identical, {differ} differ, {both_fail} rejected by both, {skipped} don't compile"
          + (f"; {ran} linked and run, the same output"
             f"{f' ({varies} print run-dependent output, e.g. timings)' if varies else ''}" if run else ""))
    return differ == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["forms", "corpus", "file"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--tasm")
    args = ap.parse_args()
    tasm = Path(args.tasm) if args.tasm else build_tasm()
    minos = clang_minos()
    if args.mode == "forms":
        ok = check_forms(args.n, args.seed, tasm, minos)
    else:
        ok = check_corpus(args.files, tasm, minos, args.run)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
