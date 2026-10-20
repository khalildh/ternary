"""Bootstrap the tern compiler in tern (tern/tc) to its fixed point, natively (docs/selfhost.md "Bootstrap").

    uv run python scripts/bootstrap.py [--out build/bootstrap]

stage 0: compiler.py builds tern/tc into a native executable (tc0).
stage 1: tc0 compiles tern/tc itself: its assembly must equal compiler.py's (`-S`), and is linked with the
         C runtime into tc1. On x86-64 Linux, tc emits x86-64 (`--x86`, tern/tc/x86.tern); on ARM64 the
         Apple dialect, which is rewritten for ELF on Linux (target.to_elf).
stage 2: tc1 compiles tern/tc again: its output must equal stage 1's (the fixed point).
stage 3: tc1 compiles tern/tc from its source, with its own front end (tern/tc/front.tern: parsing, linking and
         the static checks in tern; no AST dump): the same output again.

--tasm (macOS): the stages are assembled by tern's assembler (`--asm`, tern/tc/asm.tern) instead of clang: tc0
assembles stage 1 (the object must equal clang's for the same text) and tc1 is linked from that object; tc1 then
assembles stage 2, which must give the same object again. clang still links.

Python is used for the AST dump of stages 1-2, building the C runtime and the stage-0 compile only; stage 3 uses
none of it.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import compiler, target  # noqa: E402


def run(cmd, out):
    t = time.time()
    with open(out, "w") as f:
        subprocess.run(cmd, stdout=f, check=True)
    return time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "build" / "bootstrap"))
    ap.add_argument("--tasm", action="store_true", help="assemble with tern's assembler (macOS)")
    args = ap.parse_args()
    if args.tasm and target.LINUX:
        sys.exit("--tasm: the assembler writes Mach-O objects (macOS only)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    main_tern = ROOT / "tern" / "tc" / "main.tern"
    ast = out / "tc.ast"
    with open(ast, "w") as f:
        subprocess.run([sys.executable, "-m", "tern.astdump", str(main_tern), "--linked"], stdout=f, check=True,
                       cwd=ROOT)
    tc_args = [str(ast), str(main_tern), str(ROOT)] + (["--x86"] if target.X86 else [])

    def native_asm(asm):  # tc's output as the assembler takes it
        return asm if target.X86 or not target.LINUX else target.to_elf(asm)

    t = time.time()
    compiler.build(main_tern.read_text(), out / "tc0", str(main_tern))
    print(f"stage 0: compiler.py built tc0 ({time.time() - t:.1f} s)")

    ref = target.target_asm(compiler.compile_source(main_tern.read_text(), str(main_tern)))
    s1 = out / "stage1.s"
    dt = run([str(out / "tc0"), *tc_args], s1)
    if native_asm(s1.read_text()) != ref:
        sys.exit(f"stage 1: tc0's assembly differs from compiler.py's ({s1})")
    print(f"stage 1: tc0 compiled tern/tc in {dt:.1f} s: the same assembly as compiler.py")

    linked = out / "stage1.native.s"
    linked.write_text(native_asm(s1.read_text()))
    objs = [str(compiler.runtime_object(r)) for r in compiler.RUNTIMES]
    if args.tasm:
        comp_dir = os.path.realpath(out)  # the directory clang names in the line table (its cwd)
        obj = out / "stage1.o"
        t = time.time()
        subprocess.run([str(out / "tc0"), "--asm", str(linked), str(obj), "--comp-dir", comp_dir], check=True, cwd=out)
        dt = time.time() - t
        subprocess.run(target.cc("-c", "-o", str(out / "stage1.clang.o"), str(linked)), check=True, cwd=out)
        if obj.read_bytes() != (out / "stage1.clang.o").read_bytes():
            sys.exit(f"stage 1: tc0's object differs from clang's ({obj}; scripts/macho_cmp.py compares them)")
        print(f"stage 1: tc0 assembled it in {dt:.2f} s: the same object as clang -c")
        linked = obj
    subprocess.run(target.cc(*compiler.CFLAGS, "-o", str(out / "tc1"), str(linked), *objs,
                             *(a for f in compiler.FRAMEWORKS for a in ("-framework", f)), *target.LINK_FLAGS),
                   check=True)
    s2 = out / "stage2.s"
    dt = run([str(out / "tc1"), *tc_args], s2)
    if s2.read_text() != s1.read_text():
        sys.exit(f"stage 2: tc1's output differs from tc0's ({s2})")
    print(f"stage 2: tc1 (tc compiled by itself) compiled tern/tc in {dt:.1f} s: the same output (fixed point)")
    if args.tasm:
        t = time.time()
        subprocess.run([str(out / "tc1"), "--asm", str(s2), str(out / "stage2.o"), "--comp-dir", comp_dir], check=True,
                       cwd=out)
        dt = time.time() - t
        if (out / "stage2.o").read_bytes() != obj.read_bytes():
            sys.exit(f"stage 2: tc1's object differs from tc0's ({out / 'stage2.o'})")
        print(f"stage 2: tc1 assembled it in {dt:.2f} s: the same object")
    s3 = out / "stage3.s"
    dt = run([str(out / "tc1"), str(main_tern), str(ROOT), str(ROOT)] + (["--x86"] if target.X86 else []), s3)
    if s3.read_text() != s1.read_text():
        sys.exit(f"stage 3: tc1's output from source differs from its output from the AST dump ({s3})")
    print(f"stage 3: tc1 compiled tern/tc from source (its own front end, no astdump) in {dt:.1f} s: the same output")
    print(f"the self-built compiler: {out / 'tc1'}")


if __name__ == "__main__":
    main()
