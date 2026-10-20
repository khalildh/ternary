"""Bootstrap the tern compiler in tern (tern/tc) to its fixed point, natively (docs/selfhost.md "Bootstrap").

    uv run python scripts/bootstrap.py [--out build/bootstrap] [--tasm] [--tlink] [--dist DIR [--quick]]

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

--tlink (macOS): the stages are linked by tern's linker (`--link`, tern/tc/link.tern) instead of clang: tc0 links tc1
(from tc0's object with --tasm, else clang's), and tc1 links tc1 again from stage 2's object: the same executable
byte for byte (the linker's fixed point). Every executable it writes must pass `codesign -v`.

Python is used for the AST dump of stages 1-2, building the C runtime and the stage-0 compile only; stage 3 uses
none of it.

--dist DIR (macOS): package the compiler as ternc (docs/ternc.md) into DIR: bin/ternc (tc1's code, or tc0's with
--quick, linked by tern's linker with the standard library and prelude embedded) and lib/libtern_rt.a (the C
runtime's objects and a manifest). --version / --commit / --id are what `ternc --version` prints and the build
identity the runtime library must match (--id: default tern/ternc.py build_key); --as names the embedded files'
directory (default the repository). --quick: stage 0 only, then package (what `python -m tern.ternc` builds: the
same assembly as the fixed point, without checking it again).

--seed TERNC: stage 0 is a released ternc compiling tern/tc (reading this repository's std, --root) instead of
compiler.py; the stages after it are the same (stage 1 is still compared with compiler.py's assembly).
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
    ap.add_argument("--tlink", action="store_true", help="link with tern's linker (macOS)")
    ap.add_argument("--dist", help="package ternc into this directory (bin/ternc, lib/libtern_rt.a)")
    ap.add_argument("--quick", action="store_true", help="with --dist: stage 0 only, then package")
    ap.add_argument("--version", default="dev", help="the version ternc --version prints")
    ap.add_argument("--commit", default="", help="the source commit ternc --version prints")
    ap.add_argument("--id", default="", help="the build identity (default: tern/ternc.py build_key)")
    ap.add_argument("--as", dest="as_root", default="", help="the directory the embedded std files are named under")
    ap.add_argument("--seed", help="a released ternc that builds tc0 (stage 0) instead of compiler.py")
    args = ap.parse_args()
    if (args.dist or args.quick) and target.LINUX:
        sys.exit("--dist: ternc links Mach-O executables (macOS only)")
    if args.quick and not args.dist:
        sys.exit("--quick goes with --dist")
    if args.tasm and target.LINUX:
        sys.exit("--tasm: the assembler writes Mach-O objects (macOS only)")
    if args.tlink and target.LINUX:
        sys.exit("--tlink: the linker writes Mach-O executables (macOS only)")
    out = Path(args.out).resolve()  # (tc0 runs with cwd=out below: a relative --out would not resolve there)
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
    if args.seed:  # (its own std is older: it reads this repository's, --root)
        subprocess.run([str(Path(args.seed).resolve()), str(main_tern), "-o", str(out / "tc0"), "--root", str(ROOT)],
                       check=True, cwd=ROOT)
        print(f"stage 0: {args.seed} built tc0 ({time.time() - t:.1f} s)")
        asm0 = None
    else:
        asm0 = compiler.python_build(main_tern.read_text(), out / "tc0", str(main_tern))  # (not ternc: stage 0)
        print(f"stage 0: compiler.py built tc0 ({time.time() - t:.1f} s)")
    if args.quick:
        if asm0 is None:
            sys.exit("--quick packages compiler.py's stage 0: not with --seed")
        s0 = out / "stage0.s"
        s0.write_text(asm0)
        subprocess.run([str(out / "tc0"), "--asm", str(s0), str(out / "stage0.o")], check=True, cwd=out)
        package(out / "tc0", out / "stage0.o", out, args)
        return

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
    if args.tlink:
        sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()
        libs = [*(a for f in compiler.FRAMEWORKS for a in ("-framework", f)), "-lSystem", "--sdk", sdk]

        def tlink(tc, exe, obj):  # tc links exe from obj and the runtime; the time it took
            t = time.time()
            r = subprocess.run([str(tc), "--link", str(exe), str(obj), *objs, *libs], capture_output=True, text=True)
            dt = time.time() - t
            if r.returncode != 0:
                sys.exit(f"{tc} --link {exe}: {(r.stdout + r.stderr).strip()}")
            if subprocess.run(["codesign", "-v", str(exe)], capture_output=True).returncode != 0:
                sys.exit(f"codesign -v rejects {exe}")
            return dt

        if not args.tasm:
            linked = out / "stage1.o"
            subprocess.run(target.cc("-c", "-o", str(linked), str(out / "stage1.native.s")), check=True, cwd=out)
        dt = tlink(out / "tc0", out / "tc1", linked)
        print(f"stage 1: tc0 linked tc1 in {dt:.2f} s (tern's linker; codesign -v accepts it)")
    else:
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
    if args.tlink:
        obj2 = out / "stage2.o"
        if not args.tasm:
            subprocess.run(target.cc("-c", "-o", str(obj2), str(s2)), check=True, cwd=out)
        again = out / "tlink2" / "tc1"  # the same name: the signature's identifier is the file's name
        again.parent.mkdir(exist_ok=True)
        dt = tlink(out / "tc1", again, obj2)
        if again.read_bytes() != (out / "tc1").read_bytes():
            sys.exit(f"stage 2: tc1 linked itself into a different executable ({again}; scripts/tlink_check.py "
                     f"compare names the parts)")
        print(f"stage 2: tc1 linked itself in {dt:.2f} s: the same executable byte for byte")
    s3 = out / "stage3.s"
    dt = run([str(out / "tc1"), str(main_tern), str(ROOT), str(ROOT)] + (["--x86"] if target.X86 else []), s3)
    if s3.read_text() != s1.read_text():
        sys.exit(f"stage 3: tc1's output from source differs from its output from the AST dump ({s3})")
    print(f"stage 3: tc1 compiled tern/tc from source (its own front end, no astdump) in {dt:.1f} s: the same output")
    print(f"the self-built compiler: {out / 'tc1'}")
    if args.dist:
        obj = out / "stage2.o"
        if not obj.exists():
            subprocess.run(target.cc("-c", "-o", str(obj), str(s2)), check=True, cwd=out)
        package(out / "tc1", obj, out, args)


def package(tc, obj, out, args):
    """ternc in args.dist: tc (tc0 or tc1) writes the runtime library and the embedded files' object, and links
    its own object (obj) with them."""
    from tern import ternc
    t = time.time()
    dist = Path(args.dist).resolve()
    (dist / "bin").mkdir(parents=True, exist_ok=True)
    (dist / "lib").mkdir(parents=True, exist_ok=True)
    build_id = args.id or ternc.build_key()
    info = ["--version", args.version, "--id", build_id] + (["--commit", args.commit] if args.commit else [])
    libs = [*(a for f in compiler.FRAMEWORKS for a in ("-framework", f)), "-lSystem"]
    rt = dist / "lib" / "libtern_rt.a"
    objs = [str(compiler.runtime_object(r)) for r in compiler.RUNTIMES]
    subprocess.run([str(tc), "--rt-lib", str(rt), *info, *libs, *objs], check=True)
    embed = out / "embed.o"
    subprocess.run([str(tc), "--embed-object", str(embed), "--root", str(ROOT), *info,
                    *(["--as", args.as_root] if args.as_root else [])], check=True, cwd=out)
    sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()
    exe = dist / "bin" / "ternc"
    r = subprocess.run([str(tc), "--link", str(exe), str(obj), str(embed), str(rt), *libs, "--sdk", sdk],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{tc} --link {exe}: {(r.stdout + r.stderr).strip()}")
    if subprocess.run(["codesign", "-v", str(exe)], capture_output=True).returncode != 0:
        sys.exit(f"codesign -v rejects {exe}")
    version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"packaged {version} in {dist} ({time.time() - t:.1f} s): bin/ternc {exe.stat().st_size} bytes, "
          f"lib/libtern_rt.a {rt.stat().st_size} bytes")


if __name__ == "__main__":
    main()
