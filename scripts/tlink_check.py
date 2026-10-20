"""Check tern's linker (tern/tc/link.tern, `main.tern --link`) against clang's link (docs/selfhost.md "Track 5").

    uv run python scripts/tlink_check.py corpus [FILES...]      .tern programs (default: tests/tc_corpus and examples)
    uv run python scripts/tlink_check.py compare a.out b.out    two executables, part by part

`corpus`: each program is compiled by compiler.py (`-S`), assembled by clang, and linked twice with the C runtime,
by clang (as compiler.build links) and by the linker; both executables run (TERN_NO_GPU=1, 60 s cap) and must
print the same. A program whose clang-linked executable doesn't repeat its own output (timings, threads) counts as
run-dependent, not as a difference. The tern-linked executables must also pass `codesign -v`. The linker is
tern/tc/main.tern compiled by compiler.py (build/tasm/tc, as scripts/tasm_check.py builds it; --tc PATH uses
another binary).

`compare` prints what differs between the load commands, segments, sections (names, sizes, flags) and the bound
symbols of two executables (`dyld_info -fixups`): what ld64 and the linker lay out differently.
"""

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import tasm_check  # noqa: E402


def sdk_path():
    return subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()


def runtime_objects():
    from tern import compiler
    return [str(compiler.runtime_object(rt)) for rt in compiler.RUNTIMES]


def lib_words(flags):
    """clang's -framework X / -lX flags as `--link` takes them (the same words); None if one is a file path."""
    if any(not (f == "-framework" or f.startswith("-l") or (i > 0 and flags[i - 1] == "-framework"))
           for i, f in enumerate(flags)):
        return None
    return list(flags)


def tlink_cmd(tc, out, objs, libs=(), sdk=None):
    """The linker's command line, linking as compiler.build does (its frameworks, then libSystem)."""
    from tern import compiler
    fw = [a for f in compiler.FRAMEWORKS for a in ("-framework", f)]
    return [str(tc), "--link", str(out), *map(str, objs), *libs, *fw, "-lSystem", "--sdk", sdk or sdk_path()]


def clang_link(out, objs, libs=()):
    from tern import compiler, target
    return target.cc(*compiler.CFLAGS, "-o", str(out), *map(str, objs),
                     *(a for f in compiler.FRAMEWORKS for a in ("-framework", f)), *libs, *target.LINK_FLAGS)


def run(exe, cwd=ROOT):
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, "TERN_NO_GPU": "1"}, cwd=cwd)
    return r.returncode, r.stdout + r.stderr


def check_corpus(files, tc):
    from tern import compiler, ffi
    if not files:
        files = sorted((ROOT / "tests" / "tc_corpus").glob("*.tern")) + sorted((ROOT / "examples").rglob("*.tern"))
    sdk = sdk_path()
    rt = runtime_objects()
    same = differ = skipped = varies = unsigned = 0
    t_clang = t_tlink = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in files:
            f = Path(f)
            text = tasm_check.tern_asm(f)
            if text is None:
                skipped += 1
                continue
            s = tmp / "prog.s"
            s.write_text(text)
            o = tmp / "prog.o"
            subprocess.run(["clang", "-c", "-o", str(o), str(s)], check=True)
            objs = [o, *rt]
            kernels = compiler.fzk_object(text)
            if kernels is not None:
                objs.append(kernels)
            flags = ffi.link_flags(compiler.load_program(f.read_text(), str(f)))
            libs = lib_words(flags)
            if libs is None:
                skipped += 1
                print(f"{f}: links a library file ({' '.join(flags)}): skipped")
                continue
            c_exe, t_exe = tmp / "prog_c", tmp / "prog_t"
            t = time.time()
            subprocess.run(clang_link(c_exe, objs, flags), check=True, capture_output=True)
            t_clang += time.time() - t
            t = time.time()
            r = subprocess.run(tlink_cmd(tc, t_exe, objs, libs, sdk), capture_output=True, text=True)
            t_tlink += time.time() - t
            if r.returncode != 0:
                differ += 1
                print(f"{f}: the linker fails: {(r.stdout + r.stderr).strip()[:500]}")
                continue
            if subprocess.run(["codesign", "-v", str(t_exe)], capture_output=True).returncode != 0:
                unsigned += 1
                print(f"{f}: codesign -v rejects the executable")
            rc, rt_ = run(c_exe), run(t_exe)
            if rc != rt_:
                if run(c_exe) != rc:
                    varies += 1
                else:
                    differ += 1
                    print(f"{f}: the executables behave differently\n  clang: {rc[0]} {rc[1][:300]!r}\n"
                          f"  tlink: {rt_[0]} {rt_[1][:300]!r}")
                    continue
            same += 1
    n = same + differ
    print(f"corpus: {same} run as clang's do{f' ({varies} with run-dependent output)' if varies else ''}, "
          f"{differ} differ, {skipped} skipped, {unsigned} signatures rejected; link time {t_tlink:.1f} s "
          f"(clang {t_clang:.1f} s) for {n}")
    return differ == 0 and unsigned == 0


def otool_sections(exe):
    out = subprocess.run(["otool", "-l", str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    cmds, secs = [], []
    cur = None
    for line in out:
        w = line.split()
        if len(w) >= 2 and w[0] == "cmd":
            cmds.append(w[1])
            cur = None
        elif len(w) == 2 and w[0] == "sectname":
            cur = {"sect": w[1]}
            secs.append(cur)
        elif cur is not None and len(w) == 2 and w[0] in ("segname", "size", "flags", "align"):
            cur[w[0]] = w[1]
    return cmds, secs


def binds(exe):
    out = subprocess.run(["dyld_info", "-fixups", str(exe)], capture_output=True, text=True, check=True).stdout
    b, rebases = set(), 0
    for line in out.splitlines()[2:]:
        w = line.split()
        if len(w) >= 5 and w[3] == "bind":
            b.add(w[4])
        elif len(w) >= 4 and w[3] == "rebase":
            rebases += 1
    return b, rebases


def compare(a, b):
    ca, sa = otool_sections(a)
    cb, sb = otool_sections(b)
    print(f"load commands only in {a}: {sorted(set(ca) - set(cb))}; only in {b}: {sorted(set(cb) - set(ca))}")
    da = {(s.get("segname"), s["sect"]): s for s in sa}
    db = {(s.get("segname"), s["sect"]): s for s in sb}
    for k in sorted(set(da) | set(db), key=str):
        x, y = da.get(k), db.get(k)
        if x is None or y is None:
            print(f"  {k[0]},{k[1]}: only in {a if y is None else b}" + f" ({(x or y).get('size')})")
        elif (x.get("size"), x.get("flags")) != (y.get("size"), y.get("flags")):
            print(f"  {k[0]},{k[1]}: size {x.get('size')} / {y.get('size')}, flags {x.get('flags')} / {y.get('flags')}")
    ba, ra = binds(a)
    bb, rb = binds(b)
    print(f"bound symbols: {len(ba)} / {len(bb)}; only in {a}: {sorted(ba - bb)}; only in {b}: {sorted(bb - ba)}")
    print(f"rebases: {ra} / {rb}")
    for exe in (a, b):
        r = subprocess.run(["codesign", "-v", str(exe)], capture_output=True, text=True)
        print(f"codesign -v {exe}: {'ok' if r.returncode == 0 else r.stderr.strip()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["corpus", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tc")
    args = ap.parse_args()
    if args.mode == "compare":
        compare(*args.files)
        return
    tc = Path(args.tc) if args.tc else tasm_check.build_tasm()
    print("linker:", shlex.join([str(tc), "--link", "..."]))
    sys.exit(0 if check_corpus(args.files, tc) else 1)


if __name__ == "__main__":
    main()
