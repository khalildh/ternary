"""The compiled code's target platform: macOS (Mach-O, the default on a Mac) or Linux (ELF), both ARM64.

The code generator (tern/compiler.py) writes Apple-flavoured assembly: C symbols carry a leading
underscore (`bl _rt_alloc`), page addressing is `adrp x0, sym@PAGE` / `add x0, x0, sym@PAGEOFF`,
and sections are Mach-O segment,section pairs. For Linux, to_elf rewrites that text into the GNU
assembler's ELF dialect (no underscore, `:lo12:sym`, ELF section names); the instructions are the
same, since both platforms use the AAPCS64 calling convention for the calls the generated code
makes (it calls no variadic C function directly).

TERN_TARGET_OS=linux|darwin picks the target (default: the host's). On a Linux host that is not
ARM64, the toolchain cross-compiles (clang --target=aarch64-linux-gnu, linked with lld); running
the result needs an ARM64 machine or qemu-user (docs/linux.md).

TERN_CC overrides the C compiler / assembler / linker driver (default clang).
"""

import os
import platform
import re
import sys

TARGET_OS = os.environ.get("TERN_TARGET_OS") or ("darwin" if sys.platform == "darwin" else "linux")
if TARGET_OS not in ("darwin", "linux"):
    raise SystemExit(f"TERN_TARGET_OS={TARGET_OS!r}: expected darwin or linux")
LINUX = TARGET_OS == "linux"
CROSS = LINUX and platform.machine().lower() not in ("aarch64", "arm64")

CC = os.environ.get("TERN_CC", "clang").split()
# char is signed on Apple ARM64 and unsigned in the Linux AArch64 ABI: the runtime assumes Apple's
TARGET_FLAGS = (["--target=aarch64-linux-gnu"] if CROSS else []) + (["-fsigned-char"] if LINUX else [])
# -ldl: tern/rt_cuda.c's dlopen (in libc itself since glibc 2.34; older ones need libdl)
LINK_FLAGS = ((["-fuse-ld=lld"] if CROSS else []) + ["-pthread", "-lm", "-ldl"]) if LINUX else []
FRAMEWORKS = [] if LINUX else ["Accelerate", "Metal", "Foundation"]


def cc(*args):
    """The command line of the C compiler driver for the target."""
    return [*CC, *TARGET_FLAGS, *args]


# -- Mach-O assembly -> ELF assembly

SECTIONS = {
    "__TEXT,__text": ".text",
    "__TEXT,__cstring": '.section .rodata.str,"a",@progbits',
    "__TEXT,__const": '.section .rodata,"a",@progbits',
    "__DATA,__data": ".data",
    "__DATA,__const": '.section .data.rel.ro,"aw",@progbits',  # (holds addresses: relocated at load)
    "__DATA,__bss": ".bss",
}
_RELOC = re.compile(r"([A-Za-z_.$][\w.$]*)@(PAGEOFF|PAGE|GOTPAGEOFF|GOTPAGE)\b")
_RELOC_ELF = {"PAGE": "{}", "PAGEOFF": ":lo12:{}", "GOTPAGE": ":got:{}", "GOTPAGEOFF": ":got_lo12:{}"}
_SYM = re.compile(r"(?<![\w.$])_([A-Za-z_][\w$]*)")  # a C-level symbol: _name -> name
_DROP = (".subsections_via_symbols", ".build_version", ".macosx_version_min")


def _code(s):
    """Rewrite the symbols in s, a line's code outside string literals and comments."""
    s = _RELOC.sub(lambda m: _RELOC_ELF[m[2]].format(m[1]), s)
    return _SYM.sub(r"\1", s)


_ADDSUB = re.compile(r"^(\s*)(add|sub) (x\d+|sp), (x\d+|sp), #(\d+)\s*$")


def _addsub(m):
    """add / sub of an immediate past 12 bits as two instructions (high 12 bits shifted, then the low 12):
    Apple's assembler takes `sub sp, sp, #4432`, LLVM's ELF one (18) does not."""
    ind, op, d, n, imm = m[1], m[2], m[3], m[4], int(m[5])
    hi, lo = imm >> 12, imm & 4095
    out = [f"{ind}{op} {d}, {n}, #{hi}, lsl #12"]
    if lo:
        out.append(f"{ind}{op} {d}, {d}, #{lo}")
    return "\n".join(out)


def _line(line):
    stripped = line.strip()
    m = _ADDSUB.match(line)
    if m and 4096 <= int(m[5]) < 1 << 24:
        return _addsub(m)
    if stripped.startswith(_DROP):
        return None
    if stripped.startswith(".section"):
        name = stripped[len(".section"):].strip()
        seg = ",".join(p.strip() for p in name.split(",")[:2])
        if seg.startswith("__DWARF"):
            return False  # (the whole section is dropped: no DWARF line info on Linux yet)
        if seg not in SECTIONS:
            raise ValueError(f"no ELF section for Mach-O section {name!r}")
        return SECTIONS[seg]
    if stripped.startswith((".loc", ".file")):
        return None  # (their file table lives in the dropped DWARF sections' scheme)
    out, i, n = [], 0, len(line)
    while i < n:  # split off string literals and // comments, which keep their text
        c = line[i]
        if c == '"':
            j = i + 1
            while j < n and line[j] != '"':
                j += 2 if line[j] == "\\" else 1
            out.append(line[i:j + 1])
            i = j + 1
        elif line.startswith("//", i):
            out.append(line[i:])
            break
        else:
            j = i
            while j < n and line[j] != '"' and not line.startswith("//", j):
                j += 1
            out.append(_code(line[i:j]))
            i = j
    return "".join(out)


def to_elf(asm):
    """The ELF (GNU as) form of the compiler's Mach-O assembly text."""
    out, dropping = [], False
    for line in asm.split("\n"):
        stripped = line.strip()
        if dropping and stripped.startswith((".section", ".text", ".data")) and not stripped.startswith(".section __DWARF"):
            dropping = False
        if dropping:
            continue
        r = _line(line)
        if r is False:
            dropping = True
        elif r is not None:
            out.append(r)
    out.append('.section .note.GNU-stack,"",@progbits')  # (no executable stack)
    return "\n".join(out)


def target_asm(asm):
    """The assembly text for the target platform."""
    return to_elf(asm) if LINUX else asm


def _runs_aarch64_linux():
    """Whether this Linux host runs AArch64 executables: natively, or through a registered binfmt_misc
    handler (qemu-user)."""
    if not CROSS:
        return True
    try:
        with open("/proc/sys/fs/binfmt_misc/qemu-aarch64") as f:
            return f.readline().strip() == "enabled"
    except OSError:
        return False


def _runs_compiled():
    import shutil
    if not shutil.which(CC[0]):
        return False
    if LINUX:
        return sys.platform.startswith("linux") and _runs_aarch64_linux()
    return sys.platform == "darwin" and platform.machine() == "arm64"


# how much slower compiled programs run here than on the hardware (qemu-user emulation), for tests' time limits
TIME_SCALE = 6 if CROSS else 1
RUNS_COMPILED = _runs_compiled()  # compiled programs can be built and run here (the tests' gate)
METAL = RUNS_COMPILED and not LINUX  # ... and the Metal GPU runtimes are linked (macOS)
