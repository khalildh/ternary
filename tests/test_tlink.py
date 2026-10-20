"""tern's Mach-O linker (tern/tc/link.tern, `main.tern --link`, docs/selfhost.md track 5).

Executables linked by the linker (compiled natively by compiler.py) must run as clang-linked ones do and pass
`codesign -v`: a libSystem-only program from tern's assembler, a C program using every relocation and section
kind the runtime's objects use (thread locals, commons, GOT loads, binds and rebases, initializers, unwinding),
an Objective-C program (objc_msgSend stubs, selector and class references, CF strings, an exception caught through
several frames), errors, a tern program end to end, the interpreter writing the same bytes, and tc compiling the
linker. macOS only; scripts/tlink_check.py runs the whole corpus, scripts/bootstrap.py --tlink links tc itself.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import tasm_check  # noqa: E402
import tlink_check  # noqa: E402

from tern import astdump  # noqa: E402
from tern import compiler as C  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("clang") is None
                                or shutil.which("codesign") is None, reason="Mach-O executables: macOS with clang")

ENV = {**os.environ, "TERN_NO_GPU": "1"}


@pytest.fixture(scope="module")
def tc(tmp_path_factory):
    """tern/tc/main.tern compiled by compiler.py (the bootstrap's tc0), which links with --link."""
    out = tmp_path_factory.mktemp("tlink") / "tc"
    main = ROOT / "tern" / "tc" / "main.tern"
    C.python_build(main.read_text(), out, str(main))
    return out


@pytest.fixture(scope="module")
def sdk():
    return tlink_check.sdk_path()


def tlink(tc, sdk, out, objs, libs=("-lSystem",)):
    r = subprocess.run([str(tc), "--link", str(out), *map(str, objs), *libs, "--sdk", sdk], capture_output=True,
                       text=True, env=ENV)
    return r.returncode, r.stdout + r.stderr


def run(exe):
    r = subprocess.run(["perl", "-e", "alarm 30; exec @ARGV", str(exe)], capture_output=True, text=True, env=ENV)
    return r.returncode, r.stdout, r.stderr


def signed(exe):
    return subprocess.run(["codesign", "-v", str(exe)], capture_output=True).returncode == 0


HELLO = """\
.text
.globl _main
.p2align 2
_main:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    adrp x0, Lmsg@PAGE
    add x0, x0, Lmsg@PAGEOFF
    bl _puts
    adrp x8, _counter@PAGE
    ldr x9, [x8, _counter@PAGEOFF]
    add x0, x9, #3
    ldp x29, x30, [sp], #16
    ret
.section __TEXT,__cstring,cstring_literals
Lmsg:
    .asciz "hello from tlink"
.data
.p2align 3
_counter:
    .quad 2
"""


def test_libsystem_only(tmp_path, tc, sdk):
    """Assembled by tern's assembler, linked against libSystem only: one dylib, a stub, runs, signed."""
    s = tmp_path / "h.s"
    s.write_text(HELLO)
    o = tmp_path / "h.o"
    subprocess.run([str(tc), "--asm", str(s), str(o)], check=True, cwd=tmp_path)
    exe = tmp_path / "h"
    assert tlink(tc, sdk, exe, [o]) == (0, "")
    assert run(exe) == (5, "hello from tlink\n", "")
    assert signed(exe)
    libs = subprocess.run(["otool", "-L", str(exe)], capture_output=True, text=True, check=True).stdout
    assert [ln.split()[0] for ln in libs.split("\n")[1:-1]] == ["/usr/lib/libSystem.B.dylib"]
    # deterministic: the same inputs give the same bytes (the UUID comes from the content)
    again = tmp_path / "again" / "h"
    again.parent.mkdir()
    assert tlink(tc, sdk, again, [o]) == (0, "")
    assert again.read_bytes() == exe.read_bytes()
    # the signature covers the code: a changed instruction byte is caught
    data = bytearray(exe.read_bytes())
    data[data.index(bytes.fromhex("fd7bbfa9"))] ^= 1  # (stp x29, x30, [sp, #-16]!)
    bad = tmp_path / "bad"
    bad.write_bytes(bytes(data))
    assert not signed(bad)


RELOCS_C = r"""
#include <stdio.h>
#include <string.h>
#include <unwind.h>

__thread int tl_init = 5;          /* __thread_data, __thread_vars */
static __thread long tl_zero;      /* __thread_bss */
int common_a;                      /* commons (-fcommon) */
long common_b[4];
extern char **environ;             /* a GOT load of a dylib's data */
static const char *names[] = {"zero", "one", "two", "three"};   /* pointers to __cstring: rebases */
int (*fp)(const char *) = puts;    /* a pointer to an import: a bind */
static double table[] = {1.5, 2.25, -3.0};
struct node { struct node *next; int v; };
static struct node n2 = {0, 2}, n1 = {&n2, 1}, n0 = {&n1, 0};
static int ctor_ran;
__attribute__((constructor)) static void init(void) { ctor_ran = 42; }   /* __mod_init_func */

static _Unwind_Reason_Code cb(struct _Unwind_Context *ctx, void *arg) { (*(int *)arg)++; return _URC_NO_REASON; }
__attribute__((noinline)) int frames(int n) {   /* walks the stack through __unwind_info */
    if (n > 0) {
        int r = frames(n - 1);
        __asm__ volatile("" ::: "memory");
        return r;
    }
    int count = 0;
    _Unwind_Backtrace(cb, &count);
    return count;
}

__attribute__((noinline)) int sw(int x) {
    switch (x) { case 0: return 10; case 1: return 11; case 2: return 12; case 3: return 13; case 4: return 14;
                 case 5: return 15; case 6: return 16; default: return -1; }
}

int main(void) {
    tl_zero += 7;
    common_a = 3; common_b[3] = 9;
    fp("bind ok");
    printf("%d %ld %d %ld %s %s %s\n", tl_init, tl_zero, common_a, common_b[3], names[1], names[3],
           environ[0] ? "env" : "none");
    for (struct node *p = &n0; p; p = p->next) printf("%d ", p->v);
    printf("%.2f %.2f %.2f %d %d %d\n", table[0], table[1], table[2], ctor_ran, sw(3), sw(9));
    printf("unwind: %d more frames\n", frames(6) - frames(3));
    char buf[64];
    snprintf(buf, sizeof buf, "%s-%d", "fmt", (int)strlen("abc"));
    puts(buf);
    return 0;
}
"""


def test_relocations(tmp_path, tc, sdk):
    """A C object with thread locals, commons, GOT loads, binds, rebases, an initializer and a backtrace through
    the unwind info: linked by the linker, it prints what clang's link prints."""
    src = tmp_path / "r.c"
    src.write_text(RELOCS_C)
    o = tmp_path / "r.o"
    subprocess.run(["clang", "-O1", "-fcommon", "-c", "-o", str(o), str(src)], check=True)
    subprocess.run(["clang", "-o", str(tmp_path / "r_clang"), str(o)], check=True)
    exe = tmp_path / "r"
    assert tlink(tc, sdk, exe, [o]) == (0, "")
    want = run(tmp_path / "r_clang")
    assert want[0] == 0 and "unwind: 3 more frames" in want[1]
    assert run(exe) == want
    assert signed(exe)


EXC_M = r"""
#import <Foundation/Foundation.h>
static int depth(int n) {
    if (n == 0) @throw [NSException exceptionWithName:@"Boom" reason:[NSString stringWithFormat:@"at %d", n]
                                             userInfo:nil];
    int r = depth(n - 1);
    __asm__ volatile("" ::: "memory");
    return r;
}
int main(void) {
    @autoreleasepool {
        NSMutableArray *a = [NSMutableArray array];
        for (int i = 0; i < 3; i++) [a addObject:@(i * i)];
        printf("%s\n", [a componentsJoinedByString:@","].UTF8String);
        @try { depth(5); }
        @catch (NSException *e) { printf("caught %s: %s\n", e.name.UTF8String, e.reason.UTF8String); }
        @finally { printf("finally\n"); }
        printf("%s %lu\n", [[NSString stringWithUTF8String:"h\xc3\xa9llo"] uppercaseString].UTF8String,
               (unsigned long)a.count);
    }
    return 0;
}
"""


def test_objc(tmp_path, tc, sdk):
    """Objective-C: objc_msgSend stubs and selector references, class references and CF strings bound to
    Foundation / CoreFoundation (loaded as ld64 loads them), an exception thrown through frames and caught
    (personality, LSDA, a POINTER_TO_GOT type table)."""
    src = tmp_path / "e.m"
    src.write_text(EXC_M)
    o = tmp_path / "e.o"
    subprocess.run(["clang", "-O1", "-fobjc-arc", "-c", "-o", str(o), str(src)], check=True)
    subprocess.run(["clang", "-o", str(tmp_path / "e_clang"), str(o), "-framework", "Foundation"], check=True)
    exe = tmp_path / "e"
    assert tlink(tc, sdk, exe, [o], ["-framework", "Foundation", "-lSystem"]) == (0, "")
    assert run(exe) == run(tmp_path / "e_clang") == (0, "0,1,4\ncaught Boom: at 0\nfinally\nHÉLLO 3\n", "")
    assert signed(exe)
    libs = subprocess.run(["otool", "-L", str(exe)], capture_output=True, text=True, check=True).stdout
    loaded = [ln.split()[0] for ln in libs.split("\n")[1:-1]]
    assert loaded[:2] == ["/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
                          "/usr/lib/libSystem.B.dylib"]
    assert sorted(loaded[2:]) == ["/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
                                  "/usr/lib/libobjc.A.dylib"]  # re-exported by Foundation, public: bound directly


def test_errors(tmp_path, tc, sdk):
    s = tmp_path / "u.s"
    s.write_text(".text\n.globl _main\n.p2align 2\n_main:\n    bl _no_such_function\n    ret\n")
    o = tmp_path / "u.o"
    subprocess.run([str(tc), "--asm", str(s), str(o)], check=True, cwd=tmp_path)
    exe = tmp_path / "u"
    assert tlink(tc, sdk, exe, [o]) == (1, f"ERROR undefined symbol: _no_such_function (referenced from {o})\n")
    assert not exe.exists()
    s2 = tmp_path / "d.s"
    s2.write_text(".text\n.globl _main\n.p2align 2\n_main:\n    ret\n")
    o2 = tmp_path / "d.o"
    subprocess.run([str(tc), "--asm", str(s2), str(o2)], check=True, cwd=tmp_path)
    assert tlink(tc, sdk, exe, [o2, o2]) == (1, f"ERROR duplicate symbol _main in {o2} and {o2}\n")
    code, out = tlink(tc, sdk, exe, [o2], ["-lnosuchlib"])
    assert code == 1 and out.startswith("ERROR library not found: -lnosuchlib")
    code, out = tlink(tc, sdk, exe, [tmp_path / "missing.o"])
    assert code == 1 and out.startswith("ERROR ")
    s3 = tmp_path / "n.s"
    s3.write_text(".text\n.globl _start\n_start:\n    ret\n")
    o3 = tmp_path / "n.o"
    subprocess.run([str(tc), "--asm", str(s3), str(o3)], check=True, cwd=tmp_path)
    assert tlink(tc, sdk, exe, [o3]) == (1, "ERROR undefined symbol: _main (the entry point)\n")


def test_program(tmp_path, tc, sdk):
    """A tern program with no clang step after the runtime's objects: compiler.py's assembly, tern's assembler,
    tern's linker; it prints what the interpreter prints."""
    path = ROOT / "tests" / "tc_corpus" / "strings.tern"
    s = tmp_path / "p.s"
    s.write_text(tasm_check.tern_asm(path))
    o = tmp_path / "p.o"
    subprocess.run([str(tc), "--asm", str(s), str(o)], check=True, cwd=tmp_path)
    exe = tmp_path / "p"
    r = subprocess.run(tlink_check.tlink_cmd(tc, exe, [o, *tlink_check.runtime_objects()], sdk=sdk),
                       capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    assert signed(exe)
    want = subprocess.run([sys.executable, "-m", "tern", str(path)], capture_output=True, text=True, cwd=ROOT,
                          env=ENV)
    code, out, err = run(exe)
    assert code == 0 and out + err == want.stdout + want.stderr


def test_interpreter(tmp_path, tc, sdk):
    """link.tern in the interpreter (the reference semantics) writes the same executable as compiled."""
    s = tmp_path / "h.s"
    s.write_text(HELLO)
    o = tmp_path / "h.o"
    subprocess.run([str(tc), "--asm", str(s), str(o)], check=True, cwd=tmp_path)
    want = tmp_path / "c" / "h"
    want.parent.mkdir()
    assert tlink(tc, sdk, want, [o]) == (0, "")
    got = tmp_path / "i" / "h"
    got.parent.mkdir()
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), "--link", str(got),
                        str(o), "-lSystem", "--sdk", sdk], capture_output=True, text=True, timeout=600, env=ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    assert got.read_bytes() == want.read_bytes()


def test_tc_compiles_link(tmp_path, tc):
    """tc (compiled) compiles the linker to compiler.py's assembly (so it still compiles itself)."""
    for name in ("link.tern", "ar.tern", "sha256.tern"):
        (tmp_path / name).write_text((ROOT / "tern" / "tc" / name).read_text())
    path = tmp_path / "drv.tern"
    path.write_text('import link\nprint(link.link(args()[0], [args()[1]], ["-lSystem"], args()[2], ""))\n')
    want = C.compile_source(path.read_text(), str(path))
    ast = tmp_path / "drv.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    env = {k: v for k, v in os.environ.items() if k != "TERN_GC_STRESS"}  # a whole compile: minutes under stress
    r = subprocess.run([str(tc), str(ast), str(path), os.getcwd(), str(ROOT)], capture_output=True, text=True,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout == want
