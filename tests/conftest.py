"""Fix the default random seed for the whole suite (TERN_SEED, docs/LANGUAGE.md "Random"), so a
program that draws random numbers without calling rand_seed (a test, a docs example) prints the
same in the interpreter and compiled code, and on every run. Tests of the OS-seeded default
remove the variable themselves.

Which tests run compiled code (for the GC-stress pass of scripts/check.py). TERN_GC_STRESS is
read only by the compiled runtime (tern/rt_gc.c), so a test that never runs a compiled program
behaves the same under it. Every subprocess a test starts (in its own body or in a fixture it
uses) is classified, conservatively:

  - a Mach-O executable outside the system directories runs compiled code iff its file contains
    the string TERN_GC_STRESS (every program linked with the tern runtime does; a standalone C
    test helper doesn't);
  - `python -m tern` / `tern.check` / `tern.test` without `--compiled` runs the interpreter;
  - a few system tools (clang, git, ...) build or inspect but run nothing, and so does ternc (the compiler build()
    runs) without --run;
  - anything else (other python commands, shells, scripts, unreadable paths) counts as compiled.

A compiled run whose env sets TERN_GC_STRESS explicitly (while the ambient environment doesn't)
is "pinned": the stress pass can't change it. With TERN_TEST_RECORD=<dir>, each process writes
{nodeid: "compiled" | "pinned" | "python"} to <dir> at the end of the session. With
TERN_STRESS_SKIP=<file> (one node id per line, written by scripts/check.py from such a record),
those tests are deselected. A test missing from the record (new, crashed, renamed) is never in
the skip file, so it runs in the stress pass by default.

TERN_NO_GPU=1 keeps the run off the GPU, for when other jobs need it: compiled programs see no Metal device
(tern/rt_metal.m `rt_no_gpu`: their GPU paths fall back to the CPU), tern.target.METAL is False (so tests gated on
Metal skip), MLX can't be imported (tests/nogpu/mlx), and a test or test file that fails only for that (a
"TERN_NO_GPU", "no Metal device" or "no Metal GPU available" error) is reported as skipped.

On Linux, MLX (Apple's, for the GPU of a Mac) is never run: it can't be imported there either (tests/nogpu/mlx), and
a test or test file that fails only for that is reported as skipped. Everything else runs.

Tests marked `real_checkpoint` load a trained model from runs/ (the d768 hybrid, the BitNet run): minutes each,
mostly on the GPU, and far longer under TERN_GC_STRESS. They are skipped unless TERN_REAL_CKPT=1
(scripts/check.py --real-ckpt).
"""

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("TERN_SEED", "0")

NO_GPU = os.environ.get("TERN_NO_GPU") == "1"
NO_GPU_ERRORS = ("TERN_NO_GPU", "no Metal device", "no Metal GPU available")
LINUX = sys.platform.startswith("linux")
NO_MLX_ERROR = "MLX is disabled"  # (tests/nogpu/mlx's ImportError)
if NO_GPU or LINUX:
    _stubs = str(Path(__file__).resolve().with_name("nogpu"))
    sys.path.insert(0, _stubs)
    os.environ["PYTHONPATH"] = os.pathsep.join([_stubs, *filter(None, [os.environ.get("PYTHONPATH")])])

# --- run classification -----------------------------------------------------------------------

MARKER = b"TERN_GC_STRESS"
INTERP_MODULES = {"tern", "tern.check", "tern.test"}
# build / inspect tools that never run a program they produce
TOOLS = {"clang", "clang++", "cc", "c++", "ld", "git", "dsymutil", "xcrun", "nm", "otool", "codesign",
         "lipo", "strip", "file", "metal", "metallib", "uname", "sysctl"}
SYSTEM_DIRS = ("/bin/", "/sbin/", "/usr/", "/System/", "/Library/", "/opt/", "/Applications/")

_counts = {"compiled": 0, "pinned": 0}  # compiled runs in this process so far
_has_marker = {}  # (path, mtime_ns, size) -> bool


def _resolve(argv0, cwd, env, executable):
    exe = str(executable or argv0)
    if "/" not in exe:
        return shutil.which(exe, path=(env or os.environ).get("PATH"))
    p = Path(exe)
    return str(p if p.is_absolute() else Path(cwd or os.getcwd()) / p)


def _runs_compiled(argv, cwd, env, executable):
    """Whether starting argv may run a program linked with the tern runtime (see the module doc)."""
    if not argv:
        return True
    a0 = os.path.basename(str(argv[0]))
    if str(argv[0]) == sys.executable or a0.startswith("python"):
        args = [str(a) for a in argv[1:]]
        return not (len(args) >= 2 and args[0] == "-m" and args[1] in INTERP_MODULES and "--compiled" not in args)
    path = _resolve(argv[0], cwd, env, executable)
    if path is None:
        return True  # (Popen will fail; count it anyway)
    if path.startswith(SYSTEM_DIRS) and os.path.basename(path) in TOOLS:  # (not a test's ./file)
        return False
    if os.path.basename(path) == "ternc" and "--run" not in map(str, argv):  # compiles (compiler.build), runs nothing
        return False
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        if key not in _has_marker:
            data = Path(path).read_bytes()
            macho = data[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
            _has_marker[key] = not macho or path.startswith(SYSTEM_DIRS) or MARKER in data
        return _has_marker[key]
    except OSError:
        return True


def _note(argv, cwd=None, env=None, executable=None):
    if isinstance(argv, (str, bytes, os.PathLike)):
        argv = [argv]
    if not _runs_compiled(list(argv), cwd, env, executable):
        return
    pinned = env is not None and "TERN_GC_STRESS" in env and "TERN_GC_STRESS" not in os.environ
    _counts["pinned" if pinned else "compiled"] += 1


_popen_init = subprocess.Popen.__init__


def _popen(self, args, *a, **kw):
    try:
        if kw.get("shell"):
            _counts["compiled"] += 1
        else:
            _note(args, kw.get("cwd"), kw.get("env"), kw.get("executable"))
    except Exception:  # classification must never break a test: count it as compiled
        _counts["compiled"] += 1
    return _popen_init(self, args, *a, **kw)


subprocess.Popen.__init__ = _popen
_os_system = os.system


def _system(cmd):  # (unused by the suite; a shell command counts as compiled)
    _counts["compiled"] += 1
    return _os_system(cmd)


os.system = _system


_fixture_kind = {}  # id(FixtureDef) -> "compiled" / "pinned", set when its setup ran such programs
_record = {}  # nodeid -> kind


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    before = dict(_counts)
    yield
    if _counts["compiled"] > before["compiled"]:
        _fixture_kind[id(fixturedef)] = "compiled"
    elif _counts["pinned"] > before["pinned"]:
        _fixture_kind.setdefault(id(fixturedef), "pinned")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    before = dict(_counts)
    yield
    info = getattr(item, "_fixtureinfo", None)
    kinds = {_fixture_kind.get(id(fd)) for fds in (info.name2fixturedefs.values() if info else ()) for fd in fds}
    if _counts["compiled"] > before["compiled"] or "compiled" in kinds:
        _record[item.nodeid] = "compiled"
    elif _counts["pinned"] > before["pinned"] or "pinned" in kinds:
        _record[item.nodeid] = "pinned"
    else:
        _record[item.nodeid] = "python"


def pytest_sessionfinish(session):
    out = os.environ.get("TERN_TEST_RECORD")
    if out and _record:
        Path(out).mkdir(parents=True, exist_ok=True)
        tmp = Path(out) / f".{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(_record))
        os.replace(tmp, Path(out) / f"{os.getpid()}-{uuid.uuid4().hex[:8]}.json")


REAL_CKPT = os.environ.get("TERN_REAL_CKPT") == "1"


def pytest_collection_modifyitems(config, items):
    if not REAL_CKPT:
        skip_real = pytest.mark.skip(reason="loads a trained checkpoint: TERN_REAL_CKPT=1 to run")
        for item in items:
            if item.get_closest_marker("real_checkpoint"):
                item.add_marker(skip_real)
    skip_file = os.environ.get("TERN_STRESS_SKIP")
    if not skip_file:
        return
    skip = set(Path(skip_file).read_text().splitlines())
    keep = [i for i in items if i.nodeid not in skip]
    dropped = [i for i in items if i.nodeid in skip]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


# --- TERN_NO_GPU=1, and MLX on Linux: what fails only for want of the GPU / MLX is skipped ------------------------

def _skip_reason(rep):
    """Why a failed report is a skip instead (None: it is a failure)."""
    if not rep.failed:
        return None
    text = str(rep.longrepr)
    if NO_GPU and any(e in text for e in NO_GPU_ERRORS):
        return "Skipped: needs the GPU (TERN_NO_GPU=1)"
    if LINUX and NO_MLX_ERROR in text:
        return "Skipped: needs MLX (macOS only)"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    rep = (yield).get_result()
    why = _skip_reason(rep)
    if why:
        rep.outcome, rep.longrepr = "skipped", (str(collector.path), 0, why)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    why = _skip_reason(rep)
    if why:
        rep.outcome, rep.longrepr = "skipped", (str(item.path), item.location[1] or 0, why)
