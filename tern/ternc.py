"""The repository's ternc (docs/ternc.md): the tern compiler written in tern, as one command.

    uv run python -m tern.ternc prog.tern [-o out] [-S] [-c] [--run] [-- args...]
    uv run python -m tern.ternc --version
    uv run python -m tern.ternc --path          # where it is (built first if needed)

Runs <cache>/<key>/bin/ternc, where key is build_key() (a hash of tern/tc/**, tern/std/**, the C runtime's sources
and the headers and shaders they include, the prelude, clang's version) and <cache> is CACHE: build/ternc-cache in
the main checkout (ternary.paths.MAIN; TERNC_CACHE overrides it), shared by its worktrees. A checkout whose sources hash to a key nobody has
built builds it first, once (scripts/bootstrap.py --quick --dist: compiler.py compiles tern/tc, whose assembly is the
bootstrap's fixed point, and tc packages itself with the runtime library and the embedded standard library; ~20 s),
under a lock, into a temporary directory renamed into place; checkouts with other keys (a branch that changed
tern/tc) keep theirs. No binary is committed. TERNC_REBUILD=1 forces a build. Entries unused for PRUNE_AGE are
removed when another is built.

tern/compiler.py's build() and `python -m tern.compiler` use it (TERN_COMPILER, compiler.compiler_choice).
"""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:  # the main checkout's build/ (git-ignored), shared by its worktrees (even one with a build/ of its own)
    from ternary.paths import MAIN as _MAIN
except ImportError:  # tern/ used without the rest of the repository
    _MAIN = ROOT
CACHE = Path(os.environ.get("TERNC_CACHE", _MAIN / "build" / "ternc-cache"))
PRUNE_AGE = 14 * 86400  # seconds since an entry's last use (its KEY file's mtime)


def sources(root=ROOT):
    """The files ternc is built from, sorted (paths relative to root)."""
    from . import compiler
    repo = compiler.RUNTIME_C.parent.parent
    rels = {Path("tern/datatypes.py")}
    rels |= {p.relative_to(root) for p in root.glob("tern/tc/**/*.tern")}
    rels |= {p.relative_to(root) for p in root.glob("tern/std/**/*") if p.is_file() and "__pycache__" not in p.parts}
    for rt in compiler.RUNTIMES:
        rel = rt.relative_to(repo)
        rels |= {rel, *(d.relative_to(repo) for d in compiler.RUNTIME_DEPS.get(rt, []))}
        rels |= {d.relative_to(root) for d in compiler.local_includes(root / rel)}
    return sorted(rels)


def build_key(root=ROOT):
    """A hash of everything ternc's behavior depends on: its sources (above) and the C compiler."""
    from . import compiler
    h = hashlib.sha256(compiler._clang_version().encode())
    for rel in sources(root):
        h.update(str(rel).encode() + b"\0" + (root / rel).read_bytes() + b"\0")
    return h.hexdigest()[:20]


def current(build, key):
    try:
        return (build / "KEY").read_text().strip() == key and (build / "bin" / "ternc").is_file()
    except OSError:
        return False


def bootstrap_build(dist, key):
    """Build ternc into dist (bin/ternc, lib/libtern_rt.a) with the bootstrap's quick path."""
    cmd = [sys.executable, str(ROOT / "scripts" / "bootstrap.py"), "--quick", "--out", str(dist) + ".bootstrap",
           "--dist", str(dist), "--version", f"dev-{key[:12]}", "--id", key]
    env = {**{k: v for k, v in os.environ.items() if k != "TERN_GC_STRESS"}, "TERN_COMPILER": "python"}
    try:
        subprocess.run(cmd, check=True, stdout=sys.stderr, cwd=ROOT, env=env)
    finally:
        shutil.rmtree(str(dist) + ".bootstrap", ignore_errors=True)


_keys = {}  # root -> build_key(root), once per process


def ensure(root=ROOT, cache=None, builder=bootstrap_build, key=None):
    """cache/<key>/bin/ternc, built first if it isn't there. Safe with several processes and checkouts: one builds
    (under cache/<key>.lock) into a temporary directory that is renamed into place."""
    cache = CACHE if cache is None else cache
    rebuild = os.environ.get("TERNC_REBUILD", "") not in ("", "0")
    if key is None:
        if rebuild or root not in _keys:
            _keys[root] = build_key(root)
        key = _keys[root]
    build = cache / key
    exe = build / "bin" / "ternc"
    if current(build, key) and not rebuild:
        _touch(build / "KEY")
        return exe
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current(build, key) and not rebuild:
            return exe
        print(f"ternc: building {build} (for these sources; once per change)", file=sys.stderr)
        tmp = cache / f"{key}.tmp{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        builder(tmp, key)
        (tmp / "KEY").write_text(key + "\n")
        old = cache / f"{key}.old{os.getpid()}"
        if build.exists():
            os.replace(build, old)
        os.replace(tmp, build)
        shutil.rmtree(old, ignore_errors=True)
        if rebuild:
            os.environ["TERNC_REBUILD"] = "0"  # once per process (its later builds use this one)
    prune(cache, keep=key)
    return exe


def _touch(p):
    """Mark an entry used (at most once a day: PRUNE_AGE is coarse)."""
    try:
        if time.time() - p.stat().st_mtime > 86400:
            os.utime(p)
    except OSError:
        pass


def prune(cache, keep, age=PRUNE_AGE):
    """Remove the entries (and stray temporary directories) not used for age seconds, except keep. An entry is
    removed under its lock, so a build of the same key waits for it."""
    now = time.time()
    for d in cache.iterdir() if cache.is_dir() else []:
        if not d.is_dir() or d.name == keep or ".old" in d.name:
            continue
        name = d.name.split(".tmp")[0]
        try:
            used = (d / "KEY").stat().st_mtime if (d / "KEY").exists() else d.stat().st_mtime
        except OSError:
            continue
        if now - used < age:
            continue
        with open(cache / f"{name}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue  # being built or removed by another process
            shutil.rmtree(d, ignore_errors=True)


def env():
    """The environment to run ternc in: without TERN_GC_STRESS (ternc is a tern program, and a collection per
    allocation makes a compile take minutes) or TERN_ERROR_FILE (for the program it builds)."""
    return {k: v for k, v in os.environ.items() if k not in ("TERN_GC_STRESS", "TERN_ERROR_FILE")}


def main():
    exe = ensure()
    if sys.argv[1:] == ["--path"]:
        print(exe)
        return
    # this checkout's standard library, not the copy embedded by whichever checkout built the shared ternc (the
    # same text, named under another directory)
    os.environ.setdefault("TERN_ROOT", str(ROOT))
    os.execv(exe, [str(exe), *sys.argv[1:]])


if __name__ == "__main__":
    main()
