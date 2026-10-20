"""The repository's ternc (docs/ternc.md): the tern compiler written in tern, as one command.

    uv run python -m tern.ternc prog.tern [-o out] [-S] [-c] [--run] [-- args...]
    uv run python -m tern.ternc --version

Runs build/ternc/bin/ternc when it is current: built from the sources it is keyed by (build_key: tern/tc/**,
tern/std/**, the C runtime's sources and the headers and shaders they include, the prelude, clang's version).
Otherwise it builds it first, once (scripts/bootstrap.py --quick --dist: compiler.py compiles tern/tc, whose
assembly is the bootstrap's fixed point, and tc packages itself with the runtime library and the embedded standard
library), so everyone's ternc matches their checkout and no binary is committed. TERNC_REBUILD=1 forces a build.
"""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "ternc"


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
    try:
        subprocess.run(cmd, check=True, stdout=sys.stderr, cwd=ROOT)
    finally:
        shutil.rmtree(str(dist) + ".bootstrap", ignore_errors=True)


def ensure(root=ROOT, build=BUILD, builder=bootstrap_build, key=None):
    """build/ternc/bin/ternc, built first if it isn't current. Safe with several processes: one builds (under a
    lock) and the result is renamed into place."""
    key = key or build_key(root)
    exe = build / "bin" / "ternc"
    if current(build, key) and os.environ.get("TERNC_REBUILD", "") in ("", "0"):
        return exe
    build.parent.mkdir(parents=True, exist_ok=True)
    with open(build.parent / f"{build.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current(build, key) and os.environ.get("TERNC_REBUILD", "") in ("", "0"):
            return exe
        print(f"ternc: building {build} (its sources changed; once per change)", file=sys.stderr)
        tmp = build.with_name(f"{build.name}.tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        builder(tmp, key)
        (tmp / "KEY").write_text(key + "\n")
        old = build.with_name(f"{build.name}.old{os.getpid()}")
        if build.exists():
            os.replace(build, old)
        os.replace(tmp, build)
        shutil.rmtree(old, ignore_errors=True)
    return exe


def main():
    exe = ensure()
    os.execv(exe, [str(exe), *sys.argv[1:]])


if __name__ == "__main__":
    main()
