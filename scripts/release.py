"""Make a ternc release (docs/ternc.md "Releases"): dist/tern-VERSION-macos-arm64.tar.gz.

    uv run python scripts/release.py VERSION [--allow-dirty]

1. The bootstrap with tern's assembler and linker (`scripts/bootstrap.py --tasm --tlink`): stages 1-3 must reach the
   fixed point (tc1 compiles itself to the same assembly, assembles it to the same object, links itself into the
   same executable). It then packages tc1 as ternc (--dist): bin/ternc, with VERSION, the commit and the build id
   embedded along with the standard library and prelude, and lib/libtern_rt.a, the C runtime of the same build.
2. Checks the package: `ternc --version`, and a program importing a std module built and run from a directory
   outside the repository, with the repository's tern/ unreadable (sandbox-exec), so nothing comes from the checkout.
3. Writes the tarball: tern-VERSION/{bin/ternc, lib/libtern_rt.a, README.md, COMMIT, VERSION}.

Nothing is tagged or published: the release is reviewed first. dist/ is git-ignored.
"""

import argparse
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import ternc  # noqa: E402

EMBEDDED_ROOT = "/ternc-embedded"  # the directory the embedded std files are named under (not read from disk)

README = """\
# tern {version} (macOS, Apple Silicon)

ternc, the compiler of the tern language written in tern, and its runtime library.

    bin/ternc            the compiler (the standard library and the prelude are embedded in it)
    lib/libtern_rt.a     the C runtime every program links (ternc finds it at ../lib from its bin/)

Built from commit {commit} (build id {build_id}).

## Use

    tar xzf tern-{version}-macos-arm64.tar.gz
    export PATH="$PWD/tern-{version}/bin:$PATH"
    ternc prog.tern                  # builds ./prog (signed arm64 executable)
    ternc prog.tern --run [-- args]  # builds and runs it
    ternc prog.tern -S               # prints the assembly
    ternc --version

Linking needs the macOS SDK (Xcode or the command line tools: `xcode-select --install`). Fused tensor kernels
are compiled with clang; nothing else is needed. Programs built here run on macOS {minos} or later.

The language: https://github.com/khalildh/ternary/blob/{commit}/docs/LANGUAGE.md; the compiler:
docs/ternc.md in the same repository.
"""


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()


def smoke(dist):
    """ternc from dist builds and runs a std-importing program outside the repository, reading nothing from it."""
    exe = dist / "bin" / "ternc"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        shutil.copytree(dist, Path(tmp) / "inst")
        work.mkdir()
        (work / "hello.tern").write_text(
            'import json\n'
            'let v = unwrap(json.parse("{\\"xs\\": [1, 2, 3]}"))\n'
            'print("hello from ternc", len(unwrap(json.as_list(unwrap(json.get(v, "xs"))))), 2 + 3)\n')
        cmd = [str(Path(tmp) / "inst" / "bin" / "ternc"), "hello.tern", "--run"]
        if shutil.which("sandbox-exec"):
            cmd = ["sandbox-exec", "-p", f'(version 1)(allow default)(deny file-read* (subpath "{ROOT / "tern"}"))',
                   *cmd]
        env = {k: v for k, v in os.environ.items() if k not in ("TERN_ROOT", "TERN_RT", "TERN_GC_STRESS")}
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env={**env, "TERN_NO_GPU": "1"}, timeout=120)
        if r.returncode != 0 or r.stdout != "hello from ternc 3 5\n":
            sys.exit(f"smoke test failed ({r.returncode}): {r.stdout}{r.stderr}")
        if subprocess.run(["codesign", "-v", str(work / "hello")], capture_output=True).returncode != 0:
            sys.exit("smoke test: codesign -v rejects the program ternc built")
    return subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=True).stdout.strip()


def tarball(dist, out, top):
    """dist's files under top/ in a gzipped tar, with fixed owners and times (the commit's)."""
    mtime = int(git("log", "-1", "--format=%ct"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in sorted(dist.rglob("*")):
            info = tar.gettarinfo(str(p), f"{top}/{p.relative_to(dist)}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = mtime
            info.mode = 0o755 if p.is_dir() or os.access(p, os.X_OK) else 0o644
            if p.is_file():
                with open(p, "rb") as f:
                    tar.addfile(info, f)
            else:
                tar.addfile(info)
    import gzip
    out.write_bytes(gzip.compress(buf.getvalue(), mtime=mtime))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", help="e.g. 1.0.0")
    ap.add_argument("--allow-dirty", action="store_true", help="release from a checkout with uncommitted changes")
    ap.add_argument("--out", default=str(ROOT / "dist"))
    args = ap.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", args.version):
        sys.exit(f"version {args.version!r}: expected MAJOR.MINOR.PATCH[-pre]")
    if sys.platform != "darwin":
        sys.exit("releases are built on macOS (arm64)")
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no") != ""
    if dirty and not args.allow_dirty:
        sys.exit("uncommitted changes: commit them, or pass --allow-dirty")
    commit_text = commit[:12] + ("-dirty" if dirty else "")
    build_id = ternc.build_key()
    work = ROOT / "build" / "release" / args.version
    shutil.rmtree(work, ignore_errors=True)
    dist = work / f"tern-{args.version}"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "bootstrap.py"), "--tasm", "--tlink",
                    "--out", str(work / "bootstrap"), "--dist", str(dist), "--version", args.version,
                    "--commit", commit_text, "--id", build_id, "--as", EMBEDDED_ROOT], check=True, cwd=ROOT)
    version = smoke(dist)
    print(f"smoke test: {version} built and ran a std-importing program outside the repository")
    minos = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "26.0")
    (dist / "README.md").write_text(README.format(version=args.version, commit=commit_text, build_id=build_id,
                                                  minos=minos))
    (dist / "COMMIT").write_text(commit + ("-dirty" if dirty else "") + "\n")
    (dist / "VERSION").write_text(args.version + "\n")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / f"tern-{args.version}-macos-arm64.tar.gz"
    tarball(dist, tgz, f"tern-{args.version}")
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()
    (out / f"{tgz.name}.sha256").write_text(f"{digest}  {tgz.name}\n")
    print(f"{tgz} ({tgz.stat().st_size} bytes, sha256 {digest})")
    for p in sorted(dist.rglob("*")):
        if p.is_file():
            print(f"  tern-{args.version}/{p.relative_to(dist)}  {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
