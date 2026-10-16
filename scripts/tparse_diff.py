"""Compare the parser in tern with tern/parser.py on given files or snippets (docs/selfhost.md, track 2).

    uv run python scripts/tparse_diff.py prog.tern ...         # dumps (astdump.dump_program) must be identical
    uv run python scripts/tparse_diff.py --jumps -e 'fn f() { break }'   # a snippet; --jumps: parse() errors too
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import astdump  # noqa: E402
from tern import parser as P  # noqa: E402
from tern.runtime import TernError  # noqa: E402


def python_text(src, file, jumps):
    try:
        if jumps:
            P.parse(src, file)
        return astdump.dump_program(src, file)
    except TernError as e:
        return f"error: {e.pos[0]}:{e.pos[1]}: {e.msg}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("-e", "--expr", action="append", default=[], help="a program text")
    ap.add_argument("--jumps", action="store_true")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="tparse_diff_")
    paths = list(args.files)
    for i, src in enumerate(args.expr):
        p = os.path.join(tmp, f"snippet{i}.tern")
        Path(p).write_text(src)
        paths.append(p)
    flags = ["--file"] + (["--jumps"] if args.jumps else [])
    subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/tparse_dump.tern"), "--out", tmp] + flags + paths,
                   check=True, cwd=ROOT)
    bad = 0
    for i, path in enumerate(paths):
        got = Path(tmp, f"{i + 1}.out").read_text()
        want = python_text(Path(path).read_text(), path, args.jumps)
        if got == want:
            print(f"same  {path}")
            continue
        bad += 1
        print(f"DIFF  {path}")
        for j, (a, b) in enumerate(zip(got.splitlines(), want.splitlines())):
            if a != b:
                k = next((m for m, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                print(f"  line {j + 1} col {k + 1}\n  tern: ...{a[max(0, k - 80):k + 100]}\n  py:   ...{b[max(0, k - 80):k + 100]}")
                break
        else:
            print(f"  tern: {got[-200:]!r}\n  py:   {want[-200:]!r}")
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
