"""The parser in tern (tern/std/tparse.tern) against tern/parser.py on the repository's tern code (docs/selfhost.md,
track 2).

    uv run python scripts/tparse_corpus.py              # the whole corpus: dumps, then error parity
    uv run python scripts/tparse_corpus.py --dumps      # only the dumps   (--errors: only error parity)
    uv run python scripts/tparse_corpus.py -j 4 -v      # 4 interpreter processes; -v lists every difference
    uv run python scripts/tparse_corpus.py --native     # the parser compiled (compiler.py), natively

Dumps: every examples/**/*.tern, tern/std/*.tern, tests/**/*.tern, the ```tern blocks of docs/LANGUAGE.md, and the
string literals of tests/*.py that the Python parser accepts (the programs embedded in the tests): the tern
parser's text (examples/tparse_dump.tern) must equal astdump.dump_program byte for byte. A program the tern parser
rejects as not supported (equations) counts as unsupported.

Error parity: every program the Python parser rejects (tern/parser.py parse(): a TernError) among the ```tern error
blocks of LANGUAGE.md and the string literals of tests/*.py (snippets of the diagnostics / errors tests, and
any other string that fails to parse: every input must give the same error), and the corpus files above: the
same message and line:col. Theorem-prover verdicts (tern/prove.py, not part of the parser) are left out.
"""

import argparse
import ast
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import astdump  # noqa: E402
from tern import parser as P  # noqa: E402
from tern.runtime import TernError  # noqa: E402

UNSUPPORTED = "not supported by the tern parser yet"
PROVER = re.compile(r"^theorem \S+( is false|: could not prove|: can't prove)")


def corpus_files():
    files = (glob.glob(str(ROOT / "examples/**/*.tern"), recursive=True) + glob.glob(str(ROOT / "tern/std/*.tern"))
             + glob.glob(str(ROOT / "tests/**/*.tern"), recursive=True))
    return sorted(os.path.relpath(f, ROOT) for f in files)


def doc_blocks(path=ROOT / "docs/LANGUAGE.md"):
    """(name, tags, source) for each ```tern block."""
    out, lines, i = [], path.read_text().splitlines(), 0
    while i < len(lines):
        m = re.match(r"^```tern\b(.*)$", lines[i])
        if m:
            start, body = i + 1, []
            i += 1
            while not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            out.append((f"LANGUAGE.md:{start}", set(m.group(1).split()), "\n".join(body) + "\n"))
        i += 1
    return out


def test_strings():
    """The string constants of tests/*.py (deduplicated)."""
    seen = {}
    for f in sorted(glob.glob(str(ROOT / "tests/*.py"))):
        try:
            tree = ast.parse(Path(f).read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
                seen.setdefault(node.value, f"{os.path.basename(f)}:{node.lineno}")
    return [(name, s) for s, name in seen.items()]


def py_dump(src, file):
    try:
        return astdump.dump_program(src, file)
    except TernError as e:
        return f"error: {e.pos[0]}:{e.pos[1]}: {e.msg}\n"


def py_parse_error(src):
    """The error text of tern/parser.py parse(), None if it parses, "crash" on another exception."""
    try:
        P.parse(src)
        return None
    except TernError as e:
        if e.pos is None:
            return "crash"
        return f"error: {e.pos[0]}:{e.pos[1]}: {e.msg}\n"
    except (RecursionError, Exception):  # Python parser bugs (IndexError at the end of the input, ...)
        return "crash"


NATIVE = []  # [path of the compiled examples/tparse_dump.tern] with --native


def build_native(out):
    from tern import compiler
    t = time.time()
    exe = Path(out) / "tparse_dump"
    compiler.build((ROOT / "examples/tparse_dump.tern").read_text(), exe, str(ROOT / "examples/tparse_dump.tern"))
    print(f"compiled the tern parser in {time.time() - t:.1f} s")
    NATIVE.append(str(exe))


def run_tern(paths, flags, jobs):
    """The tern parser's output for each path (examples/tparse_dump.tern in `jobs` interpreter processes, or the
    native build)."""
    out_dir = tempfile.mkdtemp(prefix="tparse_")
    cmd = NATIVE[:1] or [sys.executable, "-m", "tern", str(ROOT / "examples/tparse_dump.tern")]
    chunks = [paths[i::jobs] for i in range(jobs)]

    def work(k):
        d = os.path.join(out_dir, str(k))
        os.makedirs(d, exist_ok=True)
        if chunks[k]:
            r = subprocess.run(cmd + ["--out", d] + flags
                           + chunks[k], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                print(f"tern parser process {k} failed:\n" + "\n".join(r.stderr.splitlines()[-8:]))
        return [Path(d, f"{i + 1}.out").read_text() if Path(d, f"{i + 1}.out").exists() else "no output (crash)\n"
                for i in range(len(chunks[k]))]

    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(work, range(jobs)))
    shutil.rmtree(out_dir, ignore_errors=True)
    out = [None] * len(paths)
    for k in range(jobs):
        for i, text in enumerate(results[k]):
            out[k + i * jobs] = text
    return out


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())):
        if x != y:
            j = next((k for k, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
            return f"line {i + 1} col {j + 1}:\n    tern: ...{x[max(0, j - 60):j + 80]}\n    py:   ...{y[max(0, j - 60):j + 80]}"
    return f"lengths {len(a)} / {len(b)}"


def dumps(args, tmp):
    items = [(f, (ROOT / f).read_text(), f, "files") for f in corpus_files()]
    for name, tags, src in doc_blocks():
        if "error" not in tags:
            items.append((name, src, None, "files"))
    for name, src in test_strings():  # the programs embedded in the Python tests
        if "\0" not in src and not py_dump(src, None).startswith("error"):
            items.append((name, src, None, "snippets"))
    paths, want = [], []
    for i, (name, src, file, _) in enumerate(items):
        path = file or os.path.join(tmp, f"doc{i}.tern")
        if file is None:
            Path(path).write_text(src)
        paths.append(path)
        want.append(py_dump(src, path))
    t0 = time.time()
    got = run_tern(paths, ["--file"], args.jobs)
    secs = time.time() - t0
    differ = 0
    for cat in ("files", "snippets"):
        same = bad = unsupported = 0
        nbytes = 0
        for (name, src, _, c), g, w in zip(items, got, want):
            if c != cat:
                continue
            nbytes += len(src.encode())
            if g == w:
                same += 1
            elif UNSUPPORTED in g:
                unsupported += 1
                if args.verbose:
                    print(f"unsupported {name}: {g.strip()}")
            else:
                bad += 1
                print(f"DIFF {name}: {first_diff(g, w)}")
        what = ("corpus files and LANGUAGE.md blocks" if cat == "files" else
                "programs embedded in tests/*.py that the Python parser accepts")
        print(f"dumps, {what}: {same + bad + unsupported} programs ({nbytes / 1000:.0f} KB): {same} identical, "
              f"{bad} differing, {unsupported} unsupported")
        differ += bad
    nbytes = sum(len(src.encode()) for _, src, _, _ in items)
    print(f"dumps: {nbytes / 1000:.0f} KB in {secs:.1f} s with {args.jobs} processes "
          f"({nbytes / 1000 / secs / args.jobs:.1f} KB/s per process, {'native' if NATIVE else 'interpreter'} "
          f"startup included)")
    return differ


def errors(args, tmp):
    cands = [(name, src) for name, tags, src in doc_blocks() if "error" in tags]
    cands += test_strings()
    cands += [(f, (ROOT / f).read_text()) for f in corpus_files()]
    items, crashes, prover, nul = [], 0, 0, 0
    for name, src in cands:
        if "\0" in src:  # not a tern string (tern files are UTF-8 without NUL)
            nul += 1
            continue
        e = py_parse_error(src)
        if e is None:
            continue
        if e == "crash":
            crashes += 1
            continue
        if PROVER.search(e.split(": ", 2)[-1]):
            prover += 1
            continue
        items.append((name, src, e))
    paths = []
    for i, (name, src, _) in enumerate(items):
        path = os.path.join(tmp, f"err{i}.tern")
        Path(path).write_text(src)
        paths.append(path)
    t0 = time.time()
    got = run_tern(paths, ["--jumps"], args.jobs)
    secs = time.time() - t0
    same = differ = unsupported = 0
    for (name, src, w), g in zip(items, got):
        if g == w:
            same += 1
        elif UNSUPPORTED in g:
            unsupported += 1
        else:
            differ += 1
            print(f"ERRDIFF {name}: tern {g.strip()!r} / py {w.strip()!r}"
                  + (f"\n    src: {src[:200]!r}" if args.verbose else ""))
    print(f"errors: {len(items)} rejected inputs: {same} same error, {differ} differing, {unsupported} unsupported "
          f"({crashes} crash the Python parser, {prover} prover verdicts, {nul} with NUL bytes: left out); {secs:.0f} s")
    return differ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--dumps", action="store_true")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--native", action="store_true", help="run the parser compiled to a native executable")
    args = ap.parse_args()
    both = not args.dumps and not args.errors
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        if args.native:
            build_native(tmp)
        if args.dumps or both:
            bad += dumps(args, tmp)
        if args.errors or both:
            bad += errors(args, tmp)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
