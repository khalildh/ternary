"""The front end in tern (tern/tc/front.tern: parse, link, the static checks) against compiler.load_program
(docs/selfhost.md "The front end in tern").

    uv run python scripts/tfront_corpus.py           # build tern/tc natively, then compare on the whole corpus
    uv run python scripts/tfront_corpus.py -v        # list every difference in full
    uv run python scripts/tfront_corpus.py --exe "$(uv run python -m tern.ternc --path)" --no-snippets

Inputs: every examples/**/*.tern, tern/std/*.tern, tests/**/*.tern and ```tern block of docs/LANGUAGE.md (as files
in their directory: imports resolve next to them), and the string literals of tests/*.py that tern/parser.py
parses (the programs and snippets embedded in the tests; written to a temporary directory). For each, the compiled
tern/tc/main.tern with `--linked` must print `python -m tern.astdump prog --linked`'s text byte for byte, or the
error compiler.load_program raises (`ERROR <its text>`), a theorem the prover rejects included (the strings of
tests/*.py that tern/parser.py rejects only for a theorem are compared too). Programs whose syntax errors are not the
linker's (parse errors are tparse_corpus.py's business: counted, compared all the same) and constructs the tern
parser does not support are counted apart. The programs with theorems are also counted on their own.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tern import astdump  # noqa: E402
from tern import compiler as C  # noqa: E402
from tern import parser as P  # noqa: E402
from tern.runtime import TernError  # noqa: E402
from tparse_corpus import PROVER, UNSUPPORTED, corpus_files, doc_blocks, first_diff, test_strings  # noqa: E402


def python_front(src, path):
    """astdump --linked's text, or `ERROR <message>` as tern/tc prints it."""
    try:
        C.load_program(src, path)
    except TernError as e:
        return f"ERROR {e}\n"
    except RecursionError:
        return "crash\n"
    try:
        return astdump.dump_program(src, path, linked=True)
    except TernError as e:  # a theorem the prover rejects (Parser.program() with the file)
        return f"ERROR {e}\n"


def build(out):
    t = time.time()
    exe = Path(out) / "ternc"
    main = ROOT / "tern" / "tc" / "main.tern"
    C.python_build(main.read_text(), exe, str(main))
    print(f"compiled tern/tc in {time.time() - t:.1f} s")
    return str(exe)


def run_tern(exe, path):
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", exe, path, str(ROOT), str(ROOT), "--linked"],
                       cwd=ROOT, capture_output=True, text=True)
    out = r.stdout
    if r.returncode not in (0, 1):
        out += f"[exit {r.returncode}] {r.stderr[-500:]}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--exe", help="a compiled tern/tc/main.tern (default: build one)")
    ap.add_argument("--no-snippets", action="store_true", help="leave out the strings of tests/*.py")
    args = ap.parse_args()
    os.chdir(ROOT)
    tmp = Path(tempfile.mkdtemp(prefix="tfront_"))
    exe = args.exe or build(tmp)
    items = [(f, f, "files") for f in corpus_files()]
    docs = tmp / "docs"
    docs.mkdir()
    for i, (name, tags, src) in enumerate(doc_blocks()):
        path = docs / f"block{i}.tern"
        path.write_text(src)
        items.append((name, str(path), "docs"))
    if not args.no_snippets:
        snips = tmp / "snippets"
        snips.mkdir()
        for i, (name, src) in enumerate(test_strings()):
            if "\0" in src:
                continue
            try:
                P.parse(src)
            except TernError as e:
                if not PROVER.search(e.msg):
                    continue  # a syntax error: the parser's corpus, tparse_corpus.py
            except Exception:
                continue  # not a program
            path = snips / f"s{i}.tern"
            path.write_text(src)
            items.append((name, str(path), "snippets"))
    t0 = time.time()
    want = [python_front((ROOT / p).read_text(), p) for _, p, _ in items]
    t_py = time.time() - t0
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        got = list(ex.map(lambda it: run_tern(exe, it[1]), items))
    t_tern = time.time() - t0
    bad = 0
    for cat in ("files", "docs", "snippets"):
        same = errors = differ = unsupported = 0
        theorems = [0, 0, 0]  # programs with theorems: the same, of them rejected by the prover, differing
        for (name, path, c), g, w in zip(items, got, want):
            if c != cat:
                continue
            if "theorem" in (ROOT / path).read_text():
                theorems[0 if g == w else 2] += 1
                theorems[1] += g == w and w.startswith("ERROR") and bool(PROVER.search(w.split(": ", 1)[-1]))
            if UNSUPPORTED in g:
                unsupported += 1
            elif g == w:
                same += 1
                errors += w.startswith("ERROR")
            else:
                differ += 1
                print(f"DIFF {name} ({path}): " + (f"tern {g.strip()[:300]!r} / py {w.strip()[:300]!r}"
                                                   if g.startswith("ERROR") or w.startswith("ERROR") or len(g) < 200
                                                   else first_diff(g, w)))
        n = same + differ + unsupported
        if n:
            print(f"{cat}: {n} programs: {same} same ({errors} of them the same error), {differ} differing, "
                  f"{unsupported} unsupported; with theorems: {theorems[0]} same ({theorems[1]} of them rejected by "
                  f"the prover), {theorems[2]} differing")
        bad += differ
    print(f"python load_program + dump: {t_py:.1f} s in one process; tern: {t_tern:.1f} s with {args.jobs} processes")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
