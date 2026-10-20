"""The tern compiler in tern (tern/tc) against tern/compiler.py, from source (docs/selfhost.md track 3 "Coverage").

    uv run python scripts/tc_corpus.py --exe build/ternc          # every example, LANGUAGE.md block, tc_corpus program
    uv run python scripts/tc_corpus.py --exe build/ternc -v       # and every difference
    uv run python scripts/tc_corpus.py --exe build/ternc examples/foo.tern ...   # just these files

For each program, `ternc prog.tern ROOT ROOT` must print `python -m tern.compiler -S prog.tern`'s assembly (the
Apple dialect compile_source returns) byte for byte, or the same `ERROR <message>`. UNSUPPORTED outputs are
counted by construct. compiler.py's outputs are cached (build/tc_corpus/cache, keyed by the source, the path and
the Python compiler's sources); C symbols of extern declarations are assumed to resolve, as in tests/test_tc.py.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TERN_NO_GPU", "1")

from tern import compiler as C  # noqa: E402
from tern import ffi  # noqa: E402
from tern.runtime import TernError  # noqa: E402
from tparse_corpus import doc_blocks, test_strings  # noqa: E402
from tern import parser as P  # noqa: E402

PROVER = re.compile(r"^ERROR \S+ theorem \S+( is false|: could not prove|: can't prove)")

OUT = ROOT / "build" / "tc_corpus"
ffi.resolve = lambda decl, lib, framework: ffi.check_decl(decl)


def py_key():
    h = hashlib.sha256()
    for f in sorted((ROOT / "tern").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def python_compiler(path, key):
    src = path.read_text()
    h = hashlib.sha256((key + str(path) + "\0" + src).encode()).hexdigest()[:24]
    cache = OUT / "cache" / f"{h}.s"
    if cache.exists():
        return cache.read_text()
    try:
        out = C.compile_source(src, str(path))
    except TernError as e:
        out = f"ERROR {e}\n"
    except Exception as e:  # noqa: BLE001  (a crash of the Python compiler)
        out = f"CRASH {type(e).__name__}: {e}\n"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(out)
    return out


def run_tern(exe, path, timeout):
    r = subprocess.run(["perl", "-e", f"alarm {timeout}; exec @ARGV", exe, str(path), str(ROOT), str(ROOT)],
                       cwd=ROOT, capture_output=True, text=True, env={**os.environ, "TERN_NO_GPU": "1"})
    out = r.stdout + "\n" if r.stdout and not r.stdout.endswith("\n") else r.stdout
    if r.returncode not in (0, 1, 2):
        out = f"CRASH exit {r.returncode}: {r.stderr[-300:]}"
    return out


def first_diff(a, b):
    la, lb = a.splitlines(), b.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"line {i + 1}: tern {x!r} / py {y!r}"
    return f"lengths {len(la)} / {len(lb)} lines"


def items_all():
    items = []
    for f in sorted(ROOT.glob("examples/**/*.tern")):
        items.append(("examples", f))
    docs = OUT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for i, (name, tags, src) in enumerate(doc_blocks()):
        p = docs / f"block{i:03d}.tern"
        if not p.exists() or p.read_text() != src:
            p.write_text(src)
        items.append(("LANGUAGE.md", p))
    for f in sorted((ROOT / "tests" / "tc_corpus").glob("*.tern")):
        items.append(("tc_corpus", f))
    for f in sorted((ROOT / "tests" / "tc_corpus" / "errors").glob("*.tern")):
        items.append(("tc_corpus errors", f))
    return items


def snippet_items(pattern):
    """The string literals of tests/*.py that tern/parser.py parses and that match pattern (the tests' programs)."""
    rx = re.compile(pattern)
    snips = OUT / "snippets"
    snips.mkdir(parents=True, exist_ok=True)
    items = []
    for name, src in test_strings():
        if "\0" in src or not rx.search(src):
            continue
        try:
            P.parse(src)
        except Exception:  # noqa: BLE001
            continue
        p = snips / (hashlib.sha256(src.encode()).hexdigest()[:12] + ".tern")
        if not p.exists():
            p.write_text(src)
        items.append(("snippets", p))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--exe", default=str(ROOT / "build" / "ternc"))
    ap.add_argument("-j", "--jobs", type=int, default=3)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--json", help="write per-file results here")
    ap.add_argument("--snippets", nargs="?", const=r"tensor|zeros\(|\bgpu\b|fused|launch|\btake\(|cast\(",
                    help="also the programs embedded in tests/*.py matching this regex (default: tensor-ish ones)")
    ap.add_argument("--only-snippets", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    items = [("files", Path(f).resolve()) for f in args.files] if args.files else [] if args.only_snippets else items_all()
    if args.snippets or args.only_snippets:
        items += snippet_items(args.snippets or r"tensor|zeros\(|\bgpu\b|fused|launch|\btake\(|cast\(")
    key = py_key()
    t0 = time.time()
    want = [python_compiler(p, key) for _, p in items]
    t_py = time.time() - t0
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        got = list(ex.map(lambda it: run_tern(args.exe, it[1], args.timeout), items))
    t_tern = time.time() - t0
    results = {}
    cats = {}
    for (cat, p), g, w in zip(items, got, want):
        rel = os.path.relpath(p, ROOT)
        if w.startswith("CRASH"):
            r = "python crash"
        elif g.startswith("UNSUPPORTED") or (g.startswith("ERROR") and "not supported by the tern parser yet" in g):
            r = "unsupported"
            if not g.startswith("UNSUPPORTED"):
                g = "UNSUPPORTED equations"
        elif PROVER.search(w):
            r = "prover"
        elif g == w:
            r = "same error" if w.startswith("ERROR") else "same"
        else:
            r = "differ"
        results[rel] = {"result": r, "py_error": w.startswith("ERROR"), "unsupported": g.strip()[:200]
                        if r == "unsupported" else ""}
        c = cats.setdefault(cat, Counter())
        c[r] += 1
        if r == "unsupported":
            c["u:" + re.sub(r" \(.*", "", g.strip()[12:])] += 1
        if r == "differ" and (args.verbose or args.files):
            if g.startswith(("ERROR", "CRASH")) or w.startswith("ERROR"):
                print(f"DIFF {rel}: tern {g.strip()[:300]!r} / py {w.strip()[:300]!r}")
            else:
                print(f"DIFF {rel}: {first_diff(g, w)}")
        elif args.files:
            print(f"{r.upper()} {rel}" + (f": {g.strip()[:200]}" if r == "unsupported" else ""))
    for cat, c in cats.items():
        n = sum(v for k, v in c.items() if not k.startswith("u:"))
        us = ", ".join(f"{k[2:]} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]) if k.startswith("u:"))
        print(f"{cat}: {n}: {c['same']} same, {c['same error']} same error, {c['differ']} differ, "
              f"{c['unsupported']} unsupported ({us}), {c['python crash']} python crash, {c['prover']} theorem-prover verdicts")
    print(f"python: {t_py:.1f} s; tern: {t_tern:.1f} s ({args.jobs} jobs)")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
