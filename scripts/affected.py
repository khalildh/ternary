"""Which tests a change can affect: the tiers of scripts/check.py.

    uv run python scripts/affected.py                 # this branch's changes (vs. the merge base with origin/main)
    uv run python scripts/affected.py FILE...         # these files (paths relative to the repository)
    uv run python scripts/affected.py --why FILE...   # also how each test was reached
    uv run python scripts/affected.py --ci "$GITHUB_OUTPUT"   # CI: also the tier and the test files needing the Mac

Tiers:
  full      a change under CORE (the language, its runtime and compilers, the test harness, the dependencies),
            a run on main itself (nothing changed), or --full in check.py: every test, the GC-stress pass, the
            forward check and the benchmarks.
  targeted  only the test files the changed files can reach (below); their compiled tests are all GC-stressed.
  none      nothing reaches a test (a results table, a README nothing reads): no tests run.

A changed file reaches a test file through any chain of:
  - Python imports (ast; `from a import b` also counts a.b), and `python -m pkg` in a test's subprocess calls;
  - tern imports between programs outside tern/ (`import name` in the same directory);
  - references by name, in a string literal of a .py / .tern source (not a comment or docstring) or anywhere
    in a .sh one: the file's name ("chat_int.tern"), its path, or, for a program or data file, its stem
    ("forward");
  - directories: a source that globs or lists files (glob / rglob / iterdir / listdir) and names every part
    of one of the file's directories in its strings ("triadic" and "results", or "triadic/results") reaches
    every file in it; for a directory of one part only examples/ counts (rule 5 covers the experiments);
  - the experiment directory: a test that names the file's top-level directory (`wire_stark`, `triadic`: an
    import or the name in quotes) is reached by any file in it (cargo builds, subprocess runs), except text,
    tables and images (TEXT_SUFFIXES: a results table, a README), which only count where code names them or
    globs their directory.
Test files are where chains end: nothing is reached from one. Chains never enter CORE: the language imports
nothing from the rest of the repository, so a word there that happens to name a file ("forward", a hint citing
LANGUAGE.md) is not a dependency. A bare name that several files share (interp.py, train.py) counts only from a
source in the same top-level directory, or one that also names each directory of its path (ROOT / "scripts" /
"check.py"). The rules over-include rather than miss: a name in quotes is matched as text. What they can't see is a
dependency that names nothing (a path computed from parts no source spells out); CORE covers the code
everything depends on, and a full run (check.py --full, or on main) covers the rest.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Changes here can affect any test: the full tier.
CORE = ("tern/", "tests/conftest.py", "tests/nogpu/", "pyproject.toml", "uv.lock", ".python-version")
# Read by no code (the CI workflows): a change here reaches no test, and its name ("ci", "nightly") is no reference.
NO_REACH = (".github/",)
# Never scanned as sources (large, generated, or not part of the repository's code).
SKIP_DIRS = {".git", ".github", ".venv", "data", "runs", "build", "__pycache__", "node_modules", ".claude", "target",
             ".pytest_cache"}
SOURCE_SUFFIXES = {".py", ".tern", ".sh"}
# Top-level directories too general to stand for "the experiment" (rule 5): their files go by the other rules.
GENERAL_DIRS = {"examples", "tests", "scripts", "docs", "benchmarks"}
TEXT_SUFFIXES = {".md", ".txt", ".rst", ".csv", ".tsv", ".log", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf"}
GLOBBING = re.compile(r"\b(r?glob|iterdir|listdir|scandir|walk)\(")


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=60).stdout
    except subprocess.TimeoutExpired:
        return ""


def base():
    """The commit the branch's changes are measured from: TERN_CHECK_BASE if set (CI: the PR's base, HEAD^1 of
    the merge commit it checks out), else the merge base with origin/main (or main). "" when git can't tell."""
    if os.environ.get("TERN_CHECK_BASE"):
        return git("rev-parse", "--verify", os.environ["TERN_CHECK_BASE"]).strip()
    return (git("merge-base", "HEAD", "origin/main") or git("merge-base", "HEAD", "main")).strip()


def changed_files():
    """Files this branch changes: against base(), plus uncommitted and untracked ones. Empty on main itself or
    when git can't tell."""
    base_ = base()
    out = git("diff", "--name-only", base_) if base_ else ""
    out += git("diff", "--name-only", "HEAD") + git("ls-files", "--others", "--exclude-standard")
    return sorted(set(out.split()))


def is_core(f):
    return any(f == c or (c.endswith("/") and f.startswith(c)) for c in CORE)


class Repo:
    """The repository's sources (.py / .tern / .sh outside SKIP_DIRS), their texts and import edges."""

    def __init__(self, root=REPO):
        self.root = root
        self.text = {}  # rel path -> source text
        self.name_count = {}  # base name -> how many files have it
        for p in self._walk(root):
            self.name_count[p.name] = self.name_count.get(p.name, 0) + 1
            if p.suffix in SOURCE_SUFFIXES:
                try:
                    self.text[p.relative_to(root).as_posix()] = p.read_text(errors="replace")
                except OSError:
                    pass
        self.strings = {rel: _strings(rel, text) for rel, text in self.text.items()}  # where references count
        self.globs = {rel for rel, text in self.text.items() if GLOBBING.search(text)}
        self.modules = {}  # dotted module name -> rel path
        for rel in self.text:
            if rel.endswith(".py"):
                parts = rel[:-3].split("/")
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts:
                    self.modules[".".join(parts)] = rel
        self.importers = {}  # rel path -> rel paths of the sources importing it
        for rel, text in self.text.items():
            for dep in self._imports(rel, text):
                self.importers.setdefault(dep, set()).add(rel)

    def _walk(self, d):
        for p in sorted(d.iterdir()):
            if p.is_dir():
                if p.name not in SKIP_DIRS and not p.name.startswith("."):
                    yield from self._walk(p)
            else:
                yield p

    def _module_files(self, name):
        """The files a dotted name refers to: the module, and the packages above it (their __init__ runs)."""
        out, parts = [], name.split(".")
        for i in range(1, len(parts) + 1):
            m = self.modules.get(".".join(parts[:i]))
            if m:
                out.append(m)
        return out

    def _imports(self, rel, text):
        deps = set()
        if rel.endswith(".py"):
            try:
                tree = ast.parse(text)
            except SyntaxError:
                tree = None
            pkg = rel[:-3].split("/")[:-1]
            for node in ast.walk(tree) if tree else ():
                if isinstance(node, ast.Import):
                    for a in node.names:
                        deps.update(self._module_files(a.name))
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ""
                    if node.level:
                        up = pkg[:len(pkg) - node.level + 1] if node.level > 1 else pkg
                        base = ".".join(up + ([base] if base else []))
                    deps.update(self._module_files(base))
                    for a in node.names:
                        deps.update(self._module_files(f"{base}.{a.name}" if base else a.name))
            # subprocess runs: `-m pkg.mod` (as one string or as list items "-m", "pkg.mod")
            for name in re.findall(r"""-m["']?\s*,?\s*["']?([A-Za-z_][\w.]*)""", text):
                deps.update(self._module_files(name))
                deps.update(self._module_files(name + ".__main__"))
        elif rel.endswith(".tern"):
            here = rel.rsplit("/", 1)[0] if "/" in rel else ""
            for name in re.findall(r"^\s*import\s+(\w+)", text, re.M):
                cand = f"{here}/{name}.tern" if here else f"{name}.tern"
                if cand in self.text:
                    deps.add(cand)
        return deps

    def referrers(self, f):
        """Sources naming file f (rel path) or one of its directories, as the module docstring says."""
        name = f.rsplit("/", 1)[-1]
        stem = name.rsplit(".", 1)[0]
        paths = [f"\0{f}\0", f"/{f}\0"]
        # (a bare stem names a program or data file, not a .py one or a text: "merging" is a word, not docs/merging.md)
        by_stem = not f.endswith(".py") and Path(f).suffix.lower() not in TEXT_SUFFIXES
        bare = [f"\0{name}\0"] + ([f"\0{stem}\0"] if by_stem else [])
        shared = self.name_count.get(name, 0) > 1
        top = f.split("/", 1)[0]
        parts = f.split("/")[:-1]
        dirs = [parts[:i] for i in range(len(parts), 0, -1) if i > 1 or parts[:i] == ["examples"]]
        out = set()
        for rel, strs in self.strings.items():
            if rel == f:
                continue
            if any(n in strs for n in paths):
                out.add(rel)
            elif any(n in strs for n in bare) and (not shared or rel.split("/", 1)[0] == top
                                                   or all(f"\0{p}\0" in strs for p in parts)):
                out.add(rel)
            elif rel in self.globs and any("\0" + "/".join(d) + "\0" in strs or all(f"\0{p}\0" in strs for p in d)
                                           for d in dirs):
                out.add(rel)
        return out

    def experiment_tests(self, f):
        """Test files naming f's top-level directory (an import of it, or its name in quotes)."""
        top = f.split("/", 1)[0]
        if "/" not in f or top in GENERAL_DIRS or Path(f).suffix.lower() in TEXT_SUFFIXES:
            return set()
        pat = re.compile(rf"""(^\s*(from|import)\s+{re.escape(top)}\b|["']{re.escape(top)}["'/])""", re.M)
        return {rel for rel, text in self.text.items() if is_test(rel) and pat.search(text)}


def _strings(rel, text):
    """The string literals of a source, each wrapped in NUL and split at "/" too ("a/b.tern" gives a/b.tern, a and
    b.tern), so a name is matched whole: "\0name\0" in the result. A .sh script counts as all strings."""
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return ""
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docs.add(id(first.value))
        lits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in docs]
    elif rel.endswith(".tern"):
        lits = re.findall(r'"((?:[^"\\\n]|\\.)*)"', text)
    else:
        lits = text.split()
    out = []
    for s in lits:
        for w in re.split(r"[\s,:;()\[\]{}=]+", s):  # (a command line, a list of names, an f-string's parts)
            if w:
                out.append(w)
                out.extend(w.split("/"))
    return "\0" + "\0".join(out) + "\0"


def is_test(rel):
    return rel.startswith("tests/") and rel.rsplit("/", 1)[-1].startswith("test_") and rel.endswith(".py")


def all_tests(repo=REPO):
    return sorted(str(p.relative_to(repo)) for p in (repo / "tests").glob("test_*.py"))


def shard(tests, k, n, repo=REPO):
    """The k-th (1-based) of n shards of the test files: largest first, each to the lightest shard so far (bytes of
    source as the stand-in for run time), so the shards take about as long."""
    loads, parts = [0] * n, [[] for _ in range(n)]
    for t in sorted(tests, key=lambda t: (-(repo / t).stat().st_size, t)):
        i = loads.index(min(loads))
        loads[i] += (repo / t).stat().st_size
        parts[i].append(t)
    return sorted(parts[k - 1])


# A test file needs the Mac (CI's macOS job) when it names one of these: MLX and Metal skip on Linux, Mach-O and
# ternc (compiler.build() uses it only on macOS arm64) don't exist there.
MAC_MARKERS = re.compile(r"\bmlx\b|METAL|[Mm]etal|darwin|ternc|Mach-O|macho|\.metallib|sandbox-exec|codesign")


def mac_tests(tests, repo=REPO):
    return [t for t in tests if MAC_MARKERS.search((repo / t).read_text(errors="replace"))]


def select(changed, repo=None):
    """(tier, test files, why): why maps each selected test file to the chain of files that reached it."""
    changed = [f for f in changed if f]
    if not changed:
        return "full", [], {"": ["nothing changed against main: the full suite"]}
    changed = [f for f in changed if not f.startswith(NO_REACH)]
    core = [f for f in changed if is_core(f)]
    if core:
        return "full", [], {"": [f"{core[0]} is under {', '.join(CORE)}" + (f" (+{len(core) - 1} more)" if len(core) > 1 else "")]}
    repo = repo or Repo()
    via = {}  # file -> the file it was reached from (None: changed)
    queue = deque()
    for f in changed:
        via[f] = None
        queue.append(f)
    while queue:
        f = queue.popleft()
        if is_test(f):
            continue  # (where chains end)
        nxt = set(repo.importers.get(f, ())) | repo.referrers(f)
        if f in changed:
            nxt |= repo.experiment_tests(f)
        for g in sorted(nxt):
            if g not in via and not is_core(g):
                via[g] = f
                queue.append(g)
    tests = sorted(f for f in via if is_test(f) and (repo.root / f).exists())
    why = {}
    for t in tests:
        chain, x = [], t
        while x is not None:
            chain.append(x)
            x = via[x]
        why[t] = chain[::-1]
    return ("targeted" if tests else "none"), tests, why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="changed files (default: this branch's changes)")
    ap.add_argument("--why", action="store_true", help="show the chain that reached each test file")
    ap.add_argument("--ci", metavar="FILE", help="append tier=, tests= and mac_tests= lines (the test files that "
                    "need the Mac, MAC_MARKERS) to FILE ($GITHUB_OUTPUT)")
    args = ap.parse_args()
    changed = args.files or changed_files()
    tier, tests, why = select(changed)
    if args.ci:
        mac = mac_tests(all_tests() if tier == "full" else tests)
        with open(args.ci, "a") as f:
            f.write(f"tier={tier}\ntests={len(tests)}\nmac_tests={' '.join(mac)}\n")
        print(f"mac tests: {len(mac)}")
    print(f"tier: {tier} ({len(changed)} changed files)")
    if tier == "full":
        print("  " + why[""][0])
    for t in tests:
        print(f"  {t}" + (f"   <- {' <- '.join(why[t][-2::-1])}" if args.why else ""))


if __name__ == "__main__":
    main()
