"""tern.test: run the test functions of tern files, in the interpreter or compiled.

    uv run python -m tern.test tests_dir/ more_test.tern     # interpreter
    uv run python -m tern.test --compiled tests_dir/          # native build of each file
    uv run python -m tern test tests_dir/                     # the same, via the tern CLI
    options: -k SUBSTRING (only tests whose name contains it), -v (show passing tests' output),
             --timeout SECONDS (per compiled run, default 60)

A test is a top-level `fn test_<name>()` with no parameters; the file's top-level statements
run first (once per run, see below), then each selected test in file order. A directory
argument means every `test_*.tern` / `*_test.tern` file under it. Inside a test use
`assert(cond, msg)`, `assert_eq(a, b)`, `assert_ne(a, b)` (prelude; a failure reports the call's
file:line:col and both values) or `panic(msg)`; any runtime error fails the test.

Isolation: a failing test ends the program it runs in, so the runner starts the program again
with the tests after it (top-level statements run again): a failure never stops other tests.
Per test it prints PASS / FAIL (with the error and the test's output), then a summary; the
exit status is 1 if a test failed, a file did not load, or no test was found.

How it works: the runner appends a dispatcher to the source that runs the tests named by
args() and prints a marker line before and after each (`@@tern-test start|pass <name>`), so
the interpreter and the compiled program run exactly the same code.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import parser as P
from .runtime import TernError
from .stdlib import TernExit

MARK = "@@tern-test "


def collect_files(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*.tern") if f.name.startswith("test_") or f.stem.endswith("_test"))
        else:
            files.append(p)
    return files


def discover(src, display):
    """Names of the top-level `fn test_*()` functions, in file order."""
    names = []
    for s in P.parse(src).stmts:
        if isinstance(s, P.Func) and s.name.startswith("test_"):
            if s.params:
                raise TernError(f"test function {s.name} must take no arguments", s.pos)
            names.append(s.name)
    return names


def with_dispatcher(src, names):
    body = "\n".join(f"        if n == \"{n}\" {{ {n}() }}" for n in names)
    return (src + ("" if src.endswith("\n") else "\n") + f"""
fn _tern_test_run() {{
    let names = args()
    let i = 0
    while i < len(names) {{
        let n = names[i]
        print("{MARK}start " + n)
{body}
        print("{MARK}pass " + n)
        i = i + 1
    }}
}}
_tern_test_run()
""")


def located(msg, display):
    """An error message with the test file's name in front of a bare line:col."""
    return f"{display}:{msg}" if re.match(r"\d+:\d+: ", msg) else msg


class InterpRunner:
    name = "interpreter"

    def __init__(self, src, path, display, timeout):
        self.src, self.path, self.display = src, path, display

    def run(self, names):
        """(output lines, error message or None) of one run with these tests."""
        from .interp import Interpreter
        out = []
        try:
            Interpreter(out=out.append, argv=names).run(self.src, str(self.path))
            return out, None
        except TernError as e:
            return out, located(str(e), self.display) if not getattr(e, "file", None) else str(e)
        except TernExit as e:
            return out, None if e.code == 0 else f"exit({e.code}) called"
        except RecursionError:
            return out, "stack overflow (recursion too deep)"


class CompiledRunner:
    name = "compiled"

    def __init__(self, src, path, display, timeout):
        from .compiler import build
        self.display, self.timeout = display, timeout
        self.tmp = tempfile.TemporaryDirectory()
        self.exe = Path(self.tmp.name) / "tests"
        build(src, self.exe, str(path))

    def run(self, names):
        try:
            r = subprocess.run([str(self.exe), *names], capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return out.splitlines(), f"timed out after {self.timeout} s"
        out = r.stdout.splitlines()
        if r.returncode == 0:
            return out, None
        err = [line for line in r.stderr.splitlines() if line.strip()]
        msg = err[-1] if err else f"exit code {r.returncode}"
        if msg.startswith("error: "):
            msg = located(msg[len("error: "):], self.display)
        elif not err:
            msg = f"exit({r.returncode}) called" if r.returncode > 0 else f"killed by signal {-r.returncode}"
        return out, msg


def run_file(path, runner_cls, pattern, timeout, verbose, write):
    """Runs one file's tests; returns (passed, failed, file_error)."""
    display = str(path)
    try:
        src = path.read_text()
        names = [n for n in discover(src, display) if pattern is None or pattern in n]
    except (OSError, TernError) as e:
        write(f"{display}: ERROR {located(str(e), display)}")
        return 0, 0, True
    if not names:
        write(f"{display}: no tests")
        return 0, 0, False
    try:
        runner = runner_cls(with_dispatcher(src, names), path, display, timeout)
    except TernError as e:
        write(f"{display}: ERROR {e if getattr(e, 'file', None) else located(str(e), display)}")
        return 0, 0, True
    except subprocess.CalledProcessError as e:
        write(f"{display}: ERROR build failed ({e})")
        return 0, 0, True
    write(f"{display} ({runner.name})")
    passed = failed = 0
    todo = list(names)
    while todo:
        lines, err = runner.run(todo)
        current, output, done = None, [], []
        for line in lines:
            if line.startswith(MARK + "start "):
                current, output = line[len(MARK) + 6:], []
            elif line.startswith(MARK + "pass "):
                done.append(current)
                passed += 1
                write(f"  PASS {current}")
                if verbose:
                    write("".join(f"    | {o}\n" for o in output).rstrip("\n"))
                current, output = None, []
            else:
                output.append(line)
        if current is None:
            if err is not None or len(done) < len(todo):  # failed outside any test
                write(f"  ERROR before the tests ran: {err or 'the program stopped early'}")
                for line in output:
                    write(f"    | {line}")
                failed += len(todo) - len(done)
            break
        failed += 1
        write(f"  FAIL {current}")
        write(f"    {err or 'the test ended the program'}")
        for line in output:
            write(f"    | {line}")
        todo = todo[todo.index(current) + 1:]
    return passed, failed, False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tern.test", description="Run the fn test_*() functions of tern files.")
    ap.add_argument("paths", nargs="+", help="test files or directories (test_*.tern / *_test.tern)")
    ap.add_argument("--compiled", action="store_true", help="build each file natively and run that")
    ap.add_argument("-k", dest="pattern", help="only tests whose name contains this")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the output of passing tests too")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per compiled run (default 60)")
    args = ap.parse_args(argv)
    files = collect_files(args.paths)
    runner = CompiledRunner if args.compiled else InterpRunner

    def write(s):
        if s:
            print(s, flush=True)

    passed = failed = errors = 0
    for f in files:
        p, fl, err = run_file(f, runner, args.pattern, args.timeout, args.verbose, write)
        passed, failed, errors = passed + p, failed + fl, errors + err
    summary = f"{passed} passed, {failed} failed"
    if errors:
        summary += f", {errors} file{'s' if errors > 1 else ''} with errors"
    print(f"== {summary} in {len(files)} file{'s' if len(files) != 1 else ''} ({runner.name}) ==")
    if passed + failed == 0 and not errors:
        print("no tests found", file=sys.stderr)
        return 1
    return 1 if failed or errors else 0


if __name__ == "__main__":
    sys.exit(main())
