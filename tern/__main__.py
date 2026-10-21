"""Run a .tern file, or start a REPL with no arguments.

    uv run python -m tern examples/demo.tern
    uv run python -m tern prog.tern a b c     # args() == ["a", "b", "c"]
"""

import os
import sys

from .interp import Interpreter
from .runtime import TernError, show


def repl():
    interp = Interpreter()
    print("tern REPL; Ctrl-D to exit")
    buf = ""
    while True:
        try:
            line = input("... " if buf else ">>> ")
        except EOFError:
            print()
            return
        buf += line + "\n"
        if buf.count("{") > buf.count("}"):
            continue
        try:
            result = interp.run(buf)
            if result is not None:
                print(show(result))
        except TernError as e:
            print(f"error: {e}")
        buf = ""


def main():
    if len(sys.argv) < 2:
        return repl()
    if sys.argv[1] == "test" and not os.path.isfile("test"):  # python -m tern test [paths]
        from .test import main as test_main
        sys.exit(test_main(sys.argv[2:]))
    src = open(sys.argv[1]).read()
    if os.environ.get("TERN_LINE_BUFFERED"):  # as compiled programs: flush stdout at every newline
        sys.stdout.reconfigure(line_buffering=True)
    interp = Interpreter(argv=sys.argv[2:])
    try:
        interp.run_file(sys.argv[1])
    except TernError as e:  # errors in imported modules name their own file
        from .diagnostics import explain, read_source
        from .stdlib import ON_ERROR
        path = e.file or sys.argv[1]
        code = explain(e, read_source(path) if e.file else src, path)
        if ON_ERROR:  # on_error(f): f(message), then exit (an error inside it is reported too)
            f = ON_ERROR.pop()
            try:
                interp.call(f, [e.msg], e.pos)
            except TernError as e2:
                path2 = e2.file or sys.argv[1]
                print("(in the on_error handler)", file=sys.stderr)
                explain(e2, read_source(path2) if e2.file else src, path2)
            sys.stdout.flush()
        sys.exit(code)


if __name__ == "__main__":
    main()
