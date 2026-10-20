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
    try:
        Interpreter(argv=sys.argv[2:]).run_file(sys.argv[1])
    except TernError as e:  # errors in imported modules name their own file
        from .diagnostics import explain, read_source
        path = e.file or sys.argv[1]
        sys.exit(explain(e, read_source(path) if e.file else src, path))


if __name__ == "__main__":
    main()
