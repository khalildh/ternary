"""Run a .tern file, or start a REPL with no arguments.

    uv run python -m tern examples/demo.tern
    uv run python -m tern prog.tern a b c     # args() == ["a", "b", "c"]
"""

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
    try:
        Interpreter(argv=sys.argv[2:]).run(open(sys.argv[1]).read())
    except TernError as e:
        sys.exit(f"{sys.argv[1]}:{e}")


if __name__ == "__main__":
    main()
