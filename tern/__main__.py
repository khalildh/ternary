"""Run a .tern file, or start a REPL with no arguments.

    uv run python -m tern examples/demo.tern
    uv run python -m tern prog.tern a b c     # args() == ["a", "b", "c"]
"""

import atexit
import os
import sys
import threading
import time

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


STDOUT_FLUSH_S = 0.05  # tern/rt.c STDOUT_FLUSH_NS


def _on(name):
    return os.environ.get(name, "") not in ("", "0")


def stdout_print():
    """The interpreter's print for a run, with compiled programs' stdout policy (tern/rt.c, stdout_line): into a file
    or a pipe, a print flushes stdout when the last flush is STDOUT_FLUSH_S old, and a flusher thread writes the tail
    of a burst once a tick passes without a print, so progress lines show up as they are printed at block-buffered
    cost. A terminal is line-buffered already; TERN_LINE_BUFFERED=1 flushes at every newline, TERN_STDOUT_BUFFERED=1
    keeps Python's block buffering."""
    if _on("TERN_LINE_BUFFERED"):
        sys.stdout.reconfigure(line_buffering=True)
        return print
    if _on("TERN_STDOUT_BUFFERED") or sys.stdout.isatty():
        return print
    state = {"flushed": time.monotonic() - STDOUT_FLUSH_S, "prints": 0, "pending": False, "thread": None}
    stop = threading.Event()
    lock = threading.Lock()

    def flusher():
        seen = -1
        while not stop.wait(STDOUT_FLUSH_S):
            n = state["prints"]
            if n == seen and state["pending"]:  # quiet for a tick, with output waiting
                with lock:
                    state["pending"] = False
                    sys.stdout.flush()
                    state["flushed"] = time.monotonic()
            seen = n

    def done():  # before the interpreter shuts down (a daemon thread inside flush then would be fatal)
        stop.set()
        if state["thread"]:
            state["thread"].join()

    def out(line):
        print(line)
        state["prints"] += 1
        now = time.monotonic()
        if now - state["flushed"] >= STDOUT_FLUSH_S:
            with lock:
                state["flushed"] = now
                state["pending"] = False
                sys.stdout.flush()
        elif not state["pending"]:
            state["pending"] = True
            if state["thread"] is None:
                state["thread"] = threading.Thread(target=flusher, name="tern-stdout", daemon=True)
                state["thread"].start()
                atexit.register(done)

    return out


def main():
    if len(sys.argv) < 2:
        return repl()
    if sys.argv[1] == "test" and not os.path.isfile("test"):  # python -m tern test [paths]
        from .test import main as test_main
        sys.exit(test_main(sys.argv[2:]))
    src = open(sys.argv[1]).read()
    interp = Interpreter(out=stdout_print(), argv=sys.argv[2:])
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
