"""Run a program the way `tern.tune` chose (prog.tune.json): docs/adapt.md.

    uv run python -m tern.run prog.tern [-- program args]

Replays the recorded choice (engine, rewrite pass, auto-loop backend) without measuring. Without a record, or when
the program changed since it was made, it says so on stderr and runs the interpreter (the reference semantics);
a native choice on a machine that can't build native code also falls back to the interpreter.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .rules import native_available
from .tune import ROOT, Config, chosen


def main():
    argv = sys.argv[1:]
    prog_args = argv[argv.index("--") + 1:] if "--" in argv else []
    rest = argv[:argv.index("--")] if "--" in argv else argv
    if len(rest) != 1:
        sys.exit("usage: python -m tern.run prog.tern [-- program args]")
    path = Path(rest[0])
    cfg, why = chosen(path)
    if cfg is None:
        print(f"tern.run: {why}; running the interpreter", file=sys.stderr)
        cfg = Config("interp")
    elif cfg.engine == "native" and not native_available():
        print("tern.run: the choice is native code, which this machine can't build; running the interpreter",
              file=sys.stderr)
        cfg = Config("interp", cfg.backend)
    env = {**os.environ, **cfg.env()}
    if cfg.engine == "interp":
        code = subprocess.run([sys.executable, "-m", "tern", str(path), *prog_args], env=env).returncode
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "prog"
            b = subprocess.run([sys.executable, "-c", "import sys; from tern.compiler import build; "
                                "build(open(sys.argv[1]).read(), sys.argv[2], sys.argv[1])", str(path), str(exe)],
                               env=env, cwd=ROOT)
            if b.returncode != 0:
                sys.exit(b.returncode)
            code = subprocess.run([str(exe), *prog_args], env=env).returncode
    sys.exit(code)


if __name__ == "__main__":
    main()
