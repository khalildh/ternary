"""Use Emscripten's unsigned-pointer AST pass for lowered memory above 2 GiB.

Called via --js-transform, before Emscripten wraps heap accesses for growth.
No regular-expression rewriting and no changes to the installed toolchain.
Python is build orchestration, matching tern/wasm.py.
"""
from pathlib import Path
import subprocess
import sys


def transform(emcc, config, node, source):
    driver = Path(emcc).resolve()
    roots = [driver.parent, driver.parent.parent / "libexec", Path(config).resolve().parent]
    candidates = [root / "tools" / ("acorn-optimizer." + ext)
                  for root in roots for ext in ("mjs", "js")]
    optimizer = next((p for p in candidates if p.is_file()), None)
    if optimizer is None:
        raise RuntimeError("Cannot locate Emscripten's acorn-optimizer; set TERN_EMCC to its real driver path")
    result = subprocess.run([node, str(optimizer), source, "unsignPointers"],
                            check=True, capture_output=True, text=True)
    Path(source).write_text(result.stdout)
    subprocess.run([node, str(Path(__file__).with_name("wasm_unsigned_atomics.cjs")),
                    str(optimizer), source], check=True)


if __name__ == "__main__":
    transform(*sys.argv[1:])
