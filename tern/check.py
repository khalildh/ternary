"""Parse and type-check tern files with the compiler's checker, without building or running.

    uv run python -m tern.check prog.tern            # human-readable: source line, caret, hint
    uv run python -m tern.check prog.tern --json     # [{"file", "line", "col", "message", "hint", "severity"}]
    uv run python -m tern.check a.tern b.tern -      # several files; '-' reads stdin

Exit status: 0 if no file has an error (warnings allowed), 1 otherwise. A program that passes
the check is well-typed for the compiler; runtime errors (index out of range, division by zero,
an `unknown` condition) are not detected. The checker stops at the first error in a file.
"""

import argparse
import json
import sys
from pathlib import Path

from .diagnostics import Diagnostic, check_source, read_source, render


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help=".tern files ('-' for stdin)")
    p.add_argument("--json", action="store_true", help="print a JSON list of diagnostics")
    p.add_argument("--no-warnings", action="store_true", help="report errors only")
    args = p.parse_args(argv)

    results, failed = [], False
    for name in args.files:
        try:
            src = sys.stdin.read() if name == "-" else Path(name).read_text()
        except OSError as e:
            results.append((name, "", [Diagnostic(None, None, str(e))]))
            failed = True
            continue
        diags = [d for d in check_source(src, None if name == "-" else name) if not (args.no_warnings and d.severity == "warning")]
        failed |= any(d.severity == "error" for d in diags)
        results.append((name, src, diags))

    if args.json:
        out = []
        for name, _, diags in results:
            for d in diags:
                out.append({**d.to_json(), "file": d.file or name})
        print(json.dumps(out, indent=2))
    else:
        for name, src, diags in results:
            for d in diags:
                print(render(d, read_source(d.file), d.file) if d.file else render(d, src, name))
            if not any(d.severity == "error" for d in diags):
                print(f"{name}: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
