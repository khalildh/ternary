"""Moved to lens/explain.py (docs/organization.md, step 9). `import chat.explain` gets the lens module itself, and
`python -m chat.explain` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.explain", run_name="__main__", alter_sys=True)
else:
    from lens import explain
    sys.modules[__name__] = explain
