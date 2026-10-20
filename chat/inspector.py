"""Moved to lens/inspector.py (docs/organization.md, step 9). `import chat.inspector` gets the lens module itself, and
`python -m chat.inspector` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.inspector", run_name="__main__", alter_sys=True)
else:
    from lens import inspector
    sys.modules[__name__] = inspector
