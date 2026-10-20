"""Moved to lens/patching.py (docs/organization.md, step 9). `import chat.patching` gets the lens module itself, and
`python -m chat.patching` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.patching", run_name="__main__", alter_sys=True)
else:
    from lens import patching
    sys.modules[__name__] = patching
