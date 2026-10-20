"""Moved to lens/weak.py (docs/organization.md, step 9). `import chat.weak` gets the lens module itself, and
`python -m chat.weak` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.weak", run_name="__main__", alter_sys=True)
else:
    from lens import weak
    sys.modules[__name__] = weak
