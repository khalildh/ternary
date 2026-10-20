"""Moved to lens/nla.py (docs/organization.md, step 9). `import chat.nla` gets the lens module itself, and
`python -m chat.nla` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.nla", run_name="__main__", alter_sys=True)
else:
    from lens import nla
    sys.modules[__name__] = nla
