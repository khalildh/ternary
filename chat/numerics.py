"""Moved to lens/numerics.py (docs/organization.md, step 9). `import chat.numerics` gets the lens module itself, and
`python -m chat.numerics` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.numerics", run_name="__main__", alter_sys=True)
else:
    from lens import numerics
    sys.modules[__name__] = numerics
