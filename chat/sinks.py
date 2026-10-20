"""Moved to lens/sinks.py (docs/organization.md, step 9). `import chat.sinks` gets the lens module itself, and
`python -m chat.sinks` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.sinks", run_name="__main__", alter_sys=True)
else:
    from lens import sinks
    sys.modules[__name__] = sinks
