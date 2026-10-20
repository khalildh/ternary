"""Moved to lens/dla.py (docs/organization.md, step 9). `import chat.dla` gets the lens module itself, and
`python -m chat.dla` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.dla", run_name="__main__", alter_sys=True)
else:
    from lens import dla
    sys.modules[__name__] = dla
