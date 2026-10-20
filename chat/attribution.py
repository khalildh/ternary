"""Moved to lens/attribution.py (docs/organization.md, step 9). `import chat.attribution` gets the lens module itself, and
`python -m chat.attribution` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.attribution", run_name="__main__", alter_sys=True)
else:
    from lens import attribution
    sys.modules[__name__] = attribution
