"""Moved to lens/dictionaries.py (docs/organization.md, step 9). `import chat.dictionaries` gets the lens module itself, and
`python -m chat.dictionaries` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.dictionaries", run_name="__main__", alter_sys=True)
else:
    from lens import dictionaries
    sys.modules[__name__] = dictionaries
