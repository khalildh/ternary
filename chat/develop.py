"""Moved to lens/develop.py (docs/organization.md, step 9). `import chat.develop` gets the lens module itself, and
`python -m chat.develop` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.develop", run_name="__main__", alter_sys=True)
else:
    from lens import develop
    sys.modules[__name__] = develop
