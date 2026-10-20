"""Moved to lens/neurons.py (docs/organization.md, step 9). `import chat.neurons` gets the lens module itself, and
`python -m chat.neurons` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.neurons", run_name="__main__", alter_sys=True)
else:
    from lens import neurons
    sys.modules[__name__] = neurons
