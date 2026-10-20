"""Moved to lens/tuned_lens.py (docs/organization.md, step 9). `import chat.tuned_lens` gets the lens module itself, and
`python -m chat.tuned_lens` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.tuned_lens", run_name="__main__", alter_sys=True)
else:
    from lens import tuned_lens
    sys.modules[__name__] = tuned_lens
