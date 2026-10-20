"""Moved to lens/nla_train.py (docs/organization.md, step 9). `import chat.nla_train` gets the lens module itself, and
`python -m chat.nla_train` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.nla_train", run_name="__main__", alter_sys=True)
else:
    from lens import nla_train
    sys.modules[__name__] = nla_train
