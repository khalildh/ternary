"""Moved to lens/head_survey.py (docs/organization.md, step 9). `import chat.head_survey` gets the lens module itself, and
`python -m chat.head_survey` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.head_survey", run_name="__main__", alter_sys=True)
else:
    from lens import head_survey
    sys.modules[__name__] = head_survey
