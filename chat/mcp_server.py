"""Moved to lens/mcp_server.py (docs/organization.md, step 9). `import chat.mcp_server` gets the lens module itself, and
`python -m chat.mcp_server` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.mcp_server", run_name="__main__", alter_sys=True)
else:
    from lens import mcp_server
    sys.modules[__name__] = mcp_server
