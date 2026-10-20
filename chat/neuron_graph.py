"""Moved to lens/neuron_graph.py (docs/organization.md, step 9). `import chat.neuron_graph` gets the lens module itself, and
`python -m chat.neuron_graph` runs it, until the open branches and commands that use this path have moved."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("lens.neuron_graph", run_name="__main__", alter_sys=True)
else:
    from lens import neuron_graph
    sys.modules[__name__] = neuron_graph
