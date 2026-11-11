"""The e-means grid of docs/htm.md ("e-means"): the current spatial pooler, a sweep of its constants, and
the e-means variants, each with a temporal memory of the same synapse kind, on htm/run.py's benchmark.

    uv run python scripts/research_htm_emeans/grid.py                 # the grid, seeds 0-4 -> runs/htm/emeans.json
    uv run python scripts/research_htm_emeans/grid.py more 5 6 ... 14 # the finalists, more seeds -> emeans_more.json
"""

import sys

from htm import run


def grid():
    D = []
    for m in ("float", "int", "ternary"):
        b = f"htm-{m}-{m}"
        D += [b, b + "/learn=emeans", b + "/learn=emeans,n_hint=2000", b + "/learn=emeans,batch=auto",
              b + "/boost=0.05", b + "/learn=emeans,boost=0.05"]
        if m == "float":
            D += [b + "/inc=0.1,dec=0.02", b + "/inc=0.025,dec=0.005", b + "/inc=0.05,dec=0.025",
                  b + "/inc=0.05,dec=0.05", b + "/learn=emeans,batch=auto,anneal=true"]
        else:
            D += [b + "/tau=5", b + "/tau=20", b + "/dec=2", b + "/dec=5"]
    return D


def finalists():
    D = []
    for m in ("float", "int", "ternary"):
        b = f"htm-{m}-{m}"
        D += [b, b + "/learn=emeans,batch=auto"]
    return D + ["htm-int-int/tau=20", "htm-int-int/learn=emeans,batch=64"]


if __name__ == "__main__":
    argv = sys.argv[1:]
    more = bool(argv) and argv[0] == "more"
    seeds = argv[1:] if more else argv
    dets, tag = (finalists(), "emeans_more") if more else (grid(), "emeans")
    sys.argv = ["htm.run", "--detectors", *dets, "--seeds", *(seeds or ["0", "1", "2", "3", "4"]), "--tag", tag]
    run.main()
