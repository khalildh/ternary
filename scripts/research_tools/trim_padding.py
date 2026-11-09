"""Write a padding.npy without the toolset's token ids into a step dir and its run dir (keeping the original as
padding.orig.npy): a tool placed on padding ids must not be masked at the readout.   trim_padding.py STEP"""
import json
import os
import sys
from pathlib import Path

import numpy as np

step = Path(sys.argv[1])
m = json.loads((step / "tools.json").read_text())
blocks = set()
for t in m["tools"]:
    blocks.update(range(t["lo"], t["lo"] + t["S"]))
for d in (step, step.parent):
    p = d / "padding.npy"
    if not p.exists():
        continue
    old = np.load(p)
    new = np.array([x for x in old.tolist() if x not in blocks], dtype=old.dtype)
    if len(new) == len(old):
        print(d, "padding already clear of the tool blocks", len(old))
        continue
    if not (d / "padding.orig.npy").exists():
        if p.is_symlink():
            os.symlink(os.readlink(p), d / "padding.orig.npy")
        else:
            os.rename(p, d / "padding.orig.npy")
    if p.exists() or p.is_symlink():
        p.unlink()
    np.save(p, new)
    print(d, "padding", len(old), "->", len(new), "removed", sorted(set(old.tolist()) - set(new.tolist()))[:3], "..")
assert sorted(np.load(step / "padding.npy").tolist()) == sorted(m["padding"]), "tools.json padding differs"
