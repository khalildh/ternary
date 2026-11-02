"""Screen every head: its OV zeroed (oh:L.H*0), the proxy's repeat bias and lp_B (proxy.py), one line per head.

    uv run python scripts/research_wsp/headscreen.py > runs/wsp/res/headscreen.jsonl
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edits as ED  # noqa: E402
import proxy as PX  # noqa: E402
import wsp  # noqa: E402

res = json.load(open(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))["results"]
convs = [r for r in res if len(r["turns"]) == 2]
tok = wsp.tokenizer()
M = wsp.Model()
base = {n: M.par[n].copy() for n in M.par if n.endswith(".o")}
only = sys.argv[1:] or None
for l in range(12):
    for h in range(8):
        name = f"{l}.h{h}"
        if only and name not in only:
            continue
        M.par.update(ED.apply(f"oh:{l}.{h}*0"))
        M.set_weights()
        s = PX.screen(M, tok, convs)
        s["head"] = name
        print(json.dumps(s), flush=True)
        M.par[f"{l}.o"] = base[f"{l}.o"].copy()
