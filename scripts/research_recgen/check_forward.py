"""Check common.Ckpt.forward against lens/patching.py's HybridRef (the served model's reference forward), bit for bit
on the codes, and time it. One-off (loads the full model once: ~3 GB)."""

import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as K  # noqa: E402

w = K.windows(8, seed=123)
ck = K.Ckpt(K.FINAL, 11)
t0 = time.time()
out = ck.forward(w, [2, 6, 10], want_heads=True)
dt = time.time() - t0
print(f"forward 8x{K.WLEN}: {dt:.2f}s ({dt / w.size * 1e3:.2f} ms/token), rss {K.rss_gb():.2f} GB")
if "--ref" in sys.argv:
    from tern import intref_hybrid_decode as HD
    from lens.patching import HybridRef
    cfg, par = HD.load_params(str(K.RUN / f"step_{K.FINAL}"))
    ref = HybridRef(cfg, par)
    del par
    _, rec = ref.forward(w, want=[K.WLEN - 1], keep=("2.hidden", "6.hidden", "10.hidden", "6.heads"))
    for l in (2, 6, 10):
        c8 = rec[f"{l}.hidden"].reshape(-1, 2 * cfg.F)
        print(l, "c8 equal:", np.array_equal(out[l]["c8"], c8))
    print("heads O equal at L6:", np.array_equal(rec["6.heads"].reshape(-1, cfg.D), out[6]["O"]))
    print("rss", K.rss_gb())
