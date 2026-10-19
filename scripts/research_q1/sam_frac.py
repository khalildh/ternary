"""Q1 (docs/research_q1_fine_accumulator.md): trit SAM with the trit update's accumulator at F fractional bits.

Trit SAM lives on the `sam` branch (sam/ref.py, Config(trits=True); docs/sam.md "Trit weights"), not on main.
Extract it, then point this script at it:

    git archive -o /tmp/sam.tar origin/sam sam && mkdir -p /tmp/samroot && tar -xf /tmp/sam.tar -C /tmp/samroot
    uv run --with scikit-learn python scripts/research_q1/sam_frac.py /tmp/samroot MODE SEED FRAC EPOCHS [WIDEN] [ETA]

FRAC 0 is the whole-level (2-trit) accumulator the published runs used; FRAC 5 the fine one. Only the
TrainState construction changes (tern/intref_update.py TrainState(..., frac=F)); everything else is sam/ref.py.
Prints one RESULT line: final / best test accuracy, total trit flips, the drives' cosines with backprop.
"""

import sys
import time

sam_root, mode, seed, frac, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
widen = int(sys.argv[6]) if len(sys.argv) > 6 else 1
eta = int(sys.argv[7]) if len(sys.argv) > 7 else 3000
sys.path.insert(0, sam_root)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo (tern/)

from sam import ref  # noqa: E402

from tern.intref_update import TrainState  # noqa: E402

ref.TrainState = lambda r, c, s: TrainState(r, c, s, frac=frac)
xtr, ytr, xte, yte = ref.digits()
cfg = ref.Config(mode=mode, widen=widen, seed=seed, trits=True, eta=eta)
t0 = time.time()
net, hist = ref.train(cfg, xtr, ytr, xte, yte, epochs, log=lambda s: None)
flips = sum(st.flips for st in net.st.values())
cos = net.bp_cosines(xte[:128], yte[:128])
print(f"RESULT mode={mode} seed={seed} frac={frac} widen={widen} eta={eta} epochs={epochs} test={hist[-1][2]:.4f} "
      f"best={max(h[2] for h in hist):.4f} loss={hist[-1][0]:.4f} flips={flips} cos={cos[0]:.2f},{cos[1]:.2f} "
      f"time={time.time() - t0:.0f}s", flush=True)
