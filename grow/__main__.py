"""uv run python -m grow SRC_STEP OUT_STEP [--layers N] [--where interleave|append|prepend | --plan 0,n,1,...]
                                      [--init copy|shuffle] [--ffn F2] [--dmodel D2 [--heads H2]] [--opt keep|reset]
                                      [--seed S] [--check K] [--new-window copy|W]

SRC_STEP: RUN/step_NNNNN (or resume_NNNNN) of examples/hybrid_int_train.tern; OUT_STEP: NEWRUN/step_NNNNN
(NEWRUN/cfg.npy gets the grown shape; NEWRUN/tokenizer.json and sched.npy are copied from RUN). --check K: K random
windows of --check-len tokens through the reference forward of both (tern/intref_hybrid.py), logits compared bit for
bit.
docs/grow.md."""

import argparse
import time

import numpy as np

from . import core


def check(src, out, k, T, seed=0, log=print):
    """Logits of SRC and OUT on k random windows of T tokens: equal integers (raises otherwise)."""
    cfg = core.load_cfg(src)
    tok = np.random.default_rng(seed).integers(0, cfg.V, (k, T))
    t0 = time.perf_counter()
    a, ga = core.scores(src, tok)
    t1 = time.perf_counter()
    b, gb = core.scores(out, tok)
    t2 = time.perf_counter()
    if a.shape != b.shape or not np.array_equal(a, b):
        raise SystemExit(f"check FAILED: {int((a != b).sum())} of {a.size} logits differ")
    if (ga is None) != (gb is None) or (ga is not None and not np.array_equal(ga, gb)):
        raise SystemExit("check FAILED: the two-level head's group scores differ")
    log(f"check: {k} x {T} tokens, {a.size} logits equal bit for bit (source {t1 - t0:.1f} s, grown {t2 - t1:.1f} s)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m grow", description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, help="the grown model's layer count (<= 31)")
    ap.add_argument("--where", default="interleave", choices=["interleave", "append", "prepend"])
    ap.add_argument("--plan", help="the layers explicitly: source indices in order and n (new, from the source layer "
                                   "before) or nK (new, from source layer K), e.g. 0,n,1,n,2,n")
    ap.add_argument("--init", default="copy", choices=["copy", "shuffle"],
                    help="new layers' input side: a copy of the source layer, or each row shuffled")
    ap.add_argument("--ffn", type=int, help="code units per half F2 (>= F, <= 90)")
    ap.add_argument("--dmodel", type=int, help="the residual width D2 (>= D, a multiple of the head size, <= 1024)")
    ap.add_argument("--heads", type=int, help="the head count at --dmodel (D2 / head size: the head size is kept)")
    ap.add_argument("--opt", default="keep", choices=["keep", "reset"], help="the source tensors' optimizer state")
    ap.add_argument("--new-window", default="copy",
                    help="local / global attention: new layers' windows, copy (their source layer's, the default) or "
                         "W for every head (0: global)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", type=int, default=0, metavar="K")
    ap.add_argument("--check-len", type=int, default=32)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    core.grow(a.src, a.out, a.layers, a.where, a.plan, a.init, a.ffn, a.opt, a.seed, a.force, dmodel=a.dmodel,
              heads=a.heads, new_window=a.new_window)
    print(f"written in {time.perf_counter() - t0:.1f} s")
    if a.check:
        check(a.src, a.out, a.check, a.check_len, a.seed)


if __name__ == "__main__":
    main()
