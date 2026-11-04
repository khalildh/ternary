"""The merge: an integer hybrid checkpoint (RUN/step_NNNNN of examples/hybrid_int_train.tern) plus compiled tools' nets
(the filesystem by default; `--tools calc,fs` adds the calculator, docs/tfs_tools.md), as one checkpoint (docs/tfs.md
"The merged model"). With several tools the vocabulary grows by every tool's block (the filesystem's last), the masks
and readout compose (tfs/tools.py), and STEP/tools.json lists them.

1. The vocabulary grows by the S = 106 special tokens (tfs/ref.py's layout, ids V0 .. V0 + S - 1): E gets S new rows,
   each a random old row with its entries shuffled and its scale (grow/core.py regrid's "copy"; momentum 0, r2 the
   mean), cfg V = V0 + S, and the run's tokenizer.json gets the tokens as special tokens. Nothing else reads V, so on
   every input of old tokens the logits of the old tokens are the source's, integer for integer (`check`).
2. The net (examples/wire/fs_net.tern for V0) is exported into STEP/tfs/. The merged model's logits at a position are

       sat(base + B * readout @ [code, nb * (1 - fire)], 32)          (tfs/model.py)

   so where the net is silent (code = 0, fire = 0) every token the model may write has the base logit and the reserved
   response tokens are B * nb lower (they are written only when forced); where it fires the forced token leads every
   other by at least 2B - the base logits' range.

The net keeps its own residual stream (its wires): a block of layers beside the hybrid's, read by the head only.

    uv run python -m tfs.merge SRC_STEP OUT_RUN/step_NNNNN [--tools calc,fs] [--check 3]
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from grow import core as G
from tern import intref_hybrid as H

from . import net as N
from . import ref
from . import tools as TL

I64 = np.int64


def extend_tokenizer(src_json, out_json, v0, tokens=None):
    """tokenizer.json with the special tokens (default: the filesystem's) at ids v0 .. (placeholders first if it is
    smaller than V0)."""
    from tokenizers import AddedToken, Tokenizer
    tk = Tokenizer.from_file(str(src_json))
    n = tk.get_vocab_size()
    if n > v0:
        raise ValueError(f"tokenizer has {n} tokens, the model {v0}")
    if n < v0:
        tk.add_special_tokens([AddedToken(f"<|tfs_pad_{i}|>", special=True) for i in range(v0 - n)])
    tokens = tokens if tokens is not None else ref.Layout(v0).tokens()
    tk.add_special_tokens([AddedToken(s, special=True) for s in tokens])
    for i, s in enumerate(tokens):
        assert tk.token_to_id(s) == v0 + i, (s, tk.token_to_id(s))
    tk.save(str(out_json))


def merge(src, out, seed=0, force=False, log=print, tools=("fs",), configs=None):
    """tools: the kinds (tfs/tools.py KINDS); configs: {kind: keyword arguments} (e.g. calc digits / minus)."""
    src, out = str(src), str(out)
    cfg = G.load_cfg(src)
    if cfg.NG:
        raise ValueError("a two-level head (cfg NG): the new tokens would need groups (not supported)")
    if os.path.exists(out) and os.listdir(out) and not force:
        raise FileExistsError(f"{out} exists (--force replaces it)")
    have, hv0 = TL.entries(src)          # a merged step: its tools keep their ids, the new ones come after
    cur = cfg.V
    v0 = hv0 if have else cur
    ts = TL.Toolset.plan(v0, list(tools), configs, have)
    if ts.V == cur:
        raise ValueError(f"{src} already has the tools {[e['kind'] for e in have]}")
    run = os.path.dirname(os.path.abspath(out))
    shutil.copytree(src, out, dirs_exist_ok=True)
    cfg2 = H.Cfg(ts.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, cfg.B, cfg.T, cfg.CQ, cfg.DI, cfg.D0, cfg.NG)
    v2 = G.grown_cfg_vec(src, cfg2)
    np.save(os.path.join(run, "cfg.npy"), v2)
    if os.path.exists(os.path.join(out, "cfg.npy")):
        np.save(os.path.join(out, "cfg.npy"), v2)
    for f in G.RUN_FILES + ("window.npy",):
        p = G.run_file(src, f)
        if p is not None and f != "tokenizer.json":
            shutil.copyfile(p, os.path.join(run, f))
    tj = G.run_file(src, "tokenizer.json")
    if tj is not None:
        extend_tokenizer(tj, os.path.join(run, "tokenizer.json"), cur, ts.tokens()[cur - v0:])
        if os.path.exists(os.path.join(out, "tokenizer.json")):
            os.remove(os.path.join(out, "tokenizer.json"))
    o = G.has_opt(src)
    rng = np.random.default_rng(seed)
    E = G.read(src, "E", False, o)
    E2 = G.regrid(E, np.arange(cur), ts.V, cfg.D, "zero", [(np.arange(cur, ts.V), np.arange(v0), "copy")], rng)
    if not o:
        E2 = G.Ten(E2.P, E2.e)
    G.write(out, "E", E2)
    if o and G.has_etrit(src):
        acc, tst, r2 = G.read_etrit(src)
        G.write_etrit(out, np.concatenate([acc, np.zeros((ts.V - cur, acc.shape[1]), np.int8)]), tst, r2)
    infos = []
    ts.export(Path(out), log=infos.append)
    names = ", ".join(f"{t.S} {t.kind}" for t in ts.blocks())
    log(f"merged {src} (V {cur}) -> {out} (V {ts.V}: base {v0} + {names} tokens); {'; '.join(infos)}")
    return cfg2


def check(src, out, k=3, T=24, seed=1):
    """K random windows of old tokens through the training forward of both: the old tokens' logits, bit for bit."""
    v0 = G.load_cfg(src).V
    tok = np.random.default_rng(seed).integers(0, v0, (k, T))
    a, b = G.logits(src, tok), G.logits(out, tok)
    assert np.array_equal(a, b[:, :v0]), "the merged model's logits differ from the source's"
    return int(np.abs(a).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tools", default="fs", help="comma-separated tool kinds (fs, calc)")
    ap.add_argument("--calc-digits", default=None, help="ten token ids for the calculator's digits (default: its own)")
    ap.add_argument("--calc-minus", type=int, default=None)
    ap.add_argument("--check", type=int, default=0, help="K random windows compared bit for bit")
    a = ap.parse_args()
    cc = {}
    if a.calc_digits:
        cc["digits"] = [int(x) for x in a.calc_digits.split(",")]
    if a.calc_minus is not None:
        cc["minus"] = a.calc_minus
    merge(a.src, a.out, a.seed, a.force, tools=a.tools.split(","), configs={"calc": cc})
    if a.check:
        mx = check(a.src, a.out, a.check)
        print(f"check: {a.check} windows, logits of the old tokens equal (max |logit| {mx}, B = {N.B})")


if __name__ == "__main__":
    main()
