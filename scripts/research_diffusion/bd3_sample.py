"""Generate from a mixed (AR + block diffusion) checkpoint in both modes and score the samples with a judge model.

The model is a checkpoint of examples/hybrid_int_train.tern (mixed=), run by the integer spec tern/intref_hybrid.py:
- AR: one token per forward (causal mask), sampled at temperature `temp`.
- block diffusion: blocks of `block` tokens after the prompt, each filled in `steps` parallel steps. A step is one
  forward of BD3-LM's doubled window (Cfg.with_mask("bd3")): the clean copy holds the prompt and the finished blocks
  (ordinary causal), the noisy copy holds the current block with MASK at its unfilled positions; the step samples
  every masked position and keeps the most confident block / steps of them. A block's context is exactly the clean
  prefix, as at inference with a KV cache.
The judge (another checkpoint, e.g. an AR-only twin) scores each continuation by its AR loss per token given the prompt
(lower: more plausible to it). Sampling uses float softmax over the integer logits (Q16): an evaluation harness, not
the decoder (examples/hybrid_int_gen.tern has no diffusion sampler yet).

Python, not tern: it drives the numpy reference model (the spec), which has the bd3 mask; the tern decoder does not.

    uv run python scripts/research_diffusion/bd3_sample.py MODEL_STEP_DIR --judge AR_STEP_DIR --data DIR/valid.bin
"""

import argparse
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_hybrid_decode as HD  # noqa: E402

I64 = np.int64


def logits(cfg, par, tok, mask="causal", block=1):
    """The Q16 logits (rows, V) as floats of one window tok under the mask."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(tok), cfg.CQ, cfg.DI, cfg.D0).with_mask(mask, block)
    tr = IH.Trainer(c, par)
    f = tr.forward(np.asarray(tok, I64), np.full(len(tok), IH.IGNORE, I64))
    return f["logits"].astype(np.float64) / 65536.0


def softmax(lg, temp):
    z = lg / temp
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def gen_ar(cfg, par, prompt, n, rng, temp, vmax):
    tok = list(prompt)
    for _ in range(n):
        p = softmax(logits(cfg, par, tok)[-1, :vmax], temp)
        tok.append(int(rng.choice(vmax, p=p)))
    return tok[len(prompt):], n


def gen_bd3(cfg, par, prompt, n, rng, temp, vmax, block, steps, mask_id):
    """Blocks of `block` (aligned to multiples of it from position 0: a prompt that ends inside a block fills the rest
    of that block first). Returns the continuation and the number of forwards."""
    tok = list(prompt)
    end = len(prompt) + n
    fw = 0
    while len(tok) < end:
        g0 = (len(tok) // block) * block                   # the current block [g0, g0 + block)
        known = tok[g0:]                                   # (the prompt's tail inside it)
        cur = known + [mask_id] * (block - len(known))
        todo = [j for j in range(block) if cur[j] == mask_id and g0 + j < end]
        for s in range(steps):
            if not todo:
                break
            L = g0 + block
            clean = tok[:g0] + [mask_id] * block           # (a noisy block never reads its own clean copy)
            noisy = tok[:g0] + cur
            lg = logits(cfg, par, clean + noisy, "bd3", block)[L + g0:L + g0 + block, :vmax]
            fw += 1
            p = softmax(lg, temp)
            draw = [int(rng.choice(vmax, p=p[j])) for j in range(block)]
            conf = {j: p[j, draw[j]] for j in todo}
            k = -(-len(todo) // (steps - s))                # ceil: what is left over the steps left
            for j in sorted(todo, key=lambda j: -conf[j])[:k]:
                cur[j] = draw[j]
            todo = [j for j in todo if cur[j] == mask_id]
        tok = tok[:g0] + cur[:min(block, end - g0)]       # (every position below `end` is filled)
    return tok[len(prompt):end], fw


def judge_nll(cfg, par, prompt, cont):
    """The judge's AR loss per token (nats) of cont given prompt."""
    tok = list(prompt) + list(cont)
    lg = logits(cfg, par, tok[:-1])[len(prompt) - 1:]
    lp = lg - lg.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    return float(-np.mean([lp[i, t] for i, t in enumerate(cont)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--data", required=True, help="a token file (uint16) for the prompts")
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--plen", type=int, default=16)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--steps", default="1,2,4,16")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--mask-id", type=int, default=7)
    ap.add_argument("--vmax", type=int, default=0, help="sample below this id (0: the vocabulary; excludes MASK)")
    ap.add_argument("--chars", default="", help="decode ids as characters of this alphabet (the byte corpus)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, par = HD.load_params(a.model)
    jcfg, jpar = HD.load_params(a.judge)
    vmax = a.vmax or cfg.V
    data = np.fromfile(a.data, np.uint16).astype(I64)
    rng = np.random.default_rng(a.seed)
    starts = rng.integers(0, len(data) - a.plen - a.n, a.prompts)
    text = (lambda ids: "".join(a.chars[i] if i < len(a.chars) else "_" for i in ids)) if a.chars else str
    modes = [("ar", None)] + [(f"bd3 {s} steps/block", int(s)) for s in a.steps.split(",")]
    for name, st in modes:
        nll, fws, secs = [], 0, 0.0
        print(f"--- {name}")
        for i, s0 in enumerate(starts):
            prompt = list(data[s0:s0 + a.plen])
            r = np.random.default_rng(a.seed * 1000 + i)
            t0 = time.time()
            if st is None:
                cont, fw = gen_ar(cfg, par, prompt, a.n, r, a.temp, vmax)
            else:
                cont, fw = gen_bd3(cfg, par, prompt, a.n, r, a.temp, vmax, a.block, st, a.mask_id)
            secs += time.time() - t0
            fws += fw
            nll.append(judge_nll(jcfg, jpar, prompt, cont))
            if i < 3:
                print(repr(text(prompt)), "->", repr(text(cont)))
        print(f"{name}: judge loss {np.mean(nll):.3f} nats/token (+- {np.std(nll) / np.sqrt(len(nll)):.3f}), "
              f"{fws / (a.prompts * a.n):.3f} forwards per token, {secs:.1f}s")


if __name__ == "__main__":
    main()
