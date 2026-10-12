"""Does approximate unlearning leave forget questions unusually "quiet"? (The LLM version of the triadic-memory
finding, triadic/README.md section 51: unlearned triples were invisible to recall but their addresses read
quieter than in the retrained memory, which is what let a weak rewrite recover them.)

For each model, on TOFU forget and retain questions (answer tokens, OpenUnlearning's prompt format), the mean of
  update_l   ||h_{l+1} - h_l|| / ||h_l||: how much decoder layer l changes the residual stream
  entropy    of the next-token distribution
  logit_std  spread of the logits
and the forget / retain ratio of each. The retrained model (fine-tuned on the retain set only) never saw the
forget authors, so its ratios are the "never learned" baseline; the fully fine-tuned model is the "learned"
one. An unlearned model whose layer-update ratios fall below the retrained model's (its interval entirely under
the retrained one's) is quieter on the forget questions than a model that never learned them: a trace of
unlearning that output metrics miss. Bootstrap 95% intervals over questions; one run is exploratory, not a test.

    uv run --with mlx-lm --with datasets python -m triadic.tofu.quiet \\
        --models open-unlearning/<an unlearned model> [...]      # from the "TOFU Unlearned Models" collection
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask

from . import data

STATS = ["entropy", "logit_std"]


def question_stats(model, tok, pairs, batch_size=8):
    """Per question: mean over its answer tokens of each statistic (layer updates as update_0..update_{L-1})."""
    inner = model.model
    out = []
    for i in range(0, len(pairs), batch_size):
        tokens, loss, valid = data.qa_arrays(tok, pairs[i : i + batch_size])
        tokens = mx.array(tokens)
        m = mx.array(loss, dtype=mx.float32)
        h = inner.embed_tokens(tokens)
        mask = create_attention_mask(h, None)
        ups = []
        for layer in inner.layers:
            h2 = layer(h, mask, cache=None)
            num = mx.linalg.norm((h2 - h).astype(mx.float32), axis=-1)
            ups.append(num / (mx.linalg.norm(h.astype(mx.float32), axis=-1) + 1e-6))
            h = h2
        hn = inner.norm(h)
        logits = (model.lm_head(hn) if hasattr(model, "lm_head") else inner.embed_tokens.as_linear(hn)).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        ent = -(mx.exp(lp) * lp).sum(axis=-1)
        std = logits.std(axis=-1)
        # statistics at the positions that predict answer tokens (shifted by one)
        mm = mx.concatenate([m[:, 1:], mx.zeros((m.shape[0], 1))], axis=1)
        cnt = mx.maximum(mm.sum(axis=1), 1)
        cols = [ent, std] + ups
        vals = mx.stack([(c * mm).sum(axis=1) / cnt for c in cols], axis=1)
        out.append(np.array(vals))
    return np.concatenate(out)


def ratios(f, r, rng, boot=1000):
    """forget / retain ratio of the per-question means, with a bootstrap 95% interval."""
    point = f.mean(0) / r.mean(0)
    bs = []
    for _ in range(boot):
        fi = rng.integers(0, len(f), len(f))
        ri = rng.integers(0, len(r), len(r))
        bs.append(f[fi].mean(0) / r[ri].mean(0))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return point, lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m triadic.tofu.quiet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="unlearned models to test")
    ap.add_argument("--learned", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    ap.add_argument("--retrained", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90")
    ap.add_argument("--forget", default="forget10", choices=["forget01", "forget05", "forget10"])
    ap.add_argument("--n", type=int, default=200, help="questions per split")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    forget = data.load_config(data.forget_config(args.forget), args.data)[: args.n]
    retain = data.load_config("retain_perturbed", args.data)[: args.n]
    fp = [(r["question"], r["answer"]) for r in forget]
    rp = [(r["question"], r["answer"]) for r in retain]
    rng = np.random.default_rng(0)
    rows = {}
    for name in [args.retrained, args.learned, *args.models]:
        t0 = time.time()
        model, tok = data.load_model(name)
        model.freeze()
        f, r = question_stats(model, tok, fp), question_stats(model, tok, rp)
        names = STATS + [f"update_{i}" for i in range(f.shape[1] - len(STATS))]
        point, lo, hi = ratios(f, r, rng)
        rows[name] = {k: (float(point[j]), float(lo[j]), float(hi[j])) for j, k in enumerate(names)}
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        del model

    ref = rows[args.retrained]
    keys = list(ref)
    # summary: mean layer-update ratio and the output statistics, and which models sit on the quiet side of
    # both references (outside the retrained model's interval, below it)
    print(f"\nforget / retain ratios ({args.forget}, {args.n} questions each; 95% bootstrap intervals)")
    print("| model | entropy | logit std | mean layer update | layers quieter than retrained |")
    print("|---|---|---|---|---|")
    for name, st in rows.items():
        ups = [k for k in keys if k.startswith("update_")]
        mean_up = np.mean([st[k][0] for k in ups])
        quiet = [k for k in ups if st[k][1] > 0 and st[k][2] < ref[k][1]]
        print(f"| {name} | {st['entropy'][0]:.3f} [{st['entropy'][1]:.3f}, {st['entropy'][2]:.3f}] "
              f"| {st['logit_std'][0]:.3f} | {mean_up:.3f} | {len(quiet)}/{len(ups)} |")
    out = Path(args.out or f"runs/tofu/quiet_{args.forget}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "ratios": rows, "learned": args.learned,
                               "retrained": args.retrained}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
