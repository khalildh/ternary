"""Phase 0 harness: train one baseline on TinyStories and log the brief's metrics.

Logs val loss/perplexity, wall-clock (training only, eval excluded), tokens/s,
peak memory, bytes of training state per parameter, and for ternary runs the
per-layer trit flip rate and zero fraction between evals.

    uv run python -m phase0.train --run float-adamw
    uv run python -m phase0.train --run ternary-bitnet --bench 20
    uv run python -m phase0.train --run ternary-latentfree --head lf:384 --emb lf:384

--head tied|untied|lf:R and --emb table|lf:R pick the output head and the input embedding (phase0/model.py,
docs/byte_level.md "Porting the latent-free head to the model"); the log and the summary report their
parameter counts, and for an lf head the trits' zero fraction and how many moved since the start.
"""

import argparse
import json
import math
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten

from ternary import paths
from ternary.corpus import CORPUS, CORPUS_HELP, TokenStream, set_corpus, vocab_size

from . import optim
from .model import PRESETS, LFHead, ModelConfig, Transformer, lf_rank, loss_fn

RUNS = {
    "float-adamw": dict(ternary=False, optimizer="adamw", lr=6e-4, wd=0.1, schedule="cosine"),
    "float-adamw8": dict(ternary=False, optimizer="adamw8", lr=6e-4, wd=0.1, schedule="cosine"),
    "float-lion": dict(ternary=False, optimizer="lion", lr=1.5e-4, wd=0.5, schedule="cosine"),
    "ternary-bitnet": dict(ternary=True, optimizer="adamw", lr=1.5e-3, wd=0.1, schedule="bitnet"),
    # Phase 1. lr/wd apply to the float params (embeddings, norms, per-layer scales) via AdamW;
    # gamma/tau/beta/flip/reset configure LatentFree on the trits. Override with --set key=value.
    "ternary-latentfree": dict(ternary=True, latent_free=True, optimizer="latentfree", lr=1.5e-3, wd=0.1,
                               schedule="cosine", gamma=1e-2, tau=0.05, beta=0.99, flip="det", reset="zero",
                               acc_frac=-1),  # acc_frac -1: float32 accumulators; 0..5: quantized (optim.LatentFree)
}
RUNS_DIR = paths.RUNS  # (RUNS here is the table of run configurations above)


LF_KEYS = ("gamma", "tau", "beta", "flip", "reset", "acc_frac")


def latent_free_paths(model):
    """Parameter paths of the trits LatentFree steps: every latent_free module's `weight` (BitLinears, an lf
    head's codes, an lf embedding). Empty unless the model is latent-free or has an lf head / embedding.
    A model other than phase0's Transformer (triadic/train_memory.py's LM, fine-tuned by finetune_chat.py) has
    no trit_modules(): its latent_free modules are found by walking it."""
    if hasattr(model, "trit_modules"):
        mods = model.trit_modules()
    else:
        mods = {n: m for n, m in model.named_modules() if getattr(m, "ternary", None) and "weight" in m}
    return {f"{n}.weight" for n, m in mods.items() if m.ternary == "latent_free"}


def make_optimizer(spec, total, warmup, model):
    """AdamW (or the run's float optimizer) on the float parameters; where the model holds latent-free trits
    (a latent-free run, or an lf head / embedding on any run) LatentFree on those, with the run's gamma / tau /
    beta / flip / reset / acc_frac, else the "ternary-latentfree" defaults."""
    if spec["schedule"] == "bitnet":
        lr = optim.bitnet_lr(spec["lr"], total, warmup)
        wd = optim.bitnet_wd(spec["wd"], total)
    else:
        lr, wd = optim.cosine(spec["lr"], total, warmup), spec["wd"]
    cls = {"adamw": optim.AdamW, "adamw8": optim.AdamW8bit, "lion": optim.Lion, "latentfree": optim.AdamW}
    floats = cls[spec["optimizer"]](learning_rate=lr, weight_decay=wd)
    trit_paths = latent_free_paths(model)
    if not trit_paths:
        return floats
    lf = {k: spec.get(k, RUNS["ternary-latentfree"][k]) for k in LF_KEYS}
    trits = optim.LatentFree(gamma=optim.cosine(lf["gamma"], total, warmup), tau=lf["tau"], beta=lf["beta"],
                             flip=lf["flip"], reset=lf["reset"],
                             acc_frac=None if lf["acc_frac"] < 0 else lf["acc_frac"])
    return mlx_optim.MultiOptimizer([trits, floats], [lambda path, _: path in trit_paths])


def peak_memory_gb():
    return mx.get_peak_memory() / 1e9


def evaluate(model, val, args):
    losses = [
        loss_fn(model, x, y).item()
        for x, y in val.sequential(args.batch_size, args.seq_len, args.eval_tokens)
    ]
    return float(np.mean(losses))


class FlipTracker:
    """Fraction of trits that changed per BitLinear since the previous snapshot."""

    def __init__(self, model):
        self.model = model
        self.prev = self._codes()

    def _codes(self):
        codes = {k: c.astype(mx.int8) for k, c in self.model.trit_codes().items()}
        mx.eval(codes)
        return codes

    def update(self):
        cur = self._codes()
        sizes = {k: c.size for k, c in cur.items()}
        total = sum(sizes.values())
        flips = {k: mx.mean(cur[k] != self.prev[k]).item() for k in cur}
        zeros = {k: mx.mean(cur[k] == 0).item() for k in cur}
        self.prev = cur
        return dict(
            flip_rate=sum(flips[k] * sizes[k] for k in cur) / total,
            zero_frac=sum(zeros[k] * sizes[k] for k in cur) / total,
            flip_rate_per_layer=flips,
        )


class HeadTracker:
    """An lf head's trits: zero fraction and how many moved since the start (cheap: V x R int8 compares)."""

    def __init__(self, model):
        self.head = model.head if isinstance(getattr(model, "head", None), LFHead) else None
        if self.head is not None:
            self.start = self.head.codes.weight.astype(mx.int8)
            mx.eval(self.start)

    def stats(self):
        if self.head is None:
            return {}
        cur = self.head.codes.weight.astype(mx.int8)
        return dict(head_scale=self.head.codes.scale.item(), head_zeros=mx.mean(cur == 0).item(),
                    head_moved=mx.sum(cur != self.start).item())


def head_spec(value, kinds, flag):
    if value in kinds or lf_rank(value) is not None:
        return value
    raise argparse.ArgumentTypeError(f"{flag} {value!r}: {' | '.join(kinds)} | lf:R")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, choices=RUNS)
    p.add_argument("--preset", default="100m", choices=PRESETS)
    p.add_argument("--head", default="tied", type=lambda v: head_spec(v, ("tied", "untied"), "--head"),
                   help="output head: tied (the embedding table), untied (a float V x D Linear) or lf:R "
                        "(a float D x R Linear into a latent-free V x R trit code with one scale)")
    p.add_argument("--emb", default="table", type=lambda v: head_spec(v, ("table",), "--emb"),
                   help="input embedding: table (float V x D) or lf:R (latent-free V x R trits times R x D floats; "
                        "needs --head untied or lf:R)")
    p.add_argument("--tokens", type=float, default=50e6, help="training token budget")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--warmup", type=int, default=200, help="warmup steps")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-tokens", type=int, default=1 << 19)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--compute-dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", type=int, default=0, help="time N steps, print throughput, write nothing")
    p.add_argument("--name", help="run directory name (default: --run)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a run setting, e.g. --set tau=0.1 --set flip=soft")
    args = p.parse_args()
    set_corpus(args.corpus)

    spec = dict(RUNS[args.run])
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in spec:
            p.error(f"--set {key}: {args.run} has no setting {key!r} (has {', '.join(spec)})")
        spec[key] = type(spec[key])(value) if not isinstance(spec[key], bool) else value == "True"
    vocab = vocab_size()
    if args.head == "tied" and args.emb != "table":
        p.error(f"--emb {args.emb} needs --head untied or lf:R (a tied head is the embedding table)")
    cfg = ModelConfig(**PRESETS[args.preset], vocab_size=vocab, ternary=spec["ternary"],
                      latent_free=spec.get("latent_free", False), compute_dtype=args.compute_dtype,
                      head=args.head, emb=args.emb)

    mx.random.seed(args.seed)
    model = Transformer(cfg)
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_ternary = sum(w.size for w in model.ternary_weights().values())
    eh = model.embed_head_params()

    tokens_per_step = args.batch_size * args.seq_len
    total_steps = args.bench or math.ceil(args.tokens / tokens_per_step)
    opt = make_optimizer(spec, total_steps, min(args.warmup, total_steps // 10 or 1), model)
    opt.init(model.trainable_parameters())

    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        grads, grad_norm = mlx_optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, grad_norm

    param_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    rng = np.random.default_rng(args.seed)
    train = TokenStream("train")
    print(f"{args.run}: {n_params / 1e6:.1f}M params ({n_ternary / 1e6:.1f}M ternary), "
          f"{total_steps} steps x {tokens_per_step} tokens")
    print(f"embedding {eh['emb']}: {eh['emb_params'] / 1e6:.2f}M params ({eh['emb_trits'] / 1e6:.2f}M trits) | "
          f"head {eh['head']}: {eh['head_params'] / 1e6:.2f}M params ({eh['head_trits'] / 1e6:.2f}M trits)"
          + (" (tied: the embedding table)" if eh["head"] == "tied" else ""))

    if args.bench:
        for _ in range(3):  # compile + warm up
            mx.eval(train_step(*train.sample(rng, args.batch_size, args.seq_len)), state)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for _ in range(args.bench):
            mx.eval(train_step(*train.sample(rng, args.batch_size, args.seq_len)), state)
        dt = time.perf_counter() - t0
        tps = args.bench * tokens_per_step / dt
        print(f"{tps:,.0f} tokens/s, {dt / args.bench * 1e3:.0f} ms/step, peak {peak_memory_gb():.2f} GB, "
              f"opt state {optim.state_bytes(opt) / n_params:.2f} B/param")
        print(f"50M tokens would take {50e6 / tps / 3600:.2f} h")
        return

    out = RUNS_DIR / (args.name or args.run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), spec=spec, model=vars(cfg), n_params=n_params,
                                                     **eh), indent=2))
    log = open(out / "log.jsonl", "w")
    val = TokenStream("valid")
    flips = FlipTracker(model) if model.trit_modules() else None
    head_trits = HeadTracker(model)

    train_time, tokens, best_val, recent = 0.0, 0, float("inf"), []

    def record(step, **extra):
        nonlocal best_val
        val_loss = evaluate(model, val, args)
        best_val = min(best_val, val_loss)
        row = dict(step=step, tokens=tokens, train_time_s=round(train_time, 2), val_loss=val_loss,
                   val_ppl=math.exp(val_loss), peak_mem_gb=round(peak_memory_gb(), 3), **extra)
        if flips:
            row.update(flips.update())
        log.write(json.dumps(row) + "\n")
        log.flush()
        msg = f"step {step:5d} | val {val_loss:.4f} (ppl {row['val_ppl']:.2f}) | {train_time / 60:.1f} min"
        if flips:
            msg += f" | flips {row['flip_rate']:.4%} zeros {row['zero_frac']:.1%}"
        print(msg)
        return val_loss

    def head_msg(row):
        row.update(head_trits.stats())
        if "head_zeros" not in row:
            return ""
        return f" | head zeros {row['head_zeros']:.1%} moved {row['head_moved']} scale {row['head_scale']:.4f}"

    record(0)
    for step in range(1, total_steps + 1):
        x, y = train.sample(rng, args.batch_size, args.seq_len)
        t0 = time.perf_counter()
        loss, grad_norm = train_step(x, y)
        mx.eval(loss, grad_norm, state)
        train_time += time.perf_counter() - t0
        tokens += tokens_per_step
        recent.append(loss.item())

        if not math.isfinite(recent[-1]):
            print(f"step {step}: loss is {recent[-1]}, stopping")
            break
        if step % args.log_every == 0:
            lr = opt.learning_rate.item()
            row = dict(step=step, tokens=tokens, train_time_s=round(train_time, 2),
                       train_loss=float(np.mean(recent)), lr=lr, grad_norm=grad_norm.item())
            print(f"step {step:5d} | loss {np.mean(recent):.4f} | lr {lr:.2e} | gnorm {grad_norm.item():.2f} "
                  f"| {tokens / train_time:,.0f} tok/s" + head_msg(row))
            log.write(json.dumps(row) + "\n")
            recent = []
        if step % args.eval_every == 0 and step != total_steps:
            record(step)

    final_val = record(step)
    model.save_weights(str(out / "model.safetensors"))
    opt_bytes = optim.state_bytes(opt)
    summary = dict(
        run=args.run, n_params=n_params, n_ternary_params=n_ternary, steps=step, tokens=tokens, **eh,
        **head_trits.stats(),
        final_val_loss=final_val, best_val_loss=best_val, final_val_ppl=math.exp(final_val),
        train_time_h=train_time / 3600, tokens_per_s=tokens / train_time, peak_mem_gb=peak_memory_gb(),
        bytes_per_param=dict(
            weights=param_bytes / n_params,
            grads=param_bytes / n_params,  # grads are materialized at parameter dtype
            optimizer=opt_bytes / n_params,
            total=(2 * param_bytes + opt_bytes) / n_params,
        ),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
