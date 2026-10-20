"""Fine-tune a trained ternary model (a phase0.train run: BitNet or latent-free; or an attention run of
triadic/train_memory.py) to answer in chat.

The data is conversations rendered exactly as the chat harness renders them (ternary/tokens.py render), with the loss
only on the assistant's replies and the token that ends each one. Three sources are mixed:

- dialogue: JSONL files of {"messages": [...]} (phase0/chat_data.py downloads Hugging Face datasets);
- story requests, made from the training stories: "Tell me a story about Lily." -> a story. They keep the model's
  stories while it learns to take turns, and need no download;
- replay: plain story windows from train.bin with the loss on every token (--replay of the batch rows), against
  forgetting.

The result is a new run directory (model.safetensors, config.json) and model_int.npz, the integer model the harness
serves. A train_memory.py run (a directory with args.json) gives a train_memory.py run directory next to it
(model.safetensors, args.json), which the harness serves in MLX (--model <dir>); step-by-step data:
phase0/stepwise.py.

--dump-batches DIR (a train_memory.py run) also writes the start and every step's batch for the trainer in tern
(examples/hybrid_train.tern sft DIR OUT: the same loss, optimizer and schedule) and MLX's per-step losses
(DIR/mlx_losses.npy); with --dump-only it writes the batches without training (docs/chat.md "Fine-tuning in tern").

    uv run --with pyarrow python -m phase0.chat_data everyday smoltalk
    uv run python -m phase0.finetune_chat --checkpoint runs/ternary-bitnet \\
        --data data/chat/everyday.train_sft.jsonl data/chat/smoltalk.train.jsonl --steps 3000
    uv run python -m chat --model runs/ternary-bitnet-chat/model_int.npz
"""

import argparse
import json
import math
import random
import re
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten

from ternary.tokens import BOS, Tokenizer, render
from tern import intref

from ternary.corpus import corpus_dir, tokenizer_path
from .model import ModelConfig, Transformer, ternary_codes
from .train import RUNS_DIR, make_optimizer

STORY_REQUESTS = ["Tell me a story.", "Can you tell me a story?", "Tell me a short story.", "Write a story for me.",
                  "I want to hear a story.", "Please tell me a bedtime story.", "Tell me a story for kids."]
NAMED_REQUESTS = ["Tell me a story about {}.", "Can you tell me a story about {}?", "Write a story about {}.",
                  "Tell me a story where {} is the main character."]
SAMPLE_PROMPTS = ["Hi! How are you?", "What is your name?", "What color is the sky?", "Tell me a story about a dog.",
                  "Tom has 3 apples. Mia gives him 4 more. How many apples does Tom have now?"]


def data_arg(arg):
    """"path" or "path:weight" -> (path, weight)."""
    path, _, w = arg.rpartition(":")
    try:
        return (path, float(w)) if path else (arg, 1.0)
    except ValueError:
        return arg, 1.0


def load_conversations(paths):
    convs = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                msgs = json.loads(line)["messages"]
                system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
                convs.append((system, [m for m in msgs if m["role"] in ("user", "assistant")]))
    return convs


class Stories:
    """Stories of a uint16 token file (phase0/data.py train.bin), split on <|endoftext|>."""

    def __init__(self, path, tok, max_tokens):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.tok, self.max_tokens = tok, max_tokens

    def window(self, rng, n):
        s = rng.randrange(0, len(self.tokens) - n)
        return np.asarray(self.tokens[s:s + n]).astype(np.int64).tolist()

    def story(self, rng):
        """The text of a random story (the one that starts after the first <|endoftext|> in a random window)."""
        w = self.window(rng, self.max_tokens * 2)
        if BOS in w[:-1]:
            w = w[w.index(BOS) + 1:]
            if BOS in w:
                w = w[:w.index(BOS)]
        return self.tok.decode(w[:self.max_tokens]).strip()

    def request(self, rng):
        """A story request conversation: the reply is a story; a name in it may be the subject of the request."""
        text = self.story(rng)
        m = re.search(r"\bnamed ([A-Z][a-z]+)", text)
        ask = rng.choice(NAMED_REQUESTS).format(m.group(1)) if m and rng.random() < 0.6 else rng.choice(STORY_REQUESTS)
        return "", [{"role": "user", "content": ask}, {"role": "assistant", "content": text}]


def example(tok, system, msgs, seq_len):
    """(ids, mask) of seq_len + 1 tokens at most, or None when no reply token fits."""
    ids, mask = render(tok, msgs, system, generation_prompt=False)
    ids, mask = ids[:seq_len + 1], mask[:seq_len + 1]
    return (ids, mask) if any(mask[1:]) else None


def batch(rows, seq_len):
    """Rows padded to a multiple of 64 (few shapes, so few compilations): x, y and the loss weights."""
    n = min(seq_len, max(len(ids) for ids, _ in rows) - 1)
    n = min(seq_len, (n + 63) // 64 * 64)
    ids = np.zeros((len(rows), n + 1), np.int32)
    w = np.zeros((len(rows), n + 1), np.float32)
    for i, (t, m) in enumerate(rows):
        ids[i, :len(t)], w[i, :len(m)] = t[:n + 1], m[:n + 1]
    return mx.array(ids[:, :-1]), mx.array(ids[:, 1:]), mx.array(w[:, 1:])


def masked_loss(model, x, y, w):
    ce = nn.losses.cross_entropy(model(x), y, reduction="none")
    return (ce * w).sum() / mx.maximum(w.sum(), 1.0)


def export_int(model, cfg):
    """The integer model the harness serves (tern/intref.py quantize_model of the float export)."""
    arrays, done = {"n_layers": np.array(cfg.n_layers), "n_heads": np.array(cfg.n_heads)}, set()
    for name, m in model.bitlinears().items():
        if m.ternary == "latent_free":
            codes, scale = m.weight, m.scale.reshape(())
        else:
            codes, scale = ternary_codes(m.weight)
        arrays[f"{name}.codes"] = np.array(codes.astype(mx.float32)).astype(np.int8)
        arrays[f"{name}.scale"] = np.array(scale.astype(mx.float32).item())
        done |= {f"{name}.weight", f"{name}.scale"}
    for k, v in tree_flatten(model.parameters()):
        if k not in done:
            arrays[k] = np.array(v.astype(mx.float32))
    return intref.quantize_model(arrays)


def reply(model, tok, prompt, max_new=90):
    """Greedy reply of the float model (full recompute; for the progress samples)."""
    ids, _ = render(tok, [{"role": "user", "content": prompt}])
    out = []
    for _ in range(max_new):
        t = int(mx.argmax(model(mx.array([ids + out]))[0, -1]).item())
        if t == BOS:
            break
        out.append(t)
        if "\nUser" in tok.decode(out):
            break
    return tok.decode(out).split("\nUser")[0].strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a phase0.train run directory (config.json, model.safetensors)")
    p.add_argument("--data", nargs="*", default=[],
                   help="JSONL conversation files, each optionally path:weight (its share of the conversations drawn)")
    p.add_argument("--tokenizer", help="default: the tokenizer of the run's corpus (--corpus of phase0.train)")
    p.add_argument("--stories-bin", help="pretraining text for replay (and, on tinystories, story requests); "
                                         "default: train.bin of the run's corpus")
    p.add_argument("--story-requests", type=float, default=None,
                   help="fraction of conversations that are story requests (default 0.2 on tinystories, else 0)")
    p.add_argument("--replay", type=float, default=0.1, help="fraction of batch rows that are plain pretraining windows")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=None, help="default: the run's lr / 3")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--val", type=int, default=64, help="held-out conversations for the validation loss")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", help="output run directory name (default: <checkpoint>-chat)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a run setting")
    p.add_argument("--dump-batches", metavar="DIR", help="write the start and the batches for the tern trainer")
    p.add_argument("--dump-only", action="store_true", help="with --dump-batches: only write them, no training")
    args = p.parse_args(argv)

    run = Path(args.checkpoint)
    memory_run = (run / "args.json").exists()   # triadic/train_memory.py
    mx.random.seed(args.seed)
    if memory_run:
        from triadic import export_attn
        model, config, cfg = export_attn.load(run)
        spec = {"optimizer": "adamw", "schedule": "cosine", "lr": config["lr"], "wd": 0.1}   # train_memory's AdamW
        args.seq_len = min(args.seq_len, config["seq_len"])
    else:
        config = json.loads((run / "config.json").read_text())
        spec = dict(config["spec"], schedule="cosine")
    corpus = config.get("corpus") or "tinystories"
    args.tokenizer = args.tokenizer or str(tokenizer_path(corpus))
    args.stories_bin = args.stories_bin or str(corpus_dir(corpus) / "train.bin")
    if args.story_requests is None:
        args.story_requests = 0.2 if corpus == "tinystories" else 0.0
    spec["lr"] = args.lr if args.lr is not None else spec["lr"] / 3
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in spec:
            p.error(f"--set {key}: the run has no setting {key!r} (has {', '.join(spec)})")
        spec[key] = type(spec[key])(value) if not isinstance(spec[key], bool) else value == "True"
    if not memory_run:
        cfg = ModelConfig(**config["model"])
        model = Transformer(cfg)
        model.load_weights(str(run / "model.safetensors"))
    tok = Tokenizer(args.tokenizer)
    if tok.vocab != cfg.vocab_size:
        raise SystemExit(f"tokenizer has {tok.vocab} tokens, the model {cfg.vocab_size}")

    rng = random.Random(args.seed)
    files = []   # (training conversations, weight) per --data file; each gives its share of the validation set
    val_convs = []
    for arg in args.data:
        path, weight = data_arg(arg)
        c = load_conversations([path])
        rng.shuffle(c)
        n = min(args.val, len(c) // 10)
        val_convs += c[:n]
        files.append((c[n:], weight))
    convs = [c for f, _ in files for c in f]
    stories = Stories(args.stories_bin, tok, args.seq_len - 32) if Path(args.stories_bin).exists() else None
    if not convs and (stories is None or not args.story_requests):
        raise SystemExit("no data: give --data files (or, on tinystories, a --stories-bin for story requests)")
    n_val = len(val_convs)
    train_convs = convs
    val_rows = [r for s, m in val_convs if (r := example(tok, s, m, args.seq_len))]
    if stories is not None and args.story_requests:
        vr = random.Random(args.seed + 1)
        val_rows += [r for _ in range(max(8, n_val // 4)) if (r := example(tok, *stories.request(vr), args.seq_len))]
    print(f"{len(train_convs)} training conversations, {len(val_rows)} validation; spec {spec}")

    def sample_row():
        if stories is not None and rng.random() < args.replay:
            w = stories.window(rng, args.seq_len + 1)
            return w, [1] * len(w)
        while True:
            if stories is not None and args.story_requests and (not train_convs or rng.random() < args.story_requests):
                conv = stories.request(rng)
            else:
                conv = rng.choice(rng.choices([f for f, _ in files], [w for _, w in files])[0])
            r = example(tok, *conv, args.seq_len)
            if r:
                return r

    warmup = min(args.warmup, max(1, args.steps // 10))
    dump = args.dump_batches
    if dump:
        if not memory_run:
            p.error("--dump-batches needs a train_memory.py run (the tern trainer is the hybrid's)")
        from triadic import hybrid_ref
        hcfg = hybrid_ref.cfg_of_run(run, args.batch_size, args.seq_len)
        hybrid_ref.save_sft(dump, hcfg, hybrid_ref.flatten(hcfg, model.parameters()), spec["lr"], warmup, args.steps)
        if args.dump_only:   # (sample_row is the only user of rng from here: a training run draws the same rows)
            for step in range(1, args.steps + 1):
                hybrid_ref.save_batch(dump, step, *batch([sample_row() for _ in range(args.batch_size)], args.seq_len))
            print(f"wrote {args.steps} batches to {dump}")
            return
    opt = make_optimizer(spec, args.steps, warmup, model)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y, w):
        loss, grads = nn.value_and_grad(model, masked_loss)(model, x, y, w)
        grads, gnorm = mlx_optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, gnorm

    def evaluate():
        if not val_rows:
            return float("nan")
        tot = num = 0.0
        for i in range(0, len(val_rows), args.batch_size):
            x, y, w = batch(val_rows[i:i + args.batch_size], args.seq_len)
            tot += masked_loss(model, x, y, w).item() * w.sum().item()
            num += w.sum().item()
        return tot / num

    def samples():
        for q in SAMPLE_PROMPTS:
            print(f"    User: {q}\n    Assistant: {reply(model, tok, q)}")

    print(f"step     0 | val {evaluate():.4f}")
    samples()
    t0, recent, step_losses, step_ns = time.perf_counter(), [], [], []
    for step in range(1, args.steps + 1):
        xyw = batch([sample_row() for _ in range(args.batch_size)], args.seq_len)
        if dump:
            hybrid_ref.save_batch(dump, step, *xyw)
        ts = time.perf_counter_ns()
        loss, gnorm = train_step(*xyw)
        mx.eval(loss, gnorm, state)
        step_ns.append((time.perf_counter_ns() - ts, xyw[0].size))
        recent.append(loss.item())
        step_losses.append(recent[-1])
        if not math.isfinite(recent[-1]):
            raise SystemExit(f"step {step}: loss is {recent[-1]}")
        if step % 25 == 0:
            print(f"step {step:5d} | loss {np.mean(recent):.4f} | gnorm {gnorm.item():.2f} | "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            recent = []
        if step % args.eval_every == 0 or step == args.steps:
            print(f"step {step:5d} | val {evaluate():.4f}", flush=True)
            samples()

    if dump:   # per step: the loss, nanoseconds and tokens (padded) of the step
        np.save(Path(dump) / "mlx_losses.npy", np.array(step_losses))
        np.save(Path(dump) / "mlx_ns.npy", np.array(step_ns, dtype=np.int64))
    out = (run.parent if memory_run else RUNS_DIR) / (args.name or run.name + "-chat")
    out.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(out / "model.safetensors"))
    if memory_run:
        ft = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (out / "args.json").write_text(json.dumps(dict(config, save=str(out), finetune_chat=dict(ft, spec=spec)),
                                                  indent=1))
        print(f"saved {out}/model.safetensors and args.json\nchat: uv run python -m chat --model {out}")
        return
    (out / "config.json").write_text(json.dumps(dict(config, spec=spec, finetune_chat=vars(args)), indent=2))
    np.savez(out / "model_int.npz", **export_int(model, cfg))
    print(f"saved {out}/model.safetensors and model_int.npz\n"
          f"chat: uv run python -m chat --model {out / 'model_int.npz'} --tokenizer {args.tokenizer}")


if __name__ == "__main__":
    main()
