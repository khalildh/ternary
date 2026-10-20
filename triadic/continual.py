"""Continual learning in a trained all-triadic model: write new stories into its FFN cubes.

Loads a model saved by `train_memory.py --save DIR`. "New stories": NEW sequences of 256 tokens
from valid.bin (offset 100k), never seen in training or evaluation. For each method the model is
reloaded, the new sequences are written in one at a time for PASSES passes, and three losses are
measured: on the new stories (learning), on the original eval slice (the first 16k valid tokens,
forgetting) and on other unseen text (valid offset 200k, generalization).

Methods:
  cubes        only the triadic FFN cubes C change: plain SGD, C ← C − η ∂L/∂C. For C this is
               the delta rule C += η (x⊗y)ᵀ·err with err = −∂L/∂(layer output), backpropagated
               from the layers above; codes, embeddings and everything else are frozen.
  cubes+replay as cubes, with one random training sequence in each update (replay)
  all          ordinary fine-tuning: every weight changes, Adam
usage: python -m triadic.continual DIR [--passes 3] [--new 20]
"""

import argparse
import json
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ternary.corpus import TokenStream, set_corpus, vocab_size
from phase0.model import ModelConfig
import triadic.train_memory as T

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dir")
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--new", type=int, default=20, help="number of new 256-token sequences")
ap.add_argument("--mem-gb", type=float, default=6.0)
a = ap.parse_args()
(mx.set_memory_limit if hasattr(mx, "set_memory_limit") else mx.metal.set_memory_limit)(int(a.mem_gb * 2**30))

args = json.load(open(os.path.join(a.dir, "args.json")))
T.THRESH, T.C_INIT = args["thresh"], args["ffn_c_init"]
set_corpus(args.get("corpus"))
cfg = ModelConfig(vocab_size=vocab_size(), dim=args["dim"], n_layers=args["layers"], n_heads=args["heads"],
                  ffn_dim=int(args["dim"] * 8 / 3) // 32 * 32, compute_dtype="float32")
L = args["seq_len"]

valid = TokenStream("valid").tokens
def seqs(offset, n):
    w = np.array(valid[offset:offset + n * L + 1], dtype=np.int32)
    return [(mx.array(w[i * L:(i + 1) * L][None]), mx.array(w[i * L + 1:(i + 1) * L + 1][None])) for i in range(n)]
new = seqs(100_000, a.new)
orig = seqs(0, 64)                     # = train_memory.py's eval slice (16k tokens)
other = seqs(200_000, 64)
train, rng = TokenStream("train"), np.random.default_rng(0)

def load():
    m = T.LM(cfg, args["mixer"], args["tern_p"], args["dk"], args["ffn"], args["ffn_dk"], args["token_codes"])
    m.load_weights(os.path.join(a.dir, "model.safetensors"))
    mx.eval(m.parameters())
    return m

def loss_on(m, data):
    return float(np.mean([T.loss_fn(m, x, y).item() for x, y in data]))

def measure(m):
    return loss_on(m, new), loss_on(m, orig), loss_on(m, other)

def write(method, lr):
    m = load()
    if method.startswith("cubes"):
        m.freeze()
        for layer in m.layers:
            layer.mlp.unfreeze(keys=["C"])
        opt = optim.SGD(learning_rate=lr)
    else:
        opt = optim.Adam(learning_rate=lr)
    grad = nn.value_and_grad(m, T.loss_fn)
    for _ in range(a.passes):
        for x, y in new:
            if method == "cubes+replay":
                rx, ry = train.sample(rng, 1, L)
                x, y = mx.concatenate([x, rx]), mx.concatenate([y, ry])
            _, g = grad(m, x, y)
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
    return measure(m)

base = measure(load())
print(f"{a.new} new sequences ({a.new * L} tokens), {a.passes} passes, one sequence per update")
print(f"{'method':<14} {'lr':>7} | {'new stories':>11} | {'original val':>12} | {'other unseen':>12}")
print(f"{'before':<14} {'':>7} | {base[0]:11.3f} | {base[1]:12.3f} | {base[2]:12.3f}", flush=True)
for method, lrs in (("cubes", [0.3, 1.0, 3.0, 10.0]), ("cubes+replay", [1.0, 3.0, 10.0]), ("all", [1e-4, 3e-4, 1e-3])):
    for lr in lrs:
        r = write(method, lr)
        print(f"{method:<14} {lr:7.0e} | {r[0]:11.3f} | {r[1]:12.3f} | {r[2]:12.3f}", flush=True)
print(f"peak MLX memory {mx.get_peak_memory() / 2**30:.2f} GB")
