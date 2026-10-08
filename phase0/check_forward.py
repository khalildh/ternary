"""Run the whole trained ternary model in tern and check it against MLX greedy decoding.

Exports runs/ternary-bitnet to data/check/forward/ (trit codes as int8 plus a
per-tensor scale for every BitLinear; embeddings and norms as floats), runs
examples/forward.tern, and compares with MLX in float32:

- generated tokens, position by position, against MLX's own greedy decode;
- logits at every step, against MLX teacher-forced on tern's tokens;
- at the first divergence, if any, MLX's top-2 logit gap (a near-tie or a bug).
"""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from tern import tensors
from tern.interp import Interpreter

from .data import DATA_DIR, TokenStream
from .model import ModelConfig, Transformer, ternary_codes
from .train import RUNS_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT = DATA_DIR / "check" / "forward"
PROMPT_TOKENS = 12
N_NEW = 20  # must match n_new in examples/forward.tern


def export(model, cfg):
    ternary = {f"{name}.weight" for name, m in model.named_modules() if getattr(m, "ternary", None)}
    arrays = {"n_layers": np.array(cfg.n_layers), "n_heads": np.array(cfg.n_heads)}
    for key, w in tree_flatten(model.parameters()):
        if key in ternary:
            codes, scale = ternary_codes(w)
            arrays[key.removesuffix(".weight") + ".codes"] = np.array(codes).astype(np.int8)
            arrays[key.removesuffix(".weight") + ".scale"] = np.array(scale.item())
        else:
            arrays[key] = np.array(w)
    np.savez(OUT / "model.npz", **arrays)


def main():
    run = RUNS_DIR / "ternary-bitnet"
    config = json.loads((run / "config.json").read_text())
    cfg = ModelConfig(**{**config["model"], "compute_dtype": "float32"})
    model = Transformer(cfg)
    model.load_weights(str(run / "model.safetensors"))
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))

    OUT.mkdir(parents=True, exist_ok=True)
    export(model, cfg)
    valid = np.asarray(TokenStream("valid").tokens[:4096])
    start = int(np.argmax(valid == tok.token_to_id("<|endoftext|>"))) + 1  # start of the 2nd story
    prompt = valid[start : start + PROMPT_TOKENS].astype(np.int64)
    np.save(OUT / "prompt.npy", prompt)

    # MLX reference: greedy, full recompute each step.
    seq = prompt.tolist()
    for _ in range(N_NEW):
        seq.append(int(mx.argmax(model(mx.array([seq]))[0, -1]).item()))
    mlx_tokens = np.array(seq[PROMPT_TOKENS:])

    # tern
    t0 = time.perf_counter()
    tensors.load_model(str(OUT / "model.npz"))
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    Interpreter().run((ROOT / "examples" / "forward.tern").read_text())
    total_s = time.perf_counter() - t0
    tern_tokens = np.load(OUT / "tern_tokens.npy")
    tern_logits = np.load(OUT / "tern_logits.npy")

    # MLX logits teacher-forced on tern's sequence, at the positions that predicted each token.
    forced = np.concatenate([prompt, tern_tokens[:-1]])
    ref = np.array(model(mx.array([forced.tolist()]))[0, PROMPT_TOKENS - 1 :])
    diffs = np.abs(ref - tern_logits).max(axis=1)

    match = tern_tokens == mlx_tokens
    print(f"prompt:  {tok.decode(prompt.tolist())!r}")
    print(f"tern:    {tok.decode(tern_tokens.tolist())!r}")
    print(f"mlx:     {tok.decode(mlx_tokens.tolist())!r}")
    print(f"tokens identical: {match.sum()} / {N_NEW}")
    print("max |logit diff| per step: " + " ".join(f"{d:.1e}" for d in diffs))
    if not match.all():
        k = int(np.argmin(match))
        top2 = np.sort(ref[k])[-2:]
        print(f"first divergence at step {k}: MLX top-2 logit gap {top2[1] - top2[0]:.2e}, "
              f"logit diff there {diffs[k]:.1e}")
    steps = PROMPT_TOKENS + N_NEW - 1
    decode_s = total_s - load_s
    print(f"tern: {steps} decoder steps in {decode_s:.2f} s = {steps / decode_s:.1f} tokens/s "
          f"(plus {load_s:.2f} s loading and packing weights)")
    raise SystemExit(0 if match.all() else 1)


if __name__ == "__main__":
    main()
