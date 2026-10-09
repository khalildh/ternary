"""Export a trained all-triadic model (train_memory.py --mixer tri[-tern] --ffn tri[-tern] --token-codes
all-embed --save DIR) for examples/triadic_lm.tern, with an MLX reference, and compare tern's output.

  export:  python -m triadic.export_lm export DIR OUT     weights + config (OUT/model.npz), a prompt
           (OUT/prompt.npy: the first 32 valid tokens), MLX's greedy continuation of 20 tokens
           (OUT/mlx_tokens.npy) and MLX's logits at every position of prompt + continuation
           (OUT/mlx_logits.npy, teacher-forced)
  compare: python -m triadic.export_lm compare OUT       tern's OUT/tern_tokens.npy, OUT/tern_logits.npy
           against MLX: generated tokens, max |logit difference|, and MLX's logits on tern's tokens
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

import triadic.train_memory as T
from phase0.data import TokenStream
from phase0.model import ModelConfig

PROMPT, NEW = 32, 20


def load(run):
    args = json.load(open(run / "args.json"))
    assert args["mixer"] in ("tri", "tri-tern") and args["ffn"] in ("tri", "tri-tern"), args
    assert args["token_codes"] == "all-embed", args
    T.THRESH, T.C_INIT = args["thresh"], args["ffn_c_init"]
    cfg = ModelConfig(vocab_size=8192, dim=args["dim"], n_layers=args["layers"], n_heads=args["heads"],
                      ffn_dim=int(args["dim"] * 8 / 3) // 32 * 32, compute_dtype="float32")
    m = T.LM(cfg, args["mixer"], args["tern_p"], args["dk"], args["ffn"], args["ffn_dk"], args["token_codes"])
    m.load_weights(str(run / "model.safetensors"))
    mx.eval(m.parameters())
    return m, args


def logits(m, tokens):
    return np.array(m(mx.array(np.asarray(tokens, dtype=np.int32)[None]), 1.0)[0].astype(mx.float32))


def export(run, out, prompt=None, new=NEW):
    out.mkdir(parents=True, exist_ok=True)
    m, args = load(run)
    tern = args["thresh"] > 0
    from mlx.utils import tree_flatten
    unused = (".attn.x_proj.", ".attn.y_proj.", ".mlp.x_proj.")   # replaced by the embedding-derived codes
    w = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())
         if not k.startswith("code_") and not any(u in k for u in unused)}
    cfg = np.array([args["dim"], args["layers"], args["heads"], args["dk"], args["ffn_dk"],
                    1 if args["mixer"] == "tri-tern" else 0, 1 if args["ffn"] == "tri-tern" else 0], dtype=np.int64)
    np.savez(out / "model.npz", cfg=cfg, thresh=np.array([args["thresh"]], dtype=np.float32), **w)
    if prompt is None:
        prompt = np.array(TokenStream("valid").tokens[:PROMPT], dtype=np.int64)
    toks = [int(t) for t in prompt]
    for _ in range(new):
        toks.append(int(np.argmax(logits(m, toks)[-1])))
    np.save(out / "prompt.npy", np.asarray(prompt, dtype=np.int64))
    np.save(out / "mlx_tokens.npy", np.array(toks[len(prompt):], dtype=np.int64))
    np.save(out / "mlx_logits.npy", logits(m, toks))
    print(f"exported {run} ({'ternary' if tern else 'float'} codes) to {out}: {len(w)} tensors, prompt {len(prompt)}, "
          f"MLX continuation {toks[len(prompt):]}")


def compare(out):
    """(tokens equal to MLX, max |logit difference|); prints both."""
    mt, tt = np.load(out / "mlx_tokens.npy"), np.load(out / "tern_tokens.npy")
    ml, tl = np.load(out / "mlx_logits.npy"), np.load(out / "tern_logits.npy")
    same = int(np.argmax(mt != tt)) if (mt != tt).any() else len(mt)
    print(f"generated tokens equal to MLX: {same}/{len(mt)} (tern {tt.tolist()})")
    n = min(len(ml), len(tl))
    d = np.abs(ml[:n] - tl[:n])
    print(f"logits on the first {n} positions: max |tern - MLX| {d.max():.3g}, mean {d.mean():.3g}, "
          f"argmax equal at {(ml[:n].argmax(1) == tl[:n].argmax(1)).sum()}/{n}")
    return same, float(d.max())


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        compare(Path(sys.argv[2]))
