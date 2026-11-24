"""Check smol.py's float forward against Hugging Face transformers (CPU, float32) on a few prompts.

    uv run --with torch --with transformers python scripts/research_smol/check_ref.py

(transformers / torch only for this check, not project dependencies.)"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n\n",
           "Once upon a time, there was a little girl named Lily. She loved to play outside in the"]


def main():
    import torch
    from transformers import AutoModelForCausalLM
    tok = smol.smol_tokenizer()
    hf = AutoModelForCausalLM.from_pretrained(str(smol.MODEL_DIR), torch_dtype=torch.float32).eval()
    cfg = smol.load_config()
    Q = smol.quantize_weights(smol.load_weights(), smol.VARIANTS["float"], cfg)
    worst = 0.0
    for p in PROMPTS:
        ids = tok.encode(p, add_special_tokens=False).ids
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0].numpy()
        got = np.array(smol.forward(Q, mx.array([ids]), smol.VARIANTS["float"], cfg)[0])
        d = np.abs(ref - got).max()
        worst = max(worst, d)
        lr = ref - np.log(np.exp(ref - ref.max(-1, keepdims=True)).sum(-1, keepdims=True)) - ref.max(-1, keepdims=True)
        print(f"{len(ids):3d} tokens  max|dlogit| {d:.2e}  argmax agree {np.mean(ref.argmax(-1) == got.argmax(-1)):.3f}"
              f"  next: {tok.decode([int(ref[-1].argmax())])!r} / {tok.decode([int(got[-1].argmax())])!r}"
              f"  ref nll {-np.mean([lr[i, ids[i + 1]] for i in range(len(ids) - 1)]):.4f}")
    print("worst", worst)


if __name__ == "__main__":
    main()
