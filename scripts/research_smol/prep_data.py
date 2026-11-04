"""Healing text for stage 2: our training mix (data/mix/text/*.train.txt, never the valid files) re-tokenized with
SmolLM2's tokenizer into data/smol-heal/train.bin (uint16, documents ending with <|endoftext|> = 0, shuffled by
document).

    uv run python scripts/research_smol/prep_data.py --tokens 200000000

The shares follow data/next-pile's (docs/next_pretraining.md) over the sources data/mix has. Our chat template's
specials are rendered in SmolLM2's ChatML tokens."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

TEXT = smol.ROOT / "data" / "mix" / "text"
OUT = smol.ROOT / "data" / "smol-heal"
SHARES = {"fineweb-edu": 0.30, "python": 0.16, "math": 0.15, "cosmopedia": 0.12, "wikipedia": 0.09,
          "gutenberg": 0.09, "chat": 0.07, "tinystories": 0.02}
CHAT = [("<|system|>", "<|im_start|>system\n"), ("<|user|>", "<|im_start|>user\n"),
        ("<|assistant|>", "<|im_start|>assistant\n"), ("<|end|>", "<|im_end|>\n")]
EOT = "<|endoftext|>"


def docs(path, max_bytes):
    """<|endoftext|>-separated documents from the start of path, up to max_bytes of text."""
    buf = ""
    used = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        while used < max_bytes:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(EOT)
            buf = parts.pop()
            for d in parts:
                if d.strip():
                    used += len(d.encode("utf-8"))
                    yield d
                if used >= max_bytes:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--bytes-per-token", type=float, default=3.9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = smol.smol_tokenizer()
    arrays = []
    info = {}
    for src, share in SHARES.items():
        want = int(a.tokens * share * a.bytes_per_token)
        n_tok = n_docs = 0
        batch = []

        def flush():
            nonlocal n_tok
            for e in tok.encode_batch(batch, add_special_tokens=False):
                arr = np.array(e.ids + [0], dtype=np.uint16)
                arrays.append(arr)
                n_tok += len(arr)
            batch.clear()
        for d in docs(TEXT / f"{src}.train.txt", want):
            if src == "chat":
                for k, v in CHAT:
                    d = d.replace(k, v)
            batch.append(d)
            n_docs += 1
            if len(batch) >= 2000:
                flush()
        if batch:
            flush()
        info[src] = {"tokens": n_tok, "docs": n_docs, "bytes": want}
        print(src, info[src], flush=True)
    order = np.random.default_rng(a.seed).permutation(len(arrays))
    with open(OUT / "train.bin", "wb") as f:
        for i in order:
            f.write(arrays[i].tobytes())
    total = sum(v["tokens"] for v in info.values())
    (OUT / "meta.json").write_text(json.dumps({"dtype": "uint16", "tokenizer": "HuggingFaceTB/SmolLM2-135M",
                                               "source": "data/mix/text/*.train.txt", "train_tokens": total,
                                               "sources": info, "seed": a.seed}, indent=1))
    print("total", total)


if __name__ == "__main__":
    main()
