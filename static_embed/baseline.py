"""The float baselines on the static embedder's test pairs (docs/static_embed.md): Sentence Transformers'
static-retrieval-mrl-en-v1 (a float32 30522 x 1024 table over BERT's uncased WordPiece, mean pooling), with the same
retrieval metrics as examples/static_embed.tern (each test question against every test answer; rank = the answers with
a strictly larger cosine). Its test split is the model's own held-out GooAQ split (train.py: datasets'
train_test_split(test_size=10_000, seed=12), the permutation static_embed/fetch.py takes).

    uv run python -m static_embed.baseline [--dir data/static_embed]   # needs DIR/hf/{model.safetensors,tokenizer.json}

Python because the model's tokenizer is a WordPiece one (BERT's normalizer and pre-tokenizer), which tern/std/bpe.tern
does not implement; HF's tokenizers runs it.
"""
import argparse
import json
import os
import struct

import numpy as np
from tokenizers import Tokenizer


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", v["dtype"]
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(data[a:b], dtype=np.float32).reshape(v["shape"])
    return out


def metrics(Q, A):
    """[MRR@10, R@1, R@10, NDCG@10] in % for rows of Q against rows of A (the positive of row i is row i)."""
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    ranks = []
    for lo in range(0, len(Q), 1000):
        S = Q[lo:lo + 1000] @ A.T
        own = S[np.arange(len(S)), np.arange(lo, lo + len(S))]
        ranks.append((S > own[:, None]).sum(1))
    r = np.concatenate(ranks)
    top = r < 10
    return [100 * np.mean(np.where(top, 1 / (r + 1), 0)), 100 * np.mean(r == 0), 100 * np.mean(top),
            100 * np.mean(np.where(top, 1 / np.log2(r + 2), 0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/static_embed")
    args = ap.parse_args()
    E = next(iter(load_safetensors(os.path.join(args.dir, "hf", "model.safetensors")).values()))
    tok = Tokenizer.from_file(os.path.join(args.dir, "hf", "tokenizer.json"))

    def embed(path):
        texts = open(path).read().split("\n")[:-1]
        out = np.zeros((len(texts), E.shape[1]), np.float32)
        for i, enc in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
            if enc.ids:
                out[i] = E[enc.ids].mean(0)
        return out

    Q = embed(os.path.join(args.dir, "test.q.txt"))
    A = embed(os.path.join(args.dir, "test.a.txt"))
    for k in (1024, 512, 256, 128, 64, 32):
        m = metrics(Q[:, :k], A[:, :k])
        print(f"static-retrieval-mrl-en-v1 D={k}: MRR@10 {m[0]:.2f} R@1 {m[1]:.2f} R@10 {m[2]:.2f} NDCG@10 {m[3]:.2f}")


if __name__ == "__main__":
    main()
