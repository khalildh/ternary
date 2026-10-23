"""Download GooAQ (question, answer) pairs from Hugging Face and write them as text for the tern programs.

    uv run --with pyarrow python -m static_embed.fetch [--out data/static_embed] [--test 10000]

Writes OUT/{train,test}.{q,a}.txt, one text per line (newlines and tabs in a text become spaces), line i of .q and
.a a pair. The test split is --test pairs chosen by a seeded permutation (numpy, seed 12). Python because it
downloads and reads parquet (pyarrow); everything after it is tern (docs/static_embed.md).
"""
import argparse
import os
import subprocess

import numpy as np

URL = "https://huggingface.co/datasets/sentence-transformers/gooaq/resolve/main/pair/train-0000{}-of-00002.parquet"


def clean(s):
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/static_embed")
    ap.add_argument("--test", type=int, default=10000)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    raw = os.path.join(args.out, "raw")
    os.makedirs(raw, exist_ok=True)
    qs, as_ = [], []
    for i in range(2):
        p = os.path.join(raw, f"gooaq{i}.parquet")
        if not os.path.exists(p):
            subprocess.run(["curl", "-sSfL", "-o", p + ".part", URL.format(i)], check=True)
            os.replace(p + ".part", p)
        t = pq.read_table(p)
        qs += t.column(t.column_names[0]).to_pylist()
        as_ += t.column(t.column_names[1]).to_pylist()
    perm = np.random.default_rng(12).permutation(len(qs))
    split = {"test": perm[:args.test], "train": np.sort(perm[args.test:])}
    for name, idx in split.items():
        for side, texts in (("q", qs), ("a", as_)):
            with open(os.path.join(args.out, f"{name}.{side}.txt"), "w") as f:
                for k in idx:
                    f.write(clean(texts[k]) + "\n")
        print(f"{name}: {len(idx)} pairs")


if __name__ == "__main__":
    main()
