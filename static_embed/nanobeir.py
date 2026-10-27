"""NanoBEIR (13 small BEIR sets, zeta-alpha-ai/Nano*: about 50 queries against up to 5k documents each) for the
static embedder (docs/static_embed.md).

    uv run --with pyarrow python -m static_embed.nanobeir fetch [--dir data/static_embed]
    uv run python -m static_embed.nanobeir baseline [--dir data/static_embed]   # the float model's NDCG@10

fetch writes DIR/nanobeir/<set>/{corpus,queries}.txt (one text per line, newlines and tabs as spaces) and qrels.tsv
(query line, document line: relevant). examples/static_embed_prep.tern turns the texts into ids and
examples/static_embed_beir.tern scores the ternary table. baseline scores Sentence Transformers'
static-retrieval-mrl-en-v1 (DIR/hf, static_embed/baseline.py) the same way: cosine of mean-pooled rows over every
whole text, NDCG@10 with binary relevance, as sentence_transformers' NanoBEIREvaluator. Python for the download
(parquet) and the model's WordPiece tokenizer (HF tokenizers).
"""
import argparse
import os
import subprocess

import numpy as np

SETS = ["NanoArguAna", "NanoClimateFEVER", "NanoDBPedia", "NanoFEVER", "NanoFiQA2018", "NanoHotpotQA", "NanoMSMARCO",
        "NanoNFCorpus", "NanoNQ", "NanoQuoraRetrieval", "NanoSCIDOCS", "NanoSciFact", "NanoTouche2020"]
URL = "https://huggingface.co/datasets/zeta-alpha-ai/{}/resolve/main/{}/train-00000-of-00001.parquet"


def clean(s):
    return " ".join(s.split())


def fetch(root):
    import pyarrow.parquet as pq
    for name in SETS:
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        tables = {}
        for part in ("corpus", "queries", "qrels"):
            p = os.path.join(d, part + ".parquet")
            if not os.path.exists(p):
                subprocess.run(["curl", "-sSfL", "-o", p + ".part", URL.format(name, part)], check=True)
                os.replace(p + ".part", p)
            tables[part] = pq.read_table(p).to_pylist()
        line = {}
        for part in ("corpus", "queries"):
            ids = {}
            with open(os.path.join(d, part + ".txt"), "w") as f:
                for r in tables[part]:
                    text = clean((r.get("title") or "") + " " + r["text"])
                    ids[str(r["_id"])] = len(ids)
                    f.write(text + "\n")
            line[part] = ids
        n = 0
        with open(os.path.join(d, "qrels.tsv"), "w") as f:
            for r in tables["qrels"]:
                q, c = str(r["query-id"]), str(r["corpus-id"])
                if q in line["queries"] and c in line["corpus"]:
                    f.write(f"{line['queries'][q]}\t{line['corpus'][c]}\n")
                    n += 1
        print(f"{name}: {len(line['corpus'])} documents, {len(line['queries'])} queries, {n} relevant pairs")


def ndcg10(S, rel):
    """mean NDCG@10 of score rows S (queries x documents) with rel: query -> set of relevant documents"""
    out = []
    for q in range(len(S)):
        if not rel.get(q):
            continue
        top = np.argsort(-S[q], kind="stable")[:10]
        dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(top) if d in rel[q])
        idcg = sum(1 / np.log2(i + 2) for i in range(min(10, len(rel[q]))))
        out.append(dcg / idcg)
    return float(np.mean(out))


def qrels(d):
    rel = {}
    for ln in open(os.path.join(d, "qrels.tsv")):
        q, c = map(int, ln.split())
        rel.setdefault(q, set()).add(c)
    return rel


def baseline(root, hf):
    from tokenizers import Tokenizer
    from static_embed.baseline import load_safetensors
    E = next(iter(load_safetensors(os.path.join(hf, "model.safetensors")).values()))
    tok = Tokenizer.from_file(os.path.join(hf, "tokenizer.json"))
    tok.no_truncation()

    def embed(path):
        texts = open(path).read().split("\n")[:-1]
        X = np.zeros((len(texts), E.shape[1]), np.float32)
        for i, enc in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
            if enc.ids:
                X[i] = E[enc.ids].mean(0)
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    scores = []
    for name in SETS:
        d = os.path.join(root, name)
        s = ndcg10(embed(os.path.join(d, "queries.txt")) @ embed(os.path.join(d, "corpus.txt")).T, qrels(d))
        scores.append(s)
        print(f"{name}: NDCG@10 {100 * s:.2f}")
    print(f"mean: NDCG@10 {100 * np.mean(scores):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fetch", "baseline"])
    ap.add_argument("--dir", default="data/static_embed")
    args = ap.parse_args()
    root = os.path.join(args.dir, "nanobeir")
    if args.what == "fetch":
        fetch(root)
    else:
        baseline(root, os.path.join(args.dir, "hf"))


if __name__ == "__main__":
    main()
