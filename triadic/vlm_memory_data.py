"""Inputs of examples/vlm_memory.tern (triadic/README.md section 59): image features, K content words per image, and
which images are stored or new.

    real       from docs/vlm.md's data dir (data/vlm/): the cached SigLIP 2 features (feats/f16_NNNNN.npy, 2048
               images x 64 rows x 768, float16, with names_NNNNN.txt) mean-pooled to one 768-vector per image and
               quantized to int8 (absmax per image); the COCO train2017 captions (raw/captions_train2017.json): an
               image's words are its K most frequent content words over its 5 captions (lowercase letters, no stop
               words, at least 3 letters; ties alphabetical). A seeded sample of the images with features and at
               least K such words: `--stored` stored, `--new` new.
    synthetic  a stand-in with the same shapes (for tests, and to see the mappings without the data): S scene types,
               each a prototype feature vector and a pool of scene words; an image is its scene's prototype plus
               noise (weight `--share` on the prototype), with K - R words from its scene's pool and R rare words of
               its own (shared with at most one other image): what images share, and what only one image has.

    uv run python -m triadic.vlm_memory_data real --vlm data/vlm --out runs/vlm_memory [--stored 2000 --new 500 --k 5]
    uv run python -m triadic.vlm_memory_data synthetic --out runs/vlm_memory_syn [--stored 2000 --new 500]

Writes OUT/feats.npy (N, F) int8, OUT/words.npy (N, K) int64, OUT/split.npy (N) int64 (0 stored, 1 new),
OUT/vocab.txt (the words, by id), OUT/images.txt (real: the image file names).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ternary.paths import RUNS

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being this that these
those there here it its it's they them their he she his her we our you your i me my one two three four some many
several other another very just also into onto over under near next behind front top side while each up down out off
has have having do does doing can could will would should may might must not no yes than then so such what which who
whom whose when where why how all any both few more most own same only too about above below between through during
before after again further once looking sitting standing holding""".split())


def int8_rows(x):
    """absmax int8 per row."""
    m = np.abs(x).max(1, keepdims=True) + 1e-12
    return np.clip(np.rint(x / m * 127), -127, 127).astype(np.int8)


def content_words(captions, k):
    c = Counter()
    for cap in captions:
        for w in set(re.findall(r"[a-z]+", cap.lower())):
            if len(w) >= 3 and w not in STOP:
                c[w] += 1
    ranked = sorted(c.items(), key=lambda t: (-t[1], t[0]))
    return [w for w, _ in ranked[:k]] if len(ranked) >= k else None


def real(a):
    vlm = Path(a.vlm)
    caps = json.loads((vlm / "raw" / "captions_train2017.json").read_text())
    by_id = {}
    for an in caps["annotations"]:
        by_id.setdefault(an["image_id"], []).append(an["caption"])
    name_id = {im["file_name"]: im["id"] for im in caps["images"]}
    feats, names = [], []
    for f in sorted((vlm / "feats").glob("f16_*.npy")):
        nm = (f.parent / f.name.replace("f16_", "names_").replace(".npy", ".txt")).read_text().split()
        arr = np.load(f, mmap_mode="r")
        for j, name in enumerate(nm):
            base = Path(name).name
            if base in name_id and name_id[base] in by_id:
                feats.append(np.asarray(arr[j], np.float32).mean(0))
                names.append(base)
    words = [content_words(by_id[name_id[nm]], a.k) for nm in names]
    keep = [i for i, w in enumerate(words) if w is not None]
    rng = np.random.default_rng(a.seed)
    keep = [keep[i] for i in rng.permutation(len(keep))[: a.stored + a.new]]
    vocab = sorted({w for i in keep for w in words[i]})
    wid = {w: j for j, w in enumerate(vocab)}
    X = int8_rows(np.stack([feats[i] for i in keep]))
    W = np.array([[wid[w] for w in words[i]] for i in keep], np.int64)
    split = np.r_[np.zeros(min(a.stored, len(keep)), np.int64), np.ones(max(0, len(keep) - a.stored), np.int64)]
    write(Path(a.out), X, W, split, vocab, [names[i] for i in keep])


def synthetic(a):
    rng = np.random.default_rng(a.seed)
    N, F, S, K, R = a.stored + a.new, a.features, a.scenes, a.k, a.rare
    pool = a.pool
    proto = rng.normal(0, 1, (S, F))
    scene = rng.integers(0, S, N)
    x = np.sqrt(a.share) * proto[scene] + np.sqrt(1 - a.share) * rng.normal(0, 1, (N, F))
    n_rare = (N * R + 1) // 2                                  # each rare word on at most two images
    W = np.zeros((N, K), np.int64)
    rare = rng.permutation(np.repeat(np.arange(n_rare), 2))[: N * R].reshape(N, R)
    for i in range(N):
        W[i, : K - R] = scene[i] * pool + rng.choice(pool, K - R, replace=False)
        W[i, K - R:] = S * pool + rare[i]
        while len(set(W[i])) < K:                             # a rare word drawn twice for one image
            W[i, K - 1] = S * pool + rng.integers(n_rare)
    vocab = [f"scene{s}_w{j}" for s in range(S) for j in range(pool)] + [f"rare{j}" for j in range(n_rare)]
    split = np.r_[np.zeros(a.stored, np.int64), np.ones(a.new, np.int64)]
    write(Path(a.out), int8_rows(x), W, split, vocab, [f"syn{i}" for i in range(N)])


def write(out, X, W, split, vocab, names):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "feats.npy", X)
    np.save(out / "words.npy", W)
    np.save(out / "split.npy", split)
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n")
    (out / "images.txt").write_text("\n".join(names) + "\n")
    print(f"{out}: {len(X)} images ({int((split == 0).sum())} stored), {X.shape[1]} features, {len(vocab)} words, "
          f"{W.shape[1]} per image")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["real", "synthetic"])
    ap.add_argument("--vlm", default="data/vlm")
    ap.add_argument("--out", default=str(RUNS / "vlm_memory"))
    ap.add_argument("--stored", type=int, default=2000)
    ap.add_argument("--new", type=int, default=500)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", type=int, default=128, help="synthetic: feature dimension")
    ap.add_argument("--scenes", type=int, default=20, help="synthetic: scene types")
    ap.add_argument("--pool", type=int, default=6, help="synthetic: words per scene")
    ap.add_argument("--rare", type=int, default=2, help="synthetic: rare words per image")
    ap.add_argument("--share", type=float, default=0.5, help="synthetic: weight of the scene prototype")
    a = ap.parse_args()
    (real if a.what == "real" else synthetic)(a)


if __name__ == "__main__":
    main()
