"""Merging by integer addition: per-fork triadic memories on one frozen pretrained LLM.

The weight-merge experiment (phase2/ties_merge.py, docs/ties_merge.md) loses the forks' facts however the
weights are combined. Here the forks never change the model: each fork's facts go into a triadic memory
read after decoder layer L of a frozen backbone (the design of triadic/tofu on the `unlearning` branch),

    h_L(t) += (1/p) * sum_{i,j} sx_i * sy_j * M[x_i * n + y_j]

x, y: sparse ternary codes (p of n positions, with signs) of h_L(t) and h_L(t-1) through fixed random
projections. Every entity's facts are one write, computed against the empty memory and stored as int32
fixed point, so a fork's memory is the integer sum of its writes and the merged memory is A + B.
Write kinds:

    adam   train the rows the entity's answer positions read (Adam, --steps, --lr), only the layers
           above L in the backward pass
    plain  no training: add the answer token's output-embedding direction (scaled to --alpha times
           the mean |h_L|) to the rows each answer position reads, with the key's signs

Reported: recall of each fork's facts (every answer token argmax-correct) with the empty memory,
fork A's, fork B's and the merged memory; each entity with only its own write; that merged - A is B
bit for bit; and the loss on general sentences with each memory (does the memory hurt other text?).

    uv run --with mlx-lm python -m phase2.memory_merge --model mlx-community/SmolLM2-135M-Instruct
    uv run --with mlx-lm python -m phase2.memory_merge --model tiny-random     # mechanics only
"""

import argparse
import json
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from phase2.ties_merge import RELATIONS, invent_names, make_facts

GENERAL = [
    "The sun rose over the hills and the birds began to sing.",
    "She opened the door, put down her bag and made a cup of tea.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "The children played in the park until it started to rain.",
    "He wrote a letter to his grandmother and walked to the post office.",
    "Paris is the capital of France and is known for the Eiffel Tower.",
    "The cat slept on the warm windowsill all afternoon.",
    "After dinner they went for a walk along the river.",
    "The library closes at eight o'clock on weekdays.",
    "A good night's sleep helps you think more clearly.",
    "The train was late, so she read a book on the platform.",
    "Farmers plant their crops in the spring and harvest them in the fall.",
]


# ---------------------------------------------------------------- backbones


class Backbone:
    """A frozen mlx-lm decoder (model.model.{embed_tokens, layers, norm}) split after layer L."""

    def __init__(self, model, layer):
        from mlx_lm.models.base import create_attention_mask

        self.mask = create_attention_mask
        self.model, self.inner = model, model.model
        self.layers = self.inner.layers
        self.layer = len(self.layers) // 2 if layer is None else layer
        if not 0 <= self.layer < len(self.layers) - 1:
            raise ValueError(f"--layer must be in 0..{len(self.layers) - 2}")
        model.freeze()

    def head_weight(self):
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head.weight
        return self.inner.embed_tokens.weight

    def lower(self, x):
        h = self.inner.embed_tokens(x)
        mask = self.mask(h, None)
        for layer in self.layers[: self.layer + 1]:
            h = layer(h, mask)
        return h

    def upper(self, h):
        mask = self.mask(h, None)
        for layer in self.layers[self.layer + 1 :]:
            h = layer(h, mask)
        h = self.inner.norm(h)
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head(h)
        return self.inner.embed_tokens.as_linear(h)


class Tok:
    """Encodes a prompt (with the model's BOS, if any) and continuations (without)."""

    def __init__(self, tokenizer):
        self.t = tokenizer

    def prompt(self, text):
        return list(self.t.encode(text))

    def cont(self, text):
        return list(self.t.encode(text, add_special_tokens=False))


def tiny_random(words):
    """A randomly initialized 4-layer Llama and a word-level tokenizer: checks the mechanics, means nothing."""
    from mlx_lm.models import llama
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<s>": 0, "[UNK]": 1}
    for w in words:
        vocab.setdefault(w, len(vocab))
    wl = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    wl.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    class T:
        def encode(self, text, add_special_tokens=True):
            return ([0] if add_special_tokens else []) + wl.encode(text).ids

    args = llama.ModelArgs(model_type="llama", hidden_size=128, num_hidden_layers=4, intermediate_size=256,
                           num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-5,
                           vocab_size=len(vocab), tie_word_embeddings=True)
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model, T()


# ---------------------------------------------------------------- memory


class Keys:
    def __init__(self, dim, n, p, seed=1):
        rng = np.random.default_rng(seed)
        self.n, self.p = n, p
        self.Px = mx.array(rng.standard_normal((dim, n)).astype(np.float32) / np.sqrt(dim))
        self.Py = mx.array(rng.standard_normal((dim, n)).astype(np.float32) / np.sqrt(dim))

    def _code(self, h, P):
        z = mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6) @ P
        pos = mx.argpartition(-mx.abs(z), kth=self.p - 1, axis=-1)[..., : self.p]
        return pos, mx.sign(mx.take_along_axis(z, pos, axis=-1))

    def __call__(self, h):
        hp = mx.concatenate([h[:, :1], h[:, :-1]], axis=1)
        px, sx = self._code(h, self.Px)
        py, sy = self._code(hp, self.Py)
        B, T, p = px.shape
        idx = (px[..., :, None] * self.n + py[..., None, :]).reshape(B, T, p * p).astype(mx.int32)
        w = (sx[..., :, None] * sy[..., None, :]).reshape(B, T, p * p)
        return idx, w


class Batch:
    """Facts as padded rows: the frozen layer-L states, keys, and the answer-predicting positions."""

    def __init__(self, bb, keys, tok, facts):
        rows, pos, tgt = [], [], []
        for prompt, value in facts:
            pr, v = tok.prompt(prompt), tok.cont(" " + value)
            rows.append(pr + v)
            pos += [(len(rows) - 1, len(pr) - 1 + j) for j in range(len(v))]
            tgt += v
        T = max(map(len, rows))
        x = np.zeros((len(rows), T), np.int32)
        valid = np.zeros((len(rows), T), np.float32)
        for r, s in enumerate(rows):
            x[r, : len(s)], valid[r, : len(s)] = s, 1
        self.n_facts = len(facts)
        self.fact_of = np.array([r for r, _ in pos])
        self.flat = mx.array(np.array([r * T + t for r, t in pos], np.int32))
        self.tgt = mx.array(np.array(tgt, np.int32))
        self.h = mx.stop_gradient(bb.lower(mx.array(x)))
        self.idx, w = keys(self.h)
        self.w = w * mx.array(valid)[..., None]
        self.T = T
        mx.eval(self.h, self.idx, self.w)

    def answer_keys(self):
        """(rows, signs) read at each answer-predicting position."""
        P = self.idx.shape[-1]
        return (np.array(self.idx).reshape(-1, P)[np.array(self.flat)],
                np.array(self.w).reshape(-1, P)[np.array(self.flat)])


def read(table, b, scale):
    return scale * (b.w[..., None] * table[b.idx]).sum(axis=-2)


def answer_logits(bb, b, r):
    out = bb.upper(b.h + r.astype(b.h.dtype))
    return out.reshape(-1, out.shape[-1])[b.flat].astype(mx.float32)


def write_adam(bb, b, scale, steps, lr, F):
    idx = np.array(b.idx)
    rows = np.unique(idx[np.array(b.w) != 0])
    local = mx.array(np.searchsorted(rows, idx).clip(0, len(rows) - 1).astype(np.int32))
    params = {"W": mx.zeros((len(rows), b.h.shape[-1]))}
    opt = optim.Adam(learning_rate=lr)

    def loss(params):
        r = scale * (b.w[..., None] * params["W"][local]).sum(axis=-2)
        return nn.losses.cross_entropy(answer_logits(bb, b, r), b.tgt, reduction="mean")

    vg = mx.value_and_grad(loss)
    for _ in range(steps):
        _, g = vg(params)
        params = opt.apply_gradients(g, params)
        mx.eval(params, opt.state)
    return rows, quantize(np.array(params["W"]), F)


def write_plain(bb, b, scale, alpha, h_norm, F):
    """C += x (x) y (x) z with z the answer token's output-embedding direction, |z| = alpha * h_norm, split
    so that a clean read of the key returns z."""
    E = np.array(bb.head_weight().astype(mx.float32))
    rows_k, signs_k = b.answer_keys()
    P = rows_k.shape[1]
    acc = {}
    for rows, signs, t in zip(rows_k, signs_k, np.array(b.tgt)):
        z = E[t] / np.linalg.norm(E[t]) * alpha * h_norm / (scale * P)
        for r, s in zip(rows, signs):
            acc[r] = acc.get(r, 0) + s * z
    rows = np.array(sorted(acc), dtype=np.int64)
    return rows, quantize(np.stack([acc[r] for r in rows]), F)


def quantize(values, F):
    q = np.rint(values.astype(np.float64) * (1 << F))
    if np.abs(q).max(initial=0) >= 2**31:
        raise OverflowError("a write does not fit int32 fixed point: lower --frac-bits")
    return q.astype(np.int32)


def memory(writes, n, dim):
    M = np.zeros((n * n, dim), np.int64)
    for rows, q in writes:
        M[rows] += q
    return M


def table(M, F):
    return mx.array((M / float(1 << F)).astype(np.float32))


def recall(bb, b, M, F, scale):
    lg = answer_logits(bb, b, read(table(M, F), b, scale))
    ok = np.array(lg.argmax(-1) == b.tgt)
    per_fact = np.ones(b.n_facts, bool)
    np.logical_and.at(per_fact, b.fact_of, ok)
    return float(per_fact.mean())


def general_loss(bb, keys, tok, M, F, scale):
    losses = []
    for s in GENERAL:
        ids = tok.prompt(s)
        x = mx.array([ids])
        h = bb.lower(x)
        idx, w = keys(h)
        r = scale * (w[..., None] * table(M, F)[idx]).sum(axis=-2)
        lg = bb.upper(h + r.astype(h.dtype))[0, :-1].astype(mx.float32)
        losses.append(nn.losses.cross_entropy(lg, mx.array(ids[1:]), reduction="mean").item())
    return float(np.mean(losses))


# ---------------------------------------------------------------- experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/SmolLM2-135M-Instruct",
                    help="an mlx-lm model (Hugging Face id or local path), or tiny-random")
    ap.add_argument("--layer", type=int, help="memory after this decoder layer (default: the middle)")
    ap.add_argument("--entities", type=int, default=50, help="invented names per fork, 4 facts each")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--write", default="adam,plain", help="comma-separated: adam, plain")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--alpha", type=float, default=4.0, help="plain writes: |z| in units of the mean |h_L|")
    ap.add_argument("--frac-bits", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    names = invent_names(2 * args.entities, rng)
    facts_a = make_facts(names[: args.entities], rng)
    facts_b = make_facts(names[args.entities :], rng)
    if args.model == "tiny-random":
        words = " ".join(p + " " + v for p, v in facts_a + facts_b) + " " + " ".join(GENERAL)
        model, tokenizer = tiny_random(words.split())
    else:
        from mlx_lm import load

        model, tokenizer = load(args.model)
    bb, tok = Backbone(model, args.layer), Tok(tokenizer)
    dim = bb.inner.embed_tokens.weight.shape[1]
    keys = Keys(dim, args.n, args.p, args.seed + 1)
    scale, F = 1.0 / args.p, args.frac_bits
    print(f"{args.model}: {len(bb.layers)} layers, dim {dim}, memory after layer {bb.layer}, "
          f"n={args.n} p={args.p} ({args.n ** 2} rows), {len(facts_a)} facts per fork")

    per_entity = lambda facts: [facts[i : i + len(RELATIONS)] for i in range(0, len(facts), len(RELATIONS))]
    ents_a = [Batch(bb, keys, tok, e) for e in per_entity(facts_a)]
    ents_b = [Batch(bb, keys, tok, e) for e in per_entity(facts_b)]
    ba, bb_ = Batch(bb, keys, tok, facts_a), Batch(bb, keys, tok, facts_b)
    h_norm = float(np.mean([np.linalg.norm(np.array(e.h.astype(mx.float32)), axis=-1).mean() for e in ents_a]))
    distinct = len({tuple(sorted(k)) for k in ba.answer_keys()[0]})
    print(f"distinct read keys at fork A's {len(ba.answer_keys()[0])} answer positions: {distinct}")

    results = {}
    for kind in args.write.split(","):
        t0 = time.perf_counter()
        if kind == "adam":
            fn = lambda e: write_adam(bb, e, scale, args.steps, args.lr, F)
        elif kind == "plain":
            fn = lambda e: write_plain(bb, e, scale, args.alpha, h_norm, F)
        else:
            raise ValueError(kind)
        wa, wb = [fn(e) for e in ents_a], [fn(e) for e in ents_b]
        MA, MB = memory(wa, args.n, dim), memory(wb, args.n, dim)
        empty = np.zeros_like(MA)
        solo = []
        for e, (rows, q) in zip(ents_a, wa):
            M = np.zeros_like(MA)
            M[rows] += q
            solo.append(recall(bb, e, M, F, scale))
        rows_a = set(np.concatenate([r for r, _ in wa]).tolist())
        rows_b = set(np.concatenate([r for r, _ in wb]).tolist())
        res = dict(seconds=round(time.perf_counter() - t0, 1), solo=float(np.mean(solo)),
                   rows_a=len(rows_a), rows_b=len(rows_b), rows_shared=len(rows_a & rows_b),
                   exact=bool(np.array_equal(MA + MB - MA, MB)))
        print(f"\n== {kind} writes ({res['seconds']}s): each entity with only its own write: recall "
              f"{res['solo']:.1%}; rows A {res['rows_a']} B {res['rows_b']} shared {res['rows_shared']}; "
              f"merged - A == B bit for bit: {res['exact']}")
        print("| memory | recall A | recall B | general loss |\n|---|---|---|---|")
        for label, M in [("empty (the frozen model)", empty), ("A", MA), ("B", MB), ("merged A + B", MA + MB)]:
            ra, rb = recall(bb, ba, M, F, scale), recall(bb, bb_, M, F, scale)
            gl = general_loss(bb, keys, tok, M, F, scale)
            res[label] = dict(recall_a=ra, recall_b=rb, general_loss=gl)
            print(f"| {label} | {ra:.1%} | {rb:.1%} | {gl:.3f} |")
        results[kind] = res
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(args=vars(args), results=results), f, indent=2)


if __name__ == "__main__":
    main()
