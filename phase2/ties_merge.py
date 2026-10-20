"""Branch-train-merge for latent-free ternary models: TIES-merge forks on their trits.

Can two forks of one ternary base, each fine-tuned on different facts, be merged into
one model that knows both? Procedure:

    base   latent-free ternary model trained on general text
    fork A base fine-tuned on general text + facts about entity set A
    fork B the same with a disjoint entity set B
    joint  base fine-tuned on facts A + B for the steps of both forks (the upper bound)
    merge  A and B combined with each method below, then optionally a short heal:
           fine-tuning on general text only, so whatever facts survive come from the merge

Merge methods (trits = BitLinear codes in {-1, 0, +1}; floats = embeddings, norms and
the per-tensor BitLinear scales):

    avg     average the dequantized weights (codes * scale) of the forks and
            re-ternarize with absmean: the naive merge, ignores the base
    task    task arithmetic: base + sum of fork deltas, trits rounded and clipped
    ties    TIES (Yadav et al. 2023) on deltas from the base. Floats: keep the top
            `density` fraction of each delta by magnitude, elect a sign per weight
            from the sum of the kept deltas, average the deltas that agree with it.
            Trits: a delta is in {-2..2} and already sparse, so no trimming; the sign
            is elected by the summed deltas (`--elect sum`) or by a majority vote of
            the forks that moved the weight (`--elect count`), the agreeing deltas
            are averaged, and base + delta is rounded (half away from 0) and clipped.
            A tie (the forks moved the trit equally far in opposite directions) keeps
            the base trit.

Facts are templated sentences about invented names ("Zubor likes to eat cake"), so
whether a model knows them is measured directly: recall = all value tokens argmax-correct
after the prompt, plus the mean NLL of the value tokens.

With data/tokenizer.json, data/train.bin and data/valid.bin (python -m phase0.data) the
general text is TinyStories; otherwise (or with --synthetic) it is a small generated
corpus with a word-level tokenizer, enough to check the pipeline end to end on a CPU.

    uv run python -m phase2.ties_merge --name tm-smoke --synthetic
    uv run python -m phase2.ties_merge --name tm-small --preset small --base-steps 4000 \\
        --fork-steps 1500 --heal-steps 300
"""

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from tokenizers import Tokenizer, models, pre_tokenizers

from ternary.corpus import DATA_DIR, EOT, TokenStream
from phase0.model import PRESETS, ModelConfig, Transformer, loss_fn, ternary_codes
from phase0.train import RUNS, RUNS_DIR, make_optimizer

SIZES = dict(PRESETS, tiny=dict(dim=64, n_layers=2, n_heads=2, ffn_dim=176), small=dict(dim=256, n_layers=4, n_heads=4, ffn_dim=704))

# ---------------------------------------------------------------- facts

RELATIONS = [  # (prompt template, values); values are common TinyStories words
    ("The favorite color of {} is", "red blue green yellow pink purple orange brown black white"),
    ("The pet of {} is a", "dog cat bird fish frog duck horse bunny bear lion"),
    ("{} likes to eat", "apples cake pizza soup bread cookies carrots rice honey cheese"),
    ("{} lives near the", "park forest beach farm city garden hill lake town castle"),
]
ONSETS = "b d f g k l m n p r s t v z".split()
VOWELS = "a e i o u".split()


def invent_names(n, rng):
    """n distinct pronounceable names (CVCVC), e.g. Zubor."""
    names = set()
    while len(names) < n:
        s = "".join(rng.choice(ONSETS) + rng.choice(VOWELS) for _ in range(2)) + rng.choice(ONSETS)
        names.add(s.capitalize())
    return list(rng.permutation(sorted(names)))


def make_facts(names, rng):
    """One fact per (name, relation): (prompt text, value word)."""
    facts = []
    for name in names:
        for template, values in RELATIONS:
            facts.append((template.format(name), rng.choice(values.split())))
    return facts


class Facts:
    """Facts encoded as [EOT] + prompt, value tokens, end tokens; packed into rows for training."""

    def __init__(self, facts, tok):
        self.eot = tok.token_to_id(EOT)
        self.items = [(tok.encode(p).ids, tok.encode(" " + v).ids, tok.encode(" .").ids) for p, v in facts]

    def sample(self, rng, n_rows, seq_len):
        rows = np.empty((n_rows, seq_len + 1), np.int32)
        for r in range(n_rows):
            ids = []
            while len(ids) < seq_len + 1:
                p, v, e = self.items[rng.integers(len(self.items))]
                ids += [self.eot, *p, *v, *e]
            rows[r] = ids[: seq_len + 1]
        return rows

    def evaluate(self, model, batch=256):
        """(recall, mean NLL of the value tokens)."""
        correct, nll, n_tok = 0, 0.0, 0
        for i in range(0, len(self.items), batch):
            chunk = self.items[i : i + batch]
            seqs = [[self.eot, *p, *v] for p, v, _ in chunk]
            width = max(map(len, seqs))
            x = mx.array([s + [self.eot] * (width - len(s)) for s in seqs])
            logp = nn.log_softmax(model(x), axis=-1)
            mx.eval(logp)
            logp = np.array(logp)
            for row, (p, v, _) in zip(logp, chunk):
                pos = np.arange(len(p), len(p) + len(v))  # logits at pos predict token pos + 1
                correct += bool(np.all(row[pos].argmax(-1) == v))
                nll -= row[pos, v].sum()
                n_tok += len(v)
        return correct / len(self.items), float(nll / n_tok)


# ---------------------------------------------------------------- general text


class ArrayStream(TokenStream):
    def __init__(self, tokens):
        self.tokens = tokens


COMMON_NAMES = "Tom Lily Ben Mia Sam Anna Max Lucy Tim Sue".split()
ADJS = "big small happy sad little old new kind brave shy".split()
VERBS = "saw found liked helped chased hugged met followed".split()
OBJECTS = "ball box tree house boat hat toy book kite cup".split()


def synthetic_sentence(rng):
    pick = lambda words: words[rng.integers(len(words))]
    kind = rng.integers(4)
    if kind == 0:
        template, values = RELATIONS[rng.integers(len(RELATIONS))]
        return f"{template.format(pick(COMMON_NAMES))} {pick(values.split())} ."
    animals, places = RELATIONS[1][1].split(), RELATIONS[3][1].split()
    if kind == 1:
        return f"the {pick(ADJS)} {pick(animals)} {pick(VERBS)} the {pick(OBJECTS)} ."
    if kind == 2:
        return f"{pick(COMMON_NAMES)} went to the {pick(places)} with the {pick(ADJS)} {pick(animals)} ."
    return f"{pick(COMMON_NAMES)} ate {pick(RELATIONS[2][1].split())} and {pick(VERBS)} a {pick(OBJECTS)} ."


def synthetic_corpus(n_tokens, rng):
    words = []
    while len(words) < n_tokens:
        for _ in range(rng.integers(3, 8)):
            words += synthetic_sentence(rng).split()
        words.append(EOT)
    return words


def word_tokenizer(texts):
    vocab = {EOT: 0, "[UNK]": 1}
    for w in (w for t in texts for w in t.split()):
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


def load_text(names, args, rng):
    """(tokenizer, train stream, valid stream)."""
    if not args.synthetic and all((DATA_DIR / f).exists() for f in ("tokenizer.json", "train.bin", "valid.bin")):
        return Tokenizer.from_file(str(DATA_DIR / "tokenizer.json")), TokenStream("train"), TokenStream("valid")
    print("data/ has no TinyStories tokens: using the synthetic corpus")
    train, valid = synthetic_corpus(2_000_000, rng), synthetic_corpus(100_000, rng)
    tok = word_tokenizer([" ".join(train + valid), " ".join(names), " ."])
    to_ids = lambda words: np.array([tok.token_to_id(w) for w in words], np.uint16)
    return tok, ArrayStream(to_ids(train)), ArrayStream(to_ids(valid))


# ---------------------------------------------------------------- training


def build(cfg, params=None):
    model = Transformer(cfg)
    if params is not None:
        model.update(tree_unflatten(list(params.items())))
    mx.eval(model.parameters())
    return model


def flat(model):
    return dict(tree_flatten(model.parameters()))


def train(cfg, params, spec, next_batch, steps, label, log_every=100, freeze_embed=False, mask=None):
    """Fine-tune (or train from init if params is None) with fresh latent-free optimizer state.
    mask: {trit key: bool array}; trits outside it are held at their starting values."""
    model = build(cfg, params)
    hold = {k: (mx.array(m), params[k]) for k, m in mask.items()} if mask else {}
    if freeze_embed:
        model.embed.freeze()
    opt = make_optimizer(spec, steps, max(1, steps // 10), model)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        grads, _ = mlx_optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    t0, recent = time.perf_counter(), []
    for i in range(1, steps + 1):
        loss = step(*next_batch())
        mx.eval(loss, state)
        if hold:
            cur = dict(tree_flatten(model.parameters()))
            model.update(tree_unflatten([(k, mx.where(m, cur[k], v)) for k, (m, v) in hold.items()]))
            mx.eval(model.parameters())
        recent.append(loss.item())
        if i % log_every == 0 or i == steps:
            print(f"  {label} step {i:5d} | loss {np.mean(recent):.4f} | {time.perf_counter() - t0:.0f}s")
            recent = []
    return flat(model)


def batches(rng, general, facts, args, fact_frac):
    n_fact = round(args.batch_size * fact_frac) if facts else 0

    def next_batch():
        rows = []
        if n_fact < args.batch_size:
            starts = rng.integers(0, len(general) - args.seq_len - 1, size=args.batch_size - n_fact)
            rows.append(general.tokens[starts[:, None] + np.arange(args.seq_len + 1)].astype(np.int32))
        if n_fact:
            rows.append(facts.sample(rng, n_fact, args.seq_len))
        w = np.concatenate(rows)
        return mx.array(w[:, :-1]), mx.array(w[:, 1:])

    return next_batch


# ---------------------------------------------------------------- merging


def round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def trim(d, density):
    """Zero all but the top `density` fraction of |d|."""
    if density >= 1 or d.size == 0:
        return d
    k = max(1, int(round(density * d.size)))
    cutoff = np.partition(np.abs(d).ravel(), d.size - k)[d.size - k]
    return np.where(np.abs(d) >= cutoff, d, 0)


def ties_delta(deltas, elect="sum"):
    """Elect a sign per weight and average the deltas that agree with it (0 where none do)."""
    deltas = np.stack(deltas)
    votes = deltas if elect == "sum" else np.sign(deltas)
    sign = np.sign(votes.sum(0))
    agree = (np.sign(deltas) == sign) & (deltas != 0)
    return (deltas * agree).sum(0) / np.maximum(agree.sum(0), 1)


def merge(base, forks, trit_keys, method, density=0.2, elect="sum", lam=1.0):
    """Merge flat parameter dicts (numpy). Trit tensors stay in {-1, 0, +1}.

    `method` is one method for all tensors, or "TRIT/FLOAT" to merge the trit codes and the
    float tensors differently. Methods: avg, task, ties (ties@D trims float deltas to density
    D instead of `density`), a (take the first fork's tensor), base (keep the base's).
    Trit "avg" re-ternarizes the averaged dequantized weights, so it also sets the scales.
    """
    trit_m, _, float_m = method.partition("/")
    float_m = float_m or trit_m
    out = {}
    for k, b in base.items():
        fs = [f[k] for f in forks]
        trit = k in trit_keys
        name, _, d = (trit_m if trit else float_m).partition("@")
        if name == "a":
            out[k] = fs[0]
        elif name == "base":
            out[k] = b
        elif name == "avg":
            if trit:
                continue  # done with its scale below
            out[k] = np.mean(fs, axis=0)
        elif name == "task":
            out[k] = b + lam * sum(f - b for f in fs)
        elif name == "ties":
            ds = [f - b for f in fs] if trit else [trim(f - b, float(d) if d else density) for f in fs]
            out[k] = b + lam * ties_delta(ds, elect)
        else:
            raise ValueError(method)
        if trit:
            out[k] = np.clip(round_half_away(out[k]), -1, 1)
    if trit_m == "avg":
        for k in trit_keys:
            s = k.removesuffix(".weight") + ".scale"
            w = np.mean([f[k] * f[s] for f in forks], axis=0)
            codes, scale = ternary_codes(mx.array(w))
            out[k], out[s] = np.array(codes), np.array(scale).reshape(1)
    return out


def trit_stats(base, forks, trit_keys):
    """How the forks moved the trits: fraction changed per fork, both changed, and disagreeing."""
    n = sum(base[k].size for k in trit_keys)
    moved = [sum(int((f[k] != base[k]).sum()) for k in trit_keys) / n for f in forks]
    both = sum(int(np.logical_and.reduce([f[k] != base[k] for f in forks]).sum()) for k in trit_keys) / n
    conflict = sum(int(((forks[0][k] != base[k]) & (forks[1][k] != base[k]) & (forks[0][k] != forks[1][k])).sum())
                   for k in trit_keys) / n
    return dict(moved=moved, both_moved=both, conflict=conflict)


# ---------------------------------------------------------------- experiment


def to_np(params):
    return {k: np.array(v) for k, v in params.items()}


def to_mx(params):
    return {k: mx.array(v) for k, v in params.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="ties-merge")
    p.add_argument("--preset", default="smoke", choices=SIZES)
    p.add_argument("--synthetic", action="store_true", help="use the synthetic corpus even if TinyStories exists")
    p.add_argument("--entities", type=int, default=50, help="invented names per fork (x4 facts each)")
    p.add_argument("--base-steps", type=int, default=1500)
    p.add_argument("--fork-steps", type=int, default=1000)
    p.add_argument("--heal-steps", type=int, default=200)
    p.add_argument("--fact-frac", type=float, default=0.5, help="fraction of fine-tuning rows that are facts")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--eval-tokens", type=int, default=1 << 17)
    p.add_argument("--density", type=float, default=0.2, help="TIES trimming density for float deltas")
    p.add_argument("--elect", default="sum", choices=["sum", "count"])
    p.add_argument("--compute-dtype", default="float32", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", default="avg,task,ties",
                   help="comma-separated merge methods, TRIT/FLOAT for different ones (see merge())")
    p.add_argument("--reuse", action="store_true",
                   help="load base, forks and joint from runs/<name>/*.safetensors where present")
    p.add_argument("--freeze-embed", action="store_true",
                   help="forks, joint and heals keep the base's (tied) embedding: the forks share it exactly")
    p.add_argument("--distinct-names", action="store_true",
                   help="before forking, give the invented names random embeddings at the norm of the other "
                        "tokens (the base never saw them as inputs; its tied head makes their rows ~identical)")
    p.add_argument("--partition", action="store_true",
                   help="fork A may only move a random half of the trits, fork B only the other half: "
                        "the forks' trit deltas are disjoint and merge exactly (task = ties = union)")
    p.add_argument("--skip-joint", action="store_true",
                   help="do not train the joint model (the upper bound; not needed to compare forks and merges)")
    p.add_argument("--base", help="load the base from this .safetensors instead of training it")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a ternary-latentfree setting, e.g. --set gamma=0.03 --set lr=3e-3")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    names = invent_names(2 * args.entities, rng)
    tok, general, valid = load_text(names, args, rng)
    facts_a = make_facts(names[: args.entities], rng)
    facts_b = make_facts(names[args.entities :], rng)
    fa, fb, fab = Facts(facts_a, tok), Facts(facts_b, tok), Facts(facts_a + facts_b, tok)

    spec = dict(RUNS["ternary-latentfree"])
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in spec:
            p.error(f"--set {key}: no setting {key!r} (has {', '.join(spec)})")
        spec[key] = type(spec[key])(value) if not isinstance(spec[key], bool) else value == "True"
    cfg = ModelConfig(**SIZES[args.preset], vocab_size=tok.get_vocab_size(), ternary=True, latent_free=True,
                      compute_dtype=args.compute_dtype)
    trit_keys = set(Transformer(cfg).ternary_weights())
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), spec=spec, model=vars(cfg)), indent=2))

    def general_loss(model):
        losses = [loss_fn(model, x, y).item() for x, y in valid.sequential(args.batch_size, args.seq_len, args.eval_tokens)]
        return float(np.mean(losses))

    results = {}

    def report(label, params):
        model = build(cfg, params)
        acc_a, nll_a = fa.evaluate(model)
        acc_b, nll_b = fb.evaluate(model)
        row = dict(general_loss=general_loss(model), recall_a=acc_a, recall_b=acc_b, nll_a=nll_a, nll_b=nll_b)
        results[label] = row
        print(f"{label:12s} | general {row['general_loss']:.4f} | recall A {acc_a:6.1%} B {acc_b:6.1%} "
              f"| nll A {nll_a:.3f} B {nll_b:.3f}")
        (out / "results.json").write_text(json.dumps(results, indent=2))

    def fine_tune(params, facts, steps, label, fact_frac=args.fact_frac, freeze_embed=args.freeze_embed, mask=None):
        return train(cfg, params, spec, batches(rng, general, facts, args, fact_frac), steps, label,
                     freeze_embed=freeze_embed, mask=mask)

    halves = {}
    if args.partition:
        prng = np.random.default_rng(args.seed + 2)
        side = {k: prng.random(Transformer(cfg).ternary_weights()[k].shape) < 0.5 for k in sorted(trit_keys)}
        halves = {"a": side, "b": {k: ~m for k, m in side.items()}}

    print(f"{args.preset}: {len(facts_a)} facts per fork, vocab {tok.get_vocab_size()}")
    def stage(label, file, make):
        path = out / f"{file}.safetensors"
        if args.reuse and path.exists():
            params = dict(mx.load(str(path)))
        else:
            params = make()
            mx.save_safetensors(str(path), params)
        report(label, params)
        return params

    if args.base:
        base = dict(mx.load(args.base))
        report("base", base)
    else:
        base = stage("base", "base", lambda: fine_tune(None, None, args.base_steps, "base", freeze_embed=False))
    E = np.array(base["embed.weight"])
    ids = [tok.token_to_id(n) for n in names]
    V = E[ids] / np.linalg.norm(E[ids], axis=1, keepdims=True)
    print(f"name embeddings: mean cosine {np.mean((V @ V.T)[np.triu_indices(len(ids), 1)]):.3f}")
    if args.distinct_names:
        others = np.setdiff1d(np.arange(len(E)), ids)
        v = np.random.default_rng(args.seed + 1).standard_normal((len(ids), E.shape[1]))
        E[ids] = v / np.linalg.norm(v, axis=1, keepdims=True) * np.linalg.norm(E[others], axis=1).mean()
        base = dict(base, **{"embed.weight": mx.array(E.astype(np.float32))})
        report("base, names", base)
    fork_a = stage("fork A", "fork_a", lambda: fine_tune(base, fa, args.fork_steps, "fork A", mask=halves.get("a")))
    fork_b = stage("fork B", "fork_b", lambda: fine_tune(base, fb, args.fork_steps, "fork B", mask=halves.get("b")))
    if not args.skip_joint:
        stage("joint", "joint", lambda: fine_tune(base, fab, 2 * args.fork_steps, "joint"))

    nb, na_, nb_ = to_np(base), to_np(fork_a), to_np(fork_b)
    stats = trit_stats(nb, [na_, nb_], trit_keys)
    print(f"trits moved: A {stats['moved'][0]:.2%} B {stats['moved'][1]:.2%}, both {stats['both_moved']:.3%}, "
          f"conflicting {stats['conflict']:.3%}")
    for method in args.methods.split(","):
        merged = to_mx(merge(nb, [na_, nb_], trit_keys, method, args.density, args.elect))
        report(method, merged)
        if args.heal_steps:
            report(method + "+heal", fine_tune(merged, None, args.heal_steps, method + " heal", fact_frac=0))

    summary = dict(trit_stats=stats, results=results)
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    lines = ["| model | general loss | recall A | recall B | NLL A | NLL B |", "|---|---|---|---|---|---|"]
    for label, r in results.items():
        lines.append(f"| {label} | {r['general_loss']:.4f} | {r['recall_a']:.1%} | {r['recall_b']:.1%} "
                     f"| {r['nll_a']:.3f} | {r['nll_b']:.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
