"""Sequential edits at scale: the cube as a growing fact store (docs/fact_editing.md, "Sequential edits at scale").

    uv run python -m edit.run_sequential [CKPT] --config L8 [--n 1000] [--log runs/fact-edit/sequential.jsonl]

Facts: the 15 real counterfacts (Italy -> Paris, ...; Chile -> Vienna, ...) first, then made-up countries -> made-up
cities (`generated`, deterministic). Written by rome at the subject's last token in batches of --batch (10) on top
of each other, each batch's v* optimized on the model as edited so far. After stages (10, 30, 100, 300, 1000):
  retention   exact / paraphrase success of every earlier edit (a deterministic sample of --sample past 300, with
              the first batch always in it; `first` = the first batch alone: the oldest edits; `last` = the batch
              just written; `ok` = (index, exact success) of the sample and the last batch: retention by age)
  real        real facts not edited (16 neighbors + 10 more capitals the model knows): still answered correctly,
              as a fraction of those the unedited model got right; bleed: neighbors now answering an edited target
  unrel KL, and held-out loss on data/mix and data/sft-mix (edit.evaluate.heldout)
Configs: the layers (8, or 4 6 8: MEMIT's spreading) and, with `+keys`, the earlier batches' keys kept in the
solve (their K^T K added to the normal matrix: the new write leaves the old keys' outputs as they are).
Stops when retention of the sample drops below --stop.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __main__ as E, core, evaluate as EV, facts as FS, model as M
from .night import bracket

CKPT = "runs/mix-d768-l12-v3-decay100m/step_268556"
CONFIGS = {"L8": dict(layers=[8], keys=False), "L8+keys": dict(layers=[8], keys=True),
           "L468": dict(layers=[4, 6, 8], keys=False), "L468+keys": dict(layers=[4, 6, 8], keys=True)}
STAGES = [10, 30, 100, 300, 1000]
COUNTER2 = [("Chile", "Vienna"), ("Iran", "Lisbon"), ("Turkey", "Athens"), ("Belgium", "Warsaw"),
            ("Argentina", "Nairobi")]

ON = ["Bel", "Cor", "Dra", "Fen", "Gal", "Hal", "Ist", "Jor", "Kar", "Lun", "Mor", "Nev", "Ost", "Par", "Quel", "Ros",
      "Sar", "Tal", "Ur", "Val", "Wen", "Xan", "Yor", "Zel", "Am", "Bra", "Cel", "Dor", "Esk", "Fal"]
MID = ["a", "e", "i", "o", "u", "ar", "en", "il", "or", "un", "ath", "eth", "ov", "im", "an"]
CEND = ["ia", "land", "stan", "ora", "enia", "avia", "aria", "ovia", "esh", "mark"]
TEND = ["burg", "ford", "ton", "haven", "mouth", "port", "wick", "dale", "grad", "holm", "field", "bridge", "minster",
        "ville", "stead"]


def generated(n, seed=0):
    """n made-up (country, city) pairs, deterministic, all names distinct."""
    rng = np.random.default_rng(seed)
    seen = {s for s, _ in FS.FAKE} | {t for _, t in FS.FAKE}
    out = []
    while len(out) < n:
        c = rng.choice(ON) + rng.choice(MID) + rng.choice(CEND)
        t = rng.choice(ON) + rng.choice(MID) + rng.choice(TEND)
        c, t = str(c), str(t)
        if c in seen or t in seen:
            continue
        seen |= {c, t}
        out.append((c, t))
    return out


SYL = ["ka", "ro", "vel", "dun", "mi", "tor", "sa", "len", "bri", "gon", "ul", "fe", "zar", "ni", "qua", "do",
       "rek", "pi", "lom", "she", "va", "tu", "ber", "go", "xi", "mon", "che", "ras", "il", "po", "dra", "ke", "lu",
       "wen", "or", "fi", "sto", "ya", "bel", "nu", "cra", "hi", "mur", "te", "jo", "pra", "al", "zo", "vin", "e"]


def generated_unique(n, tok, seed=0):
    """n made-up (country, city) pairs whose subjects' last tokens (the key position) are all distinct and distinct
    from every real country's in edit/facts.py: a 1-2 syllable stem + a word-piece token of the vocabulary (3-7
    lowercase letters, e.g. "Kavel" + "oslav"), kept when the piece is the name's last token in the prompt."""
    import re
    rng = np.random.default_rng(seed)
    pieces = sorted(t for t in tok.tok.get_vocab() if re.fullmatch("[a-z]{3,7}", t))

    def last(name):
        return ([0] + tok.encode(f"The capital of {name}"))[-1]
    taken = {last(c) for c, _ in FS.REAL + FS.NEIGHBORS + list(FS.COUNTER) + COUNTER2}
    names = set()
    out = []
    while len(out) < n:
        p = str(rng.choice(pieces))
        c = "".join(rng.choice(SYL, rng.integers(1, 3))).capitalize() + p
        t = "".join(rng.choice(SYL, rng.integers(2, 4))).capitalize() + str(rng.choice(TEND))
        k = last(c)
        if c in names or t in names or k in taken or tok.decode([k]) != p:
            continue
        taken.add(k)
        names |= {c, t}
        out.append((c, t))
    return out


def fact_list(n, tok=None):
    """The real counterfacts, then generated facts: with tok, generated_unique (distinct subject keys); without,
    `generated` (whose names end in 10 shared suffixes: "-ia", "-land", ...: the same last token, i.e. the same key
    position token, for many subjects)."""
    real = list(FS.COUNTER) + COUNTER2
    gen = generated_unique(n - len(real), tok) if tok is not None else generated(n - len(real))
    return [FS.make(s, t) for s, t in real + gen][:n]


def real_facts():
    """Real facts outside every edit: the 16 neighbors and REAL[10:20] (Kenya ... Finland)."""
    return FS.neighbors() + [FS.make(s, t) for s, t in FS.REAL[10:20]]


def sample(facts, k, first):
    if len(facts) <= k:
        return facts
    idx = sorted(set(range(first)) | set(np.linspace(0, len(facts) - 1, k - first).round().astype(int).tolist()))
    return [facts[i] for i in idx]


def stage_row(ctx, par, past, batch, k, real, known0):
    """The retention measures of the edits `past` (in write order, in batches of `batch`) on the exact integer model
    par, k of them sampled (the first batch always), and the real facts outside the edits (known0: those the unedited
    model got right)."""
    n_done = len(past)
    S = sample(past, k, min(batch, n_done))
    r = EV.evaluate(ctx.base, par, S, chat=False, bleed_facts=past)
    ids = sorted(set(sample(list(range(n_done)), k, min(batch, n_done))) | set(range(max(0, n_done - batch), n_done)))
    sc = EV.target_scores(ctx.cfg, par, ctx.tok, [(past[i]["prompt"], past[i]) for i in ids])
    ok = {i: bool(s[0]) for i, s in zip(ids, sc)}
    first = [ok[i] for i in range(min(batch, n_done))]
    last = [ok[i] for i in range(max(0, n_done - batch), n_done)]
    rr = EV.target_scores(ctx.cfg, par, ctx.tok, [(f["prompt"], f) for f in real])
    row = dict(n=n_done, sampled=len(S), exact=r["exact"], para=r["para"], first=float(np.mean(first)),
               last=float(np.mean(last)), ok=sorted(ok.items()),
               real_kept=float(np.mean([s[0] for s, k0 in zip(rr, known0) if k0])), real_known0=int(sum(known0)),
               nbr_bleed=r["nbr_bleed"], nbr_same=r["nbr_same"], unrel_kl=r["unrel_kl"], unrel_same=r["unrel_same"])
    row.update({x: r[x] for x in r if x.endswith(("_true", "_true0", "_kl", "_dlogp", "_pref", "_pref0"))})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--config", default="L8", choices=sorted(CONFIGS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shared-suffix", action="store_true", help="the generated names of `generated` (shared last "
                    "tokens) instead of generated_unique")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--stages", type=int, nargs="+", default=STAGES)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--headroom", type=float, default=0.875)
    ap.add_argument("--stop", type=float, default=0.1, help="stop when sample retention falls below this")
    ap.add_argument("--no-heldout", action="store_true")
    ap.add_argument("--seg-min", type=float, default=20.0, help="minutes of writes per GPU bracket")
    ap.add_argument("--log", default="runs/fact-edit/sequential.jsonl")
    ap.add_argument("--out", default="runs/fact-edit/tmp-seq")
    a = ap.parse_args()
    mx.set_memory_limit(5 << 30)
    cf = CONFIGS[a.config]
    layers = cf["layers"]
    from chat.prompts import Tokenizer
    facts = fact_list(a.n, None if a.shared_suffix else Tokenizer(M.tokenizer_path(a.ckpt)))
    name = a.config + (" shared-suffix" if a.shared_suffix else "")
    stages = [s for s in a.stages if s <= a.n]
    real = real_facts()
    with bracket(f"sequential {a.config}: baseline"):
        ctx = E.Context(a.ckpt, chat=False)
        mom = {l: ctx.moment(l) for l in layers}
        r0 = EV.target_scores(ctx.cfg, ctx.base.par, ctx.tok, [(f["prompt"], f) for f in real])
    known0 = [s[0] for s in r0]
    F2 = ctx.fm.F ** 2
    prior = {l: np.zeros((F2, F2)) for l in layers} if cf["keys"] else None
    par = ctx.base.par
    n_done, t_write, rescaled = 0, 0.0, 0
    silent = lambda s: None  # noqa: E731
    while n_done < len(facts):
        seg_end = next(s for s in stages + [len(facts)] if s > n_done)
        with bracket(f"sequential {a.config}: writes {n_done}..{seg_end}"):
            t_seg = time.time()
            while n_done < seg_end and time.time() - t_seg < a.seg_min * 60:
                chunk = facts[n_done:min(n_done + a.batch, seg_end)]
                t0 = time.time()
                keys = {}
                d = core.edit_rome(ctx.fm, ctx.tok, chunk, layers, "subject", a.lam, mom, log=silent, prior=prior,
                                   keys=keys)
                par, st = M.apply_delta(par, d, rescale=True, headroom=a.headroom)
                ctx.fm.set_cubes(par, layers)
                rescaled += sum(v["rescaled"] for v in st.values())
                if prior is not None:
                    for l in layers:
                        prior[l] += keys[l].T @ keys[l]
                n_done += len(chunk)
                t_write += time.time() - t0
            print(f"[{a.config}] {n_done} written ({t_write:.0f} s)", flush=True)
        if n_done not in stages and n_done < len(facts):
            continue
        with bracket(f"sequential {a.config}: evaluate at {n_done}"):
            row = dict(config=name, layers=layers, keys=cf["keys"],
                       **stage_row(ctx, par, facts[:n_done], a.batch, a.sample, real, known0),
                       rescaled=rescaled, write_s=round(t_write, 1),
                       w8_changed=int(sum((M.H.w8(par[f"{l}.C"]) != M.H.w8(ctx.base.par[f"{l}.C"])).sum()
                                          for l in layers)),
                       e_growth=float(max((par[f"{l}.C.e"] / ctx.base.par[f"{l}.C.e"]).max() for l in layers)))
            if not a.no_heldout:
                dst = Path(a.out) / a.config / ctx.ckpt.name
                M.save_checkpoint(ctx.ckpt, dst, par, layers)
                row["mix_loss"] = EV.heldout(dst, "data/mix")
                row["sft_loss"] = EV.heldout(dst, "data/sft-mix")
        print(json.dumps(row), flush=True)
        with open(a.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        if row["exact"] < a.stop:
            print(f"[{a.config}] retention {row['exact']:.2f} < {a.stop}: stop")
            break


if __name__ == "__main__":
    main()
