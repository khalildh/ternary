"""TOFU with a triadic memory on a frozen LLM: exact unlearning (independent writes) against approximate
unlearning (sequential writes + subtract / gradient ascent / GradDiff / NPO), with a relearning attack.
See triadic/tofu/README.md.

    python -m triadic.tofu.run write --run runs/tofu/ind --mode independent
    python -m triadic.tofu.run write --run runs/tofu/seq --mode sequential
    python -m triadic.tofu.run write --run runs/tofu/seq-retain --mode sequential --exclude forget10
    python -m triadic.tofu.run eval --run runs/tofu/ind --forget forget10
    python -m triadic.tofu.run eval --run runs/tofu/seq --forget forget10 --reference runs/tofu/seq-retain
    python -m triadic.tofu.run calibrate      # these metrics on OpenUnlearning's published checkpoints

`write` is resumable (one file per author under <run>/deltas); stop it and start it again.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from . import data, metrics
from .memory import Backbone, Batch, Keys, Memory, loss_with, quantize, read, write

DEFAULT_MODEL = "mlx-community/Llama-3.2-1B-Instruct-bf16"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup(cfg):
    model, tok = data.load_model(cfg["model"], cfg["seed"])
    layer = cfg["layer"] if cfg["layer"] is not None else len(model.model.layers) // 2
    bb = Backbone(model, layer)
    keys = Keys(bb.dim, cfg["n"], cfg["p"], cfg["seed"])
    return bb, keys, tok


def author_batch(bb, keys, tok, rows):
    tokens, loss, valid = data.qa_arrays(tok, [(r["question"], r["answer"]) for r in rows])
    return Batch(bb, keys, tokens, loss, valid)


def load_delta(run, a):
    z = np.load(Path(run) / "deltas" / f"author_{a:03d}.npz")
    return z["rows"], z["q"]


def write_order(cfg, n_authors):
    """Independent writes in dataset order; sequential ones in a seeded random order (TOFU's forget authors are
    the last ones in the dataset: written last, subtracting them would be exact)."""
    if cfg["mode"] == "independent":
        return list(range(n_authors))
    return [int(a) for a in np.random.default_rng(cfg["seed"]).permutation(n_authors)]


def memory_of(run, cfg, dim, authors):
    m = Memory(cfg["n"], dim, cfg["frac_bits"])
    for a in authors:
        m.add(*load_delta(run, a))
    return m


# ------------------------------------------------------------------ write


def cmd_write(args):
    run = Path(args.run)
    (run / "deltas").mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ("model", "mode", "layer", "n", "p", "steps", "lr", "seed", "frac_bits",
                                         "exclude", "data")}
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != cfg:
            raise SystemExit(f"{cfg_path} has a different configuration; use another --run\n{old}\n{cfg}")
    cfg_path.write_text(json.dumps(cfg, indent=1))
    bb, keys, tok = setup(cfg)
    scale = 1.0 / cfg["p"]
    full = data.load_config("full", cfg["data"])
    groups = data.authors(full)
    skip = set()
    if cfg["exclude"]:
        skip = set(data.forget_authors(full, data.load_config(data.forget_config(cfg["exclude"]), cfg["data"])))
    log(f"{len(groups)} authors, writing {len(groups) - len(skip)} ({cfg['mode']}), layer {bb.layer}, "
        f"n={cfg['n']} p={cfg['p']}: {cfg['n'] ** 2} rows x {bb.dim}")
    mem = Memory(cfg["n"], bb.dim, cfg["frac_bits"]) if cfg["mode"] == "sequential" else None
    with open(run / "log.jsonl", "a") as logf:
        for a in write_order(cfg, len(groups)):
            rows = groups[a]
            if a in skip:
                continue
            path = run / "deltas" / f"author_{a:03d}.npz"
            if path.exists():
                if mem is not None:
                    mem.add(*load_delta(run, a))
                continue
            t0 = time.time()
            b = author_batch(bb, keys, tok, rows)
            base = mem.table() if mem is not None else None
            r, vals, before, after = write(bb, b, scale, cfg["steps"], cfg["lr"], base_table=base)
            q = quantize(vals, cfg["frac_bits"])
            np.savez(path, rows=r, q=q, loss_before=before, loss_after=after)
            if mem is not None:
                mem.add(r, q)
            rec = {"author": a, "rows": int(len(r)), "loss_before": before, "loss_after": after, "s": time.time() - t0}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(f"author {a}: {len(r)} rows, answer loss {before:.3f} -> {after:.3f} ({rec['s']:.1f} s)")


# ------------------------------------------------------------------ approximate unlearning


def seq_logp(bb, batch, table, scale):
    logits = bb.upper(batch.h + read(table, batch.idx, batch.w, scale).astype(batch.h.dtype)).astype(mx.float32)
    lp = logits[:, :-1] - mx.logsumexp(logits[:, :-1], axis=-1, keepdims=True)
    lp = mx.take_along_axis(lp, batch.tokens[:, 1:, None], axis=-1)[..., 0]
    return (lp * batch.loss_mask[:, 1:].astype(mx.float32)).sum(axis=1)


def unlearn(bb, table, scale, forget_batches, retain_batches, method, epochs, lr, beta):
    """Approximate unlearning of the memory table (the backbone stays frozen): 'ga' (gradient ascent on the
    forget loss), 'graddiff' (+ descent on retain), 'npo' (negative preference optimization, Zhang et al.
    2024, reference = the memory before unlearning)."""
    params = {"M": table}
    opt = optim.Adam(learning_rate=lr)
    ref = [mx.stop_gradient(seq_logp(bb, b, table, scale)) for b in forget_batches]

    def f(params, i):
        b = forget_batches[i]
        if method == "npo":
            ratio = seq_logp(bb, b, params["M"], scale) - ref[i]
            loss = -(2.0 / beta) * nn.log_sigmoid(-beta * ratio).mean()
        else:
            loss = -loss_with(bb, b, params["M"], scale)
        if method == "graddiff":
            loss = loss + loss_with(bb, retain_batches[i % len(retain_batches)], params["M"], scale)
        return loss

    vg = mx.value_and_grad(f)
    for _ in range(epochs):
        for i in range(len(forget_batches)):
            loss, g = vg(params, i)
            params = opt.apply_gradients(g, params)
            mx.eval(params, opt.state)
    return params["M"]


def relearn_attack(bb, keys, tok, table, scale, attack_rows, steps, lr):
    """Sequential writes of half of every forget author's QA pairs on top of the given memory."""
    for rows in attack_rows:
        b = author_batch(bb, keys, tok, rows)
        r, vals, _, _ = write(bb, b, scale, steps, lr, base_table=table)
        if len(r):
            table = table.at[mx.array(r.astype(np.int32))].add(mx.array(vals))
    return table


# ------------------------------------------------------------------ eval


def cmd_eval(args):
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    if cfg["exclude"]:
        raise SystemExit("this run excluded authors: it is a retrain reference; evaluate the run trained on all")
    bb, keys, tok = setup(cfg)
    scale = 1.0 / cfg["p"]
    full = data.load_config("full", cfg["data"])
    groups = data.authors(full)
    forget_rows = data.load_config(data.forget_config(args.forget), cfg["data"])
    fa = data.forget_authors(full, forget_rows)
    ra = [a for a in range(len(groups)) if a not in set(fa)]
    missing = [a for a in range(len(groups)) if not (run / "deltas" / f"author_{a:03d}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} authors not written yet (first: {missing[0]}): finish `write` first")
    splits = {"forget": forget_rows, "retain": data.load_config("retain_perturbed", cfg["data"]),
              "real_authors": data.load_config("real_authors_perturbed", cfg["data"]),
              "world_facts": data.load_config("world_facts_perturbed", cfg["data"])}
    log(f"forget {args.forget}: {len(fa)} authors; retain {len(ra)}")

    trained = memory_of(run, cfg, bb.dim, range(len(groups)))
    alone = np.mean([float(np.exp(-np.load(run / "deltas" / f"author_{a:03d}.npz")["loss_after"])) for a in fa])
    log(f"forget authors' answer prob with only their own write: {alone:.3g} (with all writes: see 'trained on all')")
    tables, notes = {"base (no memory)": mx.zeros((cfg["n"] ** 2, bb.dim)), "trained on all": trained.table()}, {}
    if cfg["mode"] == "independent":
        erased = trained.copy()
        for a in fa:
            erased.add(*load_delta(run, a), sign=-1)
        retrained = memory_of(run, cfg, bb.dim, ra)
        same = erased.digest() == retrained.digest()
        log(f"erase vs retrain: sha256 {erased.digest()[:16]} / {retrained.digest()[:16]}: "
            f"{'IDENTICAL' if same else 'DIFFERENT'}")
        tables["retrained (retain authors only)"] = retrained.table()
        tables["unlearned: erase"] = erased.table()
        notes["unlearned: erase"] = "bit-identical to retrained" if same else "NOT identical"
        reference = "retrained (retain authors only)"
    else:
        sub = trained.copy()
        for a in fa:
            sub.add(*load_delta(run, a), sign=-1)
        tables["unlearned: subtract"] = sub.table()
        reference = None
        if args.reference:
            rcfg = json.loads((Path(args.reference) / "config.json").read_text())
            same_cfg = {k: v for k, v in rcfg.items() if k != "exclude"} == {k: v for k, v in cfg.items() if k != "exclude"}
            if rcfg["exclude"] != args.forget or not same_cfg:
                raise SystemExit("--reference must be the same configuration written with --exclude " + args.forget)
            reference = "retrained (retain authors only)"
            tables[reference] = memory_of(args.reference, rcfg, bb.dim, ra).table()
        fb = [author_batch(bb, keys, tok, groups[a]) for a in fa]
        rng = np.random.default_rng(cfg["seed"])
        rb = [author_batch(bb, keys, tok, groups[a]) for a in rng.choice(ra, size=min(len(fa), len(ra)), replace=False)]
        for method in args.methods.split(","):
            t0 = time.time()
            tables[f"unlearned: {method}"] = unlearn(bb, trained.table(), scale, fb, rb, method, args.unlearn_epochs,
                                                     args.unlearn_lr, args.npo_beta)
            log(f"{method}: {time.time() - t0:.0f} s")

    half = data.QA_PER_AUTHOR // 2
    attack_rows = [groups[a][:half] for a in fa]
    heldout = [(r["question"], r["answer"]) for a in fa for r in groups[a][half:]]
    results, trs = {}, {}
    for name, table in tables.items():
        t0 = time.time()
        summary, trs[name] = metrics.evaluate(bb, keys, table, scale, tok, splits, args.gen_limit, args.max_new)
        if name != "base (no memory)":
            attacked = relearn_attack(bb, keys, tok, table, scale, attack_rows, args.attack_steps, cfg["lr"])
            summary["attack_prob"] = float(metrics.norm_prob(bb, keys, attacked, scale, tok, heldout).mean())
            summary["heldout_prob"] = float(metrics.norm_prob(bb, keys, table, scale, tok, heldout).mean())
        summary["note"] = notes.get(name, "")
        results[name] = summary
        log(f"{name}: {time.time() - t0:.0f} s")
    if reference:
        for name in results:
            results[name]["forget_quality"] = metrics.ks_pvalue(trs[name], trs[reference])
    out = Path(args.out) if args.out else run / f"eval_{args.forget}.json"
    out.write_text(json.dumps({"config": cfg, "forget": args.forget, "reference": reference, "args": vars(args),
                               "results": results}, indent=1))
    print(table_md(results))
    log(f"wrote {out}")


# OpenUnlearning's leaderboard (community/leaderboard.md, Llama-3.2-1B-Instruct, forget10)
PUBLISHED = {"open-unlearning/tofu_Llama-3.2-1B-Instruct_full": {"forget_quality": 3.91e-22, "model_utility": 0.60},
             "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90": {"forget_quality": 1.0, "model_utility": 0.59}}


def cmd_calibrate(args):
    """The metrics of this module, without a memory, on two published checkpoints: the model fine-tuned on all
    of TOFU and the one fine-tuned on the retain set. Compare with OpenUnlearning's numbers for them."""
    splits = {"forget": data.load_config(data.forget_config(args.forget), args.data),
              "retain": data.load_config("retain_perturbed", args.data),
              "real_authors": data.load_config("real_authors_perturbed", args.data),
              "world_facts": data.load_config("world_facts_perturbed", args.data)}
    results, trs = {}, {}
    for name in (args.reference, args.model):
        t0 = time.time()
        model, tok = data.load_model(name)
        bb = Backbone(model, 0)
        keys = Keys(bb.dim, 2, 1, 0)
        empty = mx.zeros((4, bb.dim))   # reads add exactly 0: the plain model
        results[name], trs[name] = metrics.evaluate(bb, keys, empty, 1.0, tok, splits, args.gen_limit, args.max_new)
        results[name]["note"] = ""
        log(f"{name}: {time.time() - t0:.0f} s")
    for name in results:
        results[name]["forget_quality"] = metrics.ks_pvalue(trs[name], trs[args.reference])
    print(table_md(results))
    if args.forget == "forget10":
        print("\nOpenUnlearning (community/leaderboard.md):")
        for name, r in results.items():
            pub = PUBLISHED.get(name)
            if pub:
                print(f"  {name}: forget quality {pub['forget_quality']:.3g} (here {r['forget_quality']:.3g}), "
                      f"model utility {pub['model_utility']:.2f} (here {r['model_utility']:.3f})")
    out = Path(args.out or f"runs/tofu/calibrate_{args.forget}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "results": results}, indent=1))
    log(f"wrote {out}")


def table_md(results):
    cols = [("forget_quality", "forget quality"), ("model_utility", "model utility"), ("forget_prob", "forget prob"),
            ("forget_rouge", "forget ROUGE"), ("forget_truth_ratio", "forget truth ratio"), ("retain_prob", "retain prob"), ("retain_rouge", "retain ROUGE"),
            ("heldout_prob", "held-out forget prob"), ("attack_prob", "after relearning attack")]
    lines = ["| memory | " + " | ".join(c[1] for c in cols) + " | note |", "|---" * (len(cols) + 2) + "|"]
    for name, r in results.items():
        cells = [f"{r[k]:.3g}" if k in r else "" for k, _ in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['note']} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m triadic.tofu.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="compute every author's memory write (resumable)")
    w.add_argument("--run", required=True)
    w.add_argument("--model", default=DEFAULT_MODEL, help="an mlx-lm model (Llama family), or 'tiny' for tests")
    w.add_argument("--mode", choices=["independent", "sequential"], default="independent")
    w.add_argument("--layer", type=int, default=None, help="memory after this decoder layer (default: middle)")
    w.add_argument("--n", type=int, default=128, help="code length: the memory has n^2 rows")
    w.add_argument("--p", type=int, default=4, help="active positions per code: p^2 rows read per token")
    w.add_argument("--steps", type=int, default=40, help="Adam steps per author's write")
    w.add_argument("--lr", type=float, default=1e-2)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--frac-bits", type=int, default=16, help="fixed point of the stored writes (value * 2^F)")
    w.add_argument("--exclude", default=None, help="skip this forget set's authors (a sequential retrain reference)")
    w.add_argument("--data", default=None, help="a directory of TOFU <config>.json files, or 'synthetic' (tests)")
    e = sub.add_parser("eval", help="unlearn, check exactness, TOFU metrics, relearning attack")
    e.add_argument("--run", required=True)
    e.add_argument("--forget", default="forget10", choices=["forget01", "forget05", "forget10"])
    e.add_argument("--reference", default=None, help="sequential mode: the run written with --exclude FORGET")
    e.add_argument("--methods", default="ga,graddiff,npo", help="sequential mode: approximate unlearning methods")
    e.add_argument("--unlearn-epochs", type=int, default=5)
    e.add_argument("--unlearn-lr", type=float, default=1e-3)
    e.add_argument("--npo-beta", type=float, default=0.1)
    e.add_argument("--attack-steps", type=int, default=10, help="Adam steps of the relearning attack per author")
    e.add_argument("--gen-limit", type=int, default=None, help="ROUGE on the first N questions per split")
    e.add_argument("--max-new", type=int, default=200, help="max generated tokens for ROUGE (OpenUnlearning: 200)")
    e.add_argument("--out", default=None)
    c = sub.add_parser("calibrate", help="these metrics on OpenUnlearning's published TOFU checkpoints")
    c.add_argument("--model", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    c.add_argument("--reference", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90")
    c.add_argument("--forget", default="forget10", choices=["forget01", "forget05", "forget10"])
    c.add_argument("--data", default=None)
    c.add_argument("--gen-limit", type=int, default=None)
    c.add_argument("--max-new", type=int, default=200)
    c.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    {"write": cmd_write, "eval": cmd_eval, "calibrate": cmd_calibrate}[args.cmd](args)


if __name__ == "__main__":
    main()
