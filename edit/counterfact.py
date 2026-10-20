"""CounterFact (Meng et al. 2022, ROME's dataset) on the integer hybrid (docs/fact_editing.md, "CounterFact").

    curl -o data/counterfact/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json
    uv run python -m edit.counterfact [CKPT] --variant plain --n 200 [--batch 1] [--log LOG.jsonl]
    uv run python -m edit.counterfact --table runs/fact-edit/counterfact.jsonl

Records: n of the 21,919, evenly spaced (deterministic). Each record's rewrite (subject, relation: target_true ->
target_new) is written by rome at the subject's last token (layer 8, the key moment of data/mix text), one record
at a time on the unedited model (--batch 1: ROME's protocol) or --batch k records per write (MEMIT-style). Measured
on the exact integer model with the dataset's own prompts, p = the target's per-token geometric-mean probability
(teacher-forced; ROME compares mean token NLLs):
  ES / EM   rewrite prompt: p(new) > p(true) / mean p(new) - p(true)
  PS / PM   the 2 paraphrase prompts (a random sentence + another phrasing), the same
  NS / NM   the 10 neighborhood prompts (other subjects with the same true object): p(true) > p(new) / mean
            p(true) - p(new)
  S         harmonic mean of ES, PS, NS
Per record the mean over its prompts, then the mean over records; "unedited" is the same on the unedited model,
and `true@1` how often the unedited model ranks the true object's first token first on the rewrite prompt.

Variants (training prompts written along with the rewrite prompt, never evaluated):
  plain     the rewrite prompt only
  prefix    + 10 text prefixes from data/mix ("<8 tokens of text>. <rewrite prompt>"; ROME's context templates)
  rel       + up to 10 other templates of the same relation from the rest of the dataset (rewrite prompts of
            other records), minus any template that occurs in this record's paraphrase prompts
  rel+prefix  both
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __main__ as E, core, evaluate as EV, model as M
from .night import bracket

CKPT = "runs/mix-d768-l12-v3-decay100m/step_268556"
DATA = Path("data/counterfact/counterfact.json")
VARIANTS = ("plain", "prefix", "rel", "rel+prefix")


def records(n, path=DATA):
    d = json.loads(Path(path).read_text())
    idx = np.linspace(0, len(d) - 1, n).round().astype(int)
    return [d[i] for i in idx], d


def templates(all_recs):
    """{relation id: [distinct rewrite templates]} in dataset order."""
    out = {}
    for r in all_recs:
        rw = r["requested_rewrite"]
        t = out.setdefault(rw["relation_id"], [])
        if rw["prompt"] not in t:
            t.append(rw["prompt"])
    return out


def prefixes(tok, n=10, T=8, offset=4_000_000, data="data/mix/valid.bin"):
    out = []
    for w in core.text_windows(data, n, T, offset):
        s = tok.decode([int(x) for x in w]).replace("\n", " ").strip()
        out.append(s.rstrip(".") + ". ")
    return out


def edit_facts(rec, variant, tmpl, pre):
    rw = rec["requested_rewrite"]
    s, new = rw["subject"], " " + rw["target_new"]["str"]
    base = dict(subject=s, target=new, prompt=rw["prompt"].format(s))
    fs = [base]
    if "rel" in variant:
        para = " ".join(rec["paraphrase_prompts"])
        others = [t for t in tmpl[rw["relation_id"]] if t != rw["prompt"] and t.format(s) not in para][:10]
        fs += [dict(base, prompt=t.format(s)) for t in others]
    if "prefix" in variant:
        fs += [dict(f, prompt=p + f["prompt"]) for f in list(fs) for p in pre]
    return fs


def queries(q, tok, rec):
    """() -> per prompt kind: list of (p_new, p_true)."""
    rw = rec["requested_rewrite"]
    s = rw["subject"]
    new, true = " " + rw["target_new"]["str"], " " + rw["target_true"]["str"]
    kinds = dict(rewrite=[rw["prompt"].format(s)], para=rec["paraphrase_prompts"], nbr=rec["neighborhood_prompts"])
    jobs = {}
    for k, ps in kinds.items():
        items = []
        for p in ps:
            items += [(p, dict(subject=s, target=new)), (p, dict(subject=s, target=true))]
        jobs[k] = EV.q_targets(q, tok, items)
    first = tok.encode(true)[0]
    p0 = [0] + tok.encode(kinds["rewrite"][0])
    top = q.score(p0, len(p0) - 1, len(p0))

    def get():
        out = {}
        for k, g in jobs.items():
            r = g()
            out[k] = [(r[i][2], r[i + 1][2]) for i in range(0, len(r), 2)]
        out["true@1"] = int(np.argmax(top()[0]) == first)
        return out
    return get


def scores(res):
    """ROME's metrics (in %) of one record's prompt results."""
    def m(pairs, f):
        return float(np.mean([f(a, b) for a, b in pairs]))
    return dict(ES=m(res["rewrite"], lambda n, t: n > t), EM=m(res["rewrite"], lambda n, t: n - t),
                PS=m(res["para"], lambda n, t: n > t), PM=m(res["para"], lambda n, t: n - t),
                NS=m(res["nbr"], lambda n, t: t > n), NM=m(res["nbr"], lambda n, t: t - n))


def evaluate(cfg, par, tok, recs):
    q = EV.Queries()
    gets = [queries(q, tok, r) for r in recs]
    q.run(cfg, par)
    out = []
    for g in gets:
        res = g()
        out.append(dict(scores(res), true1=res["true@1"]))
    return out


def summary(rows):
    keys = ("ES", "EM", "PS", "PM", "NS", "NM")
    s = {k: 100 * float(np.mean([r[k] for r in rows])) for k in keys}
    s["S"] = 3 / sum(1 / max(s[k], 1e-9) for k in ("ES", "PS", "NS"))
    if "true1" in rows[0]:
        s["true@1"] = 100 * float(np.mean([r["true1"] for r in rows]))
    s["n"] = len(rows)
    return s


def table(path):
    rows = [json.loads(ln) for ln in open(path)]
    groups = {}
    for r in rows:
        groups.setdefault((r["ckpt"], r["variant"], r["batch"]), []).append(r)
    print("| variant | batch | records | S | ES | EM | PS | PM | NS | NM |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (ck, v, b), rs in groups.items():
        for lab, key in (("unedited", "pre"), (v, "post")):
            if lab == "unedited" and v != "plain":
                continue
            s = summary([r[key] for r in rs])
            print(f"| {lab} | {b} | {s['n']} | {s['S']:.1f} | {s['ES']:.1f} | {s['EM']:.1f} | {s['PS']:.1f} | "
                  f"{s['PM']:.1f} | {s['NS']:.1f} | {s['NM']:.1f} |")
        print(f"(unedited true@1 on the rewrite prompt: {summary([r['pre'] for r in rs])['true@1']:.1f} %)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--variant", default="plain", choices=VARIANTS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--layers", type=int, nargs="+", default=[8])
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--seg-min", type=float, default=20.0)
    ap.add_argument("--log", default="runs/fact-edit/counterfact.jsonl")
    ap.add_argument("--table")
    a = ap.parse_args()
    if a.table:
        return table(a.table)
    mx.set_memory_limit(5 << 30)
    recs, all_recs = records(a.n)
    tmpl = templates(all_recs)
    done = set()
    if Path(a.log).exists():
        for ln in open(a.log):
            r = json.loads(ln)
            if r["ckpt"] == a.ckpt and r["variant"] == a.variant and r["batch"] == a.batch:
                done.add(r["case_id"])
    todo = [r for r in recs if r["case_id"] not in done]
    if not todo:
        print("nothing to do")
        return
    silent = lambda s: None  # noqa: E731
    ctx = None
    i = 0
    while i < len(todo):
        with bracket(f"counterfact {a.variant} batch {a.batch}: records {len(done) + i}.."):
            if ctx is None:
                ctx = E.Context(a.ckpt, chat=False)
                pre_txt = prefixes(ctx.tok)
                mom = {l: ctx.moment(l) for l in a.layers}
                pre_all = dict(zip([r["case_id"] for r in todo], evaluate(ctx.cfg, ctx.base.par, ctx.tok, todo)))
            t_seg = time.time()
            while i < len(todo) and time.time() - t_seg < a.seg_min * 60:
                chunk = todo[i:i + a.batch]
                pre = [pre_all[r["case_id"]] for r in chunk]
                fs = [f for r in chunk for f in edit_facts(r, a.variant, tmpl, pre_txt)]
                t0 = time.time()
                d = core.edit_rome(ctx.fm, ctx.tok, fs, a.layers, "subject", a.lam, mom, log=silent)
                par, st = M.apply_delta(ctx.base.par, d, rescale=True)
                t1 = time.time()
                post = evaluate(ctx.cfg, par, ctx.tok, chunk)
                with open(a.log, "a") as f:
                    for r, p0, p1 in zip(chunk, pre, post):
                        f.write(json.dumps(dict(ckpt=a.ckpt, variant=a.variant, batch=a.batch, layers=a.layers,
                                                case_id=r["case_id"], relation=r["requested_rewrite"]["relation_id"],
                                                n_train=len(fs) // len(chunk), pre=p0, post=p1,
                                                edit_s=round(t1 - t0, 2), eval_s=round(time.time() - t1, 2))) + "\n")
                i += len(chunk)
                if i % 20 < a.batch or i == len(todo):
                    rows = [json.loads(ln) for ln in open(a.log)]
                    rows = [r for r in rows if r["ckpt"] == a.ckpt and r["variant"] == a.variant
                            and r["batch"] == a.batch]
                    s = summary([r["post"] for r in rows])
                    print(f"[{a.variant}] {len(rows)}: S {s['S']:.1f} ES {s['ES']:.1f} PS {s['PS']:.1f} "
                          f"NS {s['NS']:.1f} ({t1 - t0:.1f} s write, {time.time() - t1:.1f} s eval)", flush=True)


if __name__ == "__main__":
    main()
