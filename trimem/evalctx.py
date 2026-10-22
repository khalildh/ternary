"""Long-context recall of the integer hybrid with and without the triadic in-context memory (docs/trimem.md).

Tasks (filler: book text, data/mix/text/gutenberg.valid.txt, the mix tokenizer):

- passkey: " The passkey is 48213. Remember it." at depth d of the filler, then " What is the passkey? The passkey
  is" and the answer at the end;
- mqar: K pairs " The code for apple is 7391." at random places in the filler, Q of them asked again at the end
  (" The code for apple is" -> " 7391").

Scored teacher-forced: one forward gives every answer position's distribution; the greedy continuation equals the
answer exactly when every answer token is its position's argmax (exact match), plus the answer's log-prob.

Models: the hybrid alone (RoPE plain, or YaRN past 1024), and the hybrid + memory by logit interpolation
(kNN-LM style): p = (1 - lam) p_model + lam p_mem at the positions where the memory answers, lam a function of the
answering order and the context's count (the gate), fitted to minimize the NLL of held-out book text.
"""

import json
import math
import time

import numpy as np

from trimem.context import TriadicContext

WORDS = ("apple river stone house garden window mountain silver doctor letter castle forest island market candle "
         "bridge horse winter summer rabbit violin captain orange basket hammer dragon wizard pencil tiger ocean "
         "lemon rocket mirror shadow anchor feather planet thunder pirate jacket").split()
LAMS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


MP_BINS = (0.1, 0.3, 0.6)


def bucket(pred, maxp):
    """The gate's bucket of a prediction: (order, one candidate only, the model's max probability bin: < 0.1,
    < 0.3, < 0.6, >= 0.6), None when the memory is silent."""
    if pred.order == 0:
        return None
    return (pred.order, len(pred.ids) == 1, int(np.digitize(maxp, MP_BINS)))


class Gate:
    """lam per bucket (default 0), or a fixed lam at every answer of order >= min_order."""

    def __init__(self, lam=None, fixed=None, min_order=3):
        self.lam, self.fixed, self.min_order = dict(lam or {}), fixed, min_order

    def of(self, b):
        if b is None:
            return 0.0
        if self.fixed is not None:
            return self.fixed if b[0] >= self.min_order else 0.0
        return self.lam.get(b, 0.0)

    def __call__(self, pred, lp_row):
        return self.of(bucket(pred, math.exp(float(lp_row.max()))))

    def to_json(self):
        if self.fixed is not None:
            return {"fixed": self.fixed, "min_order": self.min_order}
        return {f"o{o}_{'one' if one else 'many'}_mp{['<.1', '<.3', '<.6', '>=.6'][k]}": v
                for (o, one, k), v in sorted(self.lam.items()) if v}

    @staticmethod
    def fit(records):
        """records: [(bucket, p_model(target), p_mem(target))]; per bucket the lam of LAMS with the least NLL."""
        by = {}
        for b, pm, pk in records:
            by.setdefault(b, []).append((pm, pk))
        lam = {}
        for b, v in by.items():
            a = np.array(v)
            nll = [-np.log((1 - l) * a[:, 0] + l * a[:, 1]).mean() for l in LAMS]
            lam[b] = LAMS[int(np.argmin(nll))]
        return Gate(lam)


def mix_probs(lp_model, pred, lam):
    """p_mix (V,) from model log-probs and a memory prediction."""
    p = np.exp(lp_model)
    if lam > 0 and pred.order:
        p = (1 - lam) * p
        p[pred.ids] += lam * pred.counts / pred.total
    return p


# ------------------------------------------------------------------ tasks

def enc(tok, s):
    return list(tok.encode(s))


def passkey(tok, filler, T, depth, rng):
    key = str(int(rng.integers(10000, 100000)))
    needle = enc(tok, " The passkey is") + enc(tok, " " + key) + enc(tok, ". Remember it.")
    query = enc(tok, " What is the passkey? The passkey is")
    ans = enc(tok, " " + key)
    F = T - len(needle) - len(query) - len(ans)
    o = int(rng.integers(0, len(filler) - F))
    f = list(filler[o:o + F])
    cut = int(depth * F)
    ids = f[:cut] + needle + f[cut:] + query + ans
    assert len(ids) == T
    return np.array(ids, np.int64), [(T - len(ans), T)]


def mqar(tok, filler, T, K, Q, rng):
    words = rng.choice(WORDS, K, replace=False)
    vals = [str(int(v)) for v in rng.integers(1000, 10000, K)]
    pair = lambda w, v: (enc(tok, f" The code for {w} is"), enc(tok, " " + v), enc(tok, "."))  # noqa: E731
    pieces = [sum(pair(w, v), []) for w, v in zip(words, vals)]
    qs = rng.choice(K, Q, replace=False)
    tail, spans = [], []
    for i in qs:
        a, b, c = pair(words[i], vals[i])
        tail += a
        spans.append((len(tail), len(tail) + len(b)))
        tail += b + c
    F = T - sum(map(len, pieces)) - len(tail)
    assert F > 0, "context too short for the pairs"
    o = int(rng.integers(0, len(filler) - F))
    f = list(filler[o:o + F])
    cuts = np.sort(rng.integers(0, F + 1, K))
    ids, prev = [], 0
    for c, pc in zip(cuts, pieces):
        ids += f[prev:c] + pc
        prev = c
    ids += f[prev:]
    base = len(ids)
    ids += tail
    assert len(ids) == T
    return np.array(ids, np.int64), [(base + a, base + b) for a, b in spans]


def score(lf, mem_kw, ids, spans, gates, proj=None):
    """Per span: exact match and answer log-prob of the model alone ("model"), of the model + memory with each gate
    (its name), of a model with a trained read-in projector fed the memory's rows ("proj", when proj is its
    LongForward), and the memory's top-1 alone ("memory")."""
    rows = np.array([t - 1 for a, b in spans for t in range(a, b)])
    from trimem.longctx import log_softmax
    lp = log_softmax(lf.forward(ids, rows=rows))
    preds = TriadicContext(**mem_kw).run(ids)
    lpp = None
    if proj is not None:
        from trimem.features import img_inputs
        lpp = log_softmax(proj.forward(ids, rows=rows, img=img_inputs(proj.m.E, preds, list(mem_kw["orders"]))))
    out = []
    k = 0
    for a, b in spans:
        r = {"model": [True, 0.0], "memory": [True, 0.0], **{g: [True, 0.0] for g in gates}}
        if lpp is not None:
            r["proj"] = [True, 0.0]
        for t in range(a, b):
            tgt, pr = int(ids[t]), preds[t - 1]
            r["model"][0] &= int(np.argmax(lp[k])) == tgt
            r["model"][1] += float(lp[k, tgt])
            if lpp is not None:
                r["proj"][0] &= int(np.argmax(lpp[k])) == tgt
                r["proj"][1] += float(lpp[k, tgt])
            for g, gate in gates.items():
                pm = mix_probs(lp[k], pr, gate(pr, lp[k]))
                r[g][0] &= int(np.argmax(pm)) == tgt
                r[g][1] += float(np.log(pm[tgt]))
            r["memory"][0] &= pr.top()[0] == tgt
            k += 1
        out.append(r)
    return out


# ------------------------------------------------------------------ the gate from book text

def records(lf, mem_kw, windows):
    """[(bucket, p_model(target), p_mem(target))] at the memory's positions, and the model's NLL sum and count, over
    windows (token arrays: inputs w[:-1], targets w[1:])."""
    from trimem.longctx import log_softmax
    rec, nll, n = [], 0.0, 0
    for w in windows:
        T = len(w) - 1
        lp = log_softmax(lf.forward(w[:-1]))
        tg = w[1:]
        pt = np.exp(lp[np.arange(T), tg])
        nll += float(-np.log(pt).sum())
        n += T
        for t, pr in enumerate(TriadicContext(**mem_kw).run(w[:-1])):
            b = bucket(pr, math.exp(float(lp[t].max())))
            if b is not None:
                rec.append((b, pt[t], pr.dist().get(int(tg[t]), 0.0)))
        del lp
    return rec, nll, n


def mixed_nll(rec, nll, n, gate):
    """The NLL per token of the windows with the gate's mixture (positions without a memory answer unchanged)."""
    d = 0.0
    for b, pm, pk in rec:
        lam = gate.of(b)
        d += -math.log((1 - lam) * pm + lam * pk) + math.log(pm)
    return (nll + d) / n


def task_docs(tok, filler, T, task, seeds, depths, K, Q, base):
    """[(ids, spans)] of a task: seeds x depths passkeys, or seeds MQAR documents (seeded from base)."""
    out = []
    for seed in range(seeds):
        for d in (depths if task == "passkey" else [None]):
            r = np.random.default_rng(base + 1000 * T + 17 * seed + (0 if d is None else int(d * 100)))
            out.append(passkey(tok, filler, T, d, r) if task == "passkey" else mqar(tok, filler, T, K, Q, r))
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/mix-d768-l12-v3-decay100m/step_268556")
    p.add_argument("--filler", default="data/mix/text/gutenberg.valid.txt")
    p.add_argument("--lengths", default="512,1024,2048,4096")
    p.add_argument("--depths", default="0.1,0.5,0.9")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--mqar", default="16:8", help="K:Q pairs and queries")
    p.add_argument("--fit-windows", type=int, default=6, help="book windows of 1024 to fit the gates on")
    p.add_argument("--fit-tasks", type=int, default=2, help="seeds of T 1024 recall documents added for 'mixfit'")
    p.add_argument("--nll-windows", type=int, default=4, help="held-out book windows (1024) to measure the NLL on")
    p.add_argument("--fixed", type=float, default=0.5, help="the fixed gate's lam (orders >= 3)")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--p", type=int, default=6)
    p.add_argument("--orders", default="2,3,4")
    p.add_argument("--proj", default="", help="a checkpoint with a trained read-in projector (python -m trimem build)")
    p.add_argument("--out", default="runs/trimem_eval.json")
    a = p.parse_args(argv)
    from trimem.longctx import LongForward, load
    m = load(a.ckpt)
    tok = m.tok
    text = open(a.filler).read()
    half = len(text) // 2
    fit_ids = np.array(tok.encode(text[:half]), np.int64)       # the gates' text: the file's first half
    filler = np.array(tok.encode(text[half:]), np.int64)        # tasks and the held-out NLL: the second half
    mem_kw = dict(n=a.n, p=a.p, orders=tuple(int(o) for o in a.orders.split(",")))
    depths = [float(d) for d in a.depths.split(",")]
    K, Q = (int(v) for v in a.mqar.split(":"))
    plain = LongForward(m, "plain")
    res = {"ckpt": a.ckpt, "memory": dict(mem_kw, key="hashed"), "bytes_per_order": a.n ** 3 * 2, "args": vars(a)}
    t0 = time.time()
    rng = np.random.default_rng(0)
    T0 = 1024
    book = [fit_ids[s:s + T0 + 1] for s in rng.integers(0, len(fit_ids) - T0 - 1, a.fit_windows)]
    rec_b, _, _ = records(plain, mem_kw, book)
    fit_docs = [d for task in ("passkey", "mqar")
                for d, _ in task_docs(tok, fit_ids, T0, task, a.fit_tasks, depths, K, Q, base=7)]
    rec_t, _, _ = records(plain, mem_kw, fit_docs)
    gates = {"bookfit": Gate.fit(rec_b), "mixfit": Gate.fit(rec_b + rec_t), f"fixed{a.fixed}": Gate(fixed=a.fixed)}
    res["gates"] = {k: g.to_json() for k, g in gates.items()}
    print("gates", res["gates"], f"({time.time() - t0:.0f}s)", flush=True)
    hold = [filler[s:s + T0 + 1] for s in rng.integers(0, len(filler) - T0 - 1, a.nll_windows)]
    rec2, nll2, n2 = records(plain, mem_kw, hold)
    res["book_nll_T1024"] = {"model": nll2 / n2, **{k: mixed_nll(rec2, nll2, n2, g) for k, g in gates.items()},
                             "memory_positions": len(rec2) / n2}
    print("book NLL (held out, T 1024)", res["book_nll_T1024"], flush=True)
    rows = []
    names = ["model", "memory", *gates]
    mp = None
    if a.proj:
        mp = load(a.proj)
        assert mp.cfg.DI, f"{a.proj}: no projector (cfg DI = 0)"
        names.append("proj")
    for T in (int(v) for v in a.lengths.split(",")):
        for mode in ["plain"] + (["yarn"] if T > 1024 else []):
            lf = plain if mode == "plain" else LongForward(m, "yarn")
            lfp = None if mp is None else LongForward(mp, mode)
            for task in ("passkey", "mqar"):
                em, lp = {k: [] for k in names}, {k: [] for k in names if k != "memory"}
                t1 = time.time()
                for ids, spans in task_docs(tok, filler, T, task, a.seeds, depths, K, Q, base=0):
                    for s in score(lf, mem_kw, ids, spans, gates, lfp):
                        for k in names:
                            em[k].append(s[k][0])
                            if k in lp:
                                lp[k].append(s[k][1])
                row = {"T": T, "rope": mode, "task": task, "n": len(em["model"]),
                       "em": {k: round(float(np.mean(v)), 4) for k, v in em.items()},
                       "logprob": {k: round(float(np.mean(v)), 3) for k, v in lp.items()}}
                rows.append(row)
                print(row, f"({time.time() - t1:.0f}s)", flush=True)
    res["recall"] = rows
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
