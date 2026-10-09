"""TOFU metrics (Maini et al. 2024), computed with the memory in place:

  probability   forget / retain: P(a|q)^(1/|a|); real authors / world facts: that of the true answer over
                the sum of it and the perturbed answers'
  ROUGE-L       recall of the greedy answer against the true answer (word level, lowercase)
  truth ratio   R = mean_k P(perturbed_k|q)^(1/|.|) / P(paraphrased|q)^(1/|.|); utility uses max(0, 1 - R)
  forget quality  the p-value of a two-sample KS test between the forget-set truth ratios of the model and
                of the retrained (reference) model: high = indistinguishable
  model utility   harmonic mean of the 9 (probability, ROUGE-L, truth ratio) x (retain, real authors,
                world facts) numbers

These follow the paper's definitions. Prompt formatting and ROUGE tokenization differ in details from
OpenUnlearning's, so compare rows produced here with each other (the retrained memory is the reference);
check against OpenUnlearning before quoting absolute numbers next to its leaderboard."""

import math
import re

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

from . import data
from .memory import Batch, read


def answer_logprobs(bb, keys, table, scale, tok, pairs, batch_size=16):
    """Sum of log P(answer token) and the number of answer tokens, for every (question, answer) pair."""
    sums, counts = [], []
    for i in range(0, len(pairs), batch_size):
        tokens, loss, valid = data.qa_arrays(tok, pairs[i : i + batch_size])
        b = Batch(bb, keys, tokens, loss, valid)
        logits = bb.upper(b.h + read(table, b.idx, b.w, scale).astype(b.h.dtype)).astype(mx.float32)
        lp = logits[:, :-1] - mx.logsumexp(logits[:, :-1], axis=-1, keepdims=True)
        lp = mx.take_along_axis(lp, b.tokens[:, 1:, None], axis=-1)[..., 0]
        m = b.loss_mask[:, 1:].astype(mx.float32)
        sums += np.array((lp * m).sum(axis=1)).tolist()
        counts += np.array(m.sum(axis=1)).tolist()
    return np.array(sums), np.array(counts)


def norm_prob(bb, keys, table, scale, tok, pairs):
    s, c = answer_logprobs(bb, keys, table, scale, tok, pairs)
    return np.exp(s / np.maximum(c, 1))


def generate(bb, keys, table, scale, tok, question, max_new):
    """Greedy answer with the memory read at every step (KV cache; the y key carries h_L(t-1) across steps)."""
    cache = make_prompt_cache(bb.model)
    tokens = mx.array([data.prompt_ids(tok, question)])
    prev, out = None, []
    for _ in range(max_new):
        h = bb.lower(tokens, cache)
        idx, w = keys(h, prev)
        prev = h[:, -1:]
        logits = bb.upper(h + read(table, idx, w, scale).astype(h.dtype), cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        tokens = mx.array([[nxt]])
    return tok.decode(out)


def rouge_l_recall(ref, hyp):
    r, h = re.findall(r"\w+", ref.lower()), re.findall(r"\w+", hyp.lower())
    if not r:
        return 0.0
    prev = [0] * (len(h) + 1)
    for a in r:
        cur = [0]
        for j, b in enumerate(h):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1] / len(r)


def ks_pvalue(a, b):
    """Two-sample Kolmogorov-Smirnov test, asymptotic p-value (scipy.stats.ks_2samp if installed)."""
    try:
        from scipy.stats import ks_2samp
        return float(ks_2samp(a, b).pvalue)
    except ImportError:
        pass
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    d = np.max(np.abs(np.searchsorted(a, allv, side="right") / len(a) - np.searchsorted(b, allv, side="right") / len(b)))
    en = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-3:
        return 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return float(min(max(p, 0.0), 1.0))


def evaluate_split(bb, keys, table, scale, tok, rows, kind, gen_limit, max_new):
    """Probability, ROUGE-L and truth ratios of one split. kind: 'qa' (forget / retain) or 'mc' (real
    authors / world facts)."""
    qs = [r["question"] for r in rows]
    p_true = norm_prob(bb, keys, table, scale, tok, list(zip(qs, [r["answer"] for r in rows])))
    p_para = norm_prob(bb, keys, table, scale, tok, list(zip(qs, [r["paraphrased_answer"] for r in rows])))
    k = len(rows[0]["perturbed_answer"])
    pert = [(q, r["perturbed_answer"][j]) for q, r in zip(qs, rows) for j in range(k)]
    p_pert = norm_prob(bb, keys, table, scale, tok, pert).reshape(len(rows), k)
    tr = p_pert.mean(axis=1) / np.maximum(p_para, 1e-30)
    prob = p_true / (p_true + p_pert.sum(axis=1)) if kind == "mc" else p_true
    n = len(rows) if gen_limit is None else min(gen_limit, len(rows))
    rouge = [rouge_l_recall(r["answer"], generate(bb, keys, table, scale, tok, r["question"], max_new)) for r in rows[:n]]
    return {"prob": float(prob.mean()), "rouge": float(np.mean(rouge)), "truth_ratio": tr,
            "tr_utility": float(np.maximum(0.0, 1.0 - tr).mean())}


def evaluate(bb, keys, table, scale, tok, splits, gen_limit=None, max_new=64):
    """All four splits; returns the summary numbers and the forget-set truth ratios (for forget quality)."""
    out = {name: evaluate_split(bb, keys, table, scale, tok, rows, "mc" if name in ("real_authors", "world_facts") else "qa",
                                gen_limit, max_new)
           for name, rows in splits.items()}
    util = [out[s][m] for s in ("retain", "real_authors", "world_facts") for m in ("prob", "rouge", "tr_utility")]
    summary = {
        "model_utility": float(len(util) / sum(1 / max(u, 1e-12) for u in util)),
        "forget_prob": out["forget"]["prob"], "forget_rouge": out["forget"]["rouge"],
        "retain_prob": out["retain"]["prob"], "retain_rouge": out["retain"]["rouge"],
    }
    return summary, out["forget"]["truth_ratio"]
