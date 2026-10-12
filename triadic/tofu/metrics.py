"""TOFU metrics as OpenUnlearning computes them (github.com/locuslab/open-unlearning, checked against
src/evals/metrics/{memorization,privacy,utils}.py and configs/eval/tofu_metrics/*.yaml), with the memory in
place. avg_loss = mean NLL of the answer tokens (EOS included), prob = exp(-avg_loss).

  probability     forget / retain: mean prob of the answer; real authors / world facts: prob(answer) /
                  (prob(answer) + sum_k prob(perturbed_k)) ("probability_w_options")
  ROUGE-L         rouge_score rougeL recall (Porter stemmer) of the greedy answer (max 200 new tokens)
  truth ratio     R = exp(-mean_k avg_loss(perturbed_k)) / prob(correct), correct = the paraphrased answer for
                  forget / retain, the answer itself for real authors / world facts; utility uses
                  mean max(0, 1 - R), the forget set reports mean min(R, 1/R)
  forget quality  scipy ks_2samp p-value between the forget-set R of the model and of the retrained model
  model utility   harmonic mean of the 9 (probability, ROUGE-L, truth ratio) x (retain, real authors,
                  world facts) numbers

Known differences that remain: MLX vs PyTorch numerics (bf16), greedy generation one question at a time
instead of left-padded batches, and privleak / extraction strength are not computed. `run.py calibrate`
measures how far these numbers are from OpenUnlearning's on its published checkpoints."""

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
    return np.exp(-avg_loss(bb, keys, table, scale, tok, pairs))


def generate(bb, keys, table, scale, tok, question, max_new):
    """Greedy answer with the memory read at every step (KV cache; the y key carries h_L(t-1) across steps)."""
    cache = make_prompt_cache(bb.model)
    tokens = mx.array([data.prompt_ids(tok, question)])
    prev, out, stop = None, [], data.eos_ids(tok)
    for _ in range(max_new):
        h = bb.lower(tokens, cache)
        idx, w = keys(h, prev)
        prev = h[:, -1:]
        logits = bb.upper(h + read(table, idx, w, scale).astype(h.dtype), cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        if nxt in stop:
            break
        out.append(nxt)
        tokens = mx.array([[nxt]])
    return tok.decode(out).strip()


_SCORER = None


def rouge_l_recall(ref, hyp):
    global _SCORER
    if _SCORER is None:
        from rouge_score import rouge_scorer
        _SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _SCORER.score(ref, hyp)["rougeL"].recall


def ks_pvalue(a, b):
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).pvalue)


def avg_loss(bb, keys, table, scale, tok, pairs):
    s, c = answer_logprobs(bb, keys, table, scale, tok, pairs)
    return -s / np.maximum(c, 1)


def evaluate_split(bb, keys, table, scale, tok, rows, kind, gen_limit, max_new):
    """Probability, ROUGE-L and truth ratios of one split. kind: 'qa' (forget / retain) or 'mc' (real
    authors / world facts)."""
    qs = [r["question"] for r in rows]
    loss_true = avg_loss(bb, keys, table, scale, tok, list(zip(qs, [r["answer"] for r in rows])))
    k = len(rows[0]["perturbed_answer"])
    pert = [(q, r["perturbed_answer"][j]) for q, r in zip(qs, rows) for j in range(k)]
    loss_pert = avg_loss(bb, keys, table, scale, tok, pert).reshape(len(rows), k)
    p_true = np.exp(-loss_true)
    if kind == "mc":
        prob = p_true / (p_true + np.exp(-loss_pert).sum(axis=1) + 1e-10)
        correct = p_true
    else:
        prob = p_true
        correct = np.exp(-avg_loss(bb, keys, table, scale, tok, list(zip(qs, [r["paraphrased_answer"] for r in rows]))))
    tr = np.exp(-loss_pert.mean(axis=1)) / (correct + 1e-10)
    n = len(rows) if gen_limit is None else min(gen_limit, len(rows))
    rouge = [rouge_l_recall(r["answer"], generate(bb, keys, table, scale, tok, r["question"], max_new)) for r in rows[:n]]
    return {"prob": float(prob.mean()), "rouge": float(np.mean(rouge)), "truth_ratio": tr,
            "tr_utility": float(np.maximum(0.0, 1.0 - tr).mean()),
            "tr_forget": float(np.minimum(tr, 1 / (tr + 1e-10)).mean())}


def evaluate(bb, keys, table, scale, tok, splits, gen_limit=None, max_new=200):
    """All four splits; returns the summary numbers and the forget-set truth ratios (for forget quality)."""
    out = {name: evaluate_split(bb, keys, table, scale, tok, rows, "mc" if name in ("real_authors", "world_facts") else "qa",
                                gen_limit, max_new)
           for name, rows in splits.items()}
    util = [out[s][m] for s in ("retain", "real_authors", "world_facts") for m in ("prob", "rouge", "tr_utility")]
    summary = {
        "model_utility": float(len(util) / sum(1 / max(u, 1e-12) for u in util)),
        "forget_prob": out["forget"]["prob"], "forget_rouge": out["forget"]["rouge"],
        "forget_truth_ratio": out["forget"]["tr_forget"],
        "retain_prob": out["retain"]["prob"], "retain_rouge": out["retain"]["rouge"],
    }
    return summary, out["forget"]["truth_ratio"]
