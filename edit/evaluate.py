"""Measuring an edit on the exact integer model (tern/intref_hybrid.py; docs/fact_editing.md).

Per fact (teacher-forced: "success" = every target token is the argmax, i.e. greedy decoding writes the target):
  exact       the edit prompt
  para        the paraphrases (mean over them)
  chat        the chat question in the template (SFT model): the greedy reply (24 tokens) contains the target
Specificity:
  nbr_same    neighbor prompts (other countries) whose greedy continuation (5 tokens) is unchanged
  nbr_bleed   neighbor prompts whose first token is now an edited target's first token
  nbr_kl, unrel_kl   KL(original || edited) of the next-token distribution at the prompt's end (nats)
  unrel_same  unrelated prompts with unchanged greedy continuations; chat_same likewise for unrelated chat
Held-out loss: `heldout` runs the compiled trainer's eval mode on a saved checkpoint.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np

from . import core, facts as FS, model as M

ROOT = Path(__file__).resolve().parent.parent
N_CONT = 5
N_CHAT = 24


def logp(lg):
    z = lg.astype(np.float64) / 65536.0
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


class Queries:
    """The integer-model queries of one evaluation, answered together (edit/model.py int_batch: one run of the
    compiled model, or the numpy spec with EDIT_INT=numpy). score / greedy return a function that gives the answer
    after run()."""

    def __init__(self):
        self.rows, self.greedy = [], []

    def score(self, seq, lo, hi):
        """The logits rows lo..hi of seq."""
        self.rows.append((list(seq), lo, hi))
        i = len(self.rows) - 1
        return lambda: self.out_r[i]

    def gen(self, prompt, n, stop=()):
        self.greedy.append((list(prompt), n, tuple(stop)))
        i = len(self.greedy) - 1
        return lambda: self.out_g[i]

    def run(self, cfg, par):
        self.out_r, self.out_g = M.int_batch(cfg, par, self.rows, self.greedy)
        return self


def q_targets(q, tok, items):
    """items: (prompt text, fact) -> () -> list of (success, p_first, p_seq geometric mean)."""
    jobs = []
    for prompt, f in items:
        ids, n, _ = core.encode_fact(tok, f, prompt)
        jobs.append((ids[n:], q.score(ids, n - 1, len(ids) - 1)))

    def get():
        out = []
        for tg, rows in jobs:
            rows = rows()
            lp = logp(rows)
            pt = lp[np.arange(len(tg)), tg]
            ok = bool((rows.argmax(-1) == np.array(tg)).all())
            out.append((ok, float(np.exp(pt[0])), float(np.exp(pt.mean()))))
        return out
    return get


def target_scores(cfg, par, tok, items):
    """items: (prompt text, fact) -> list of (success, p_first, p_seq geometric mean)."""
    q = Queries()
    get = q_targets(q, tok, items)
    q.run(cfg, par)
    return get()


def q_same_cont(q, prompts, conts):
    """() -> whether greedy continuations are unchanged (teacher-forced argmax along the original continuation), and
    the next-token logprobs at the prompts' ends."""
    jobs = [(c, q.score(p + c, len(p) - 1, len(p) - 1 + max(len(c), 1))) for p, c in zip(prompts, conts)]

    def get():
        same, last = [], []
        for c, rows in jobs:
            lg = rows()
            same.append(bool((lg[:len(c)].argmax(-1) == np.array(c, dtype=np.int64)).all()))
            last.append(logp(lg[0]))
        return same, last
    return get


def same_cont(cfg, par, prompts, conts):
    q = Queries()
    get = q_same_cont(q, prompts, conts)
    q.run(cfg, par)
    return get()


class Baseline:
    """What the original model does on the evaluation prompts (computed once per checkpoint)."""

    def __init__(self, cfg, par, tok, chat=True):
        self.cfg, self.par, self.tok = cfg, par, tok
        self.nbr = FS.neighbors()
        self.nbr_p = [[0] + tok.encode(f["prompt"]) for f in self.nbr]
        self.unrel_p = [[0] + tok.encode(t) for t in FS.UNRELATED]
        q = Queries()
        nbr_g = [q.gen(p, N_CONT) for p in self.nbr_p]
        unrel_g = [q.gen(p, N_CONT) for p in self.unrel_p]
        nbr_lp = [q.score(p, len(p) - 1, len(p)) for p in self.nbr_p]
        unrel_lp = [q.score(p, len(p) - 1, len(p)) for p in self.unrel_p]
        self.chat = chat
        if chat:
            from chat.prompts import render_template
            self.end = tok.tok.token_to_id("<|end|>")
            self.chat_p = [render_template(tok, [{"role": "user", "content": t}])[0] for t in FS.UNRELATED_CHAT]
            chat_g = [q.gen(p, N_CHAT, (self.end,)) for p in self.chat_p]
        q.run(cfg, par)
        self.nbr_g = [g() for g in nbr_g]
        self.unrel_g = [g() for g in unrel_g]
        self.nbr_lp = [logp(r()[0]) for r in nbr_lp]
        self.unrel_lp = [logp(r()[0]) for r in unrel_lp]
        if chat:
            self.chat_g = [g() for g in chat_g]


def kl_of(ref, new):
    return float(np.mean([(np.exp(a) * (a - b)).sum() for a, b in zip(ref, new)]))


def evaluate(base: Baseline, par, facts, chat=True, bleed_facts=None):
    """Every measure above for the parameters par, its integer-model queries in one batch (Queries). bleed_facts:
    the facts whose targets count as bleed (default: facts; e.g. every edit so far when facts is a sample)."""
    cfg, tok = base.cfg, base.tok
    q = Queries()
    ex = q_targets(q, tok, [(f["prompt"], f) for f in facts])
    pa = q_targets(q, tok, [(p, f) for f in facts for p in f["paraphrases"]])
    do_chat = chat and base.chat
    if do_chat:
        from chat.prompts import render_template
        qs = [render_template(tok, [{"role": "user", "content": f["question"]}])[0] for f in facts]
        gq = [q.gen(p, N_CHAT, (base.end,)) for p in qs]
        gu = [q.gen(p, N_CHAT, (base.end,)) for p in base.chat_p]
    nb = q_same_cont(q, base.nbr_p, base.nbr_g)
    un = q_same_cont(q, base.unrel_p, base.unrel_g)
    q.run(cfg, par)
    r = {}
    ex = ex()
    r["exact"] = np.mean([s[0] for s in ex])
    r["exact_p"] = np.mean([s[2] for s in ex])
    pa = pa()
    r["para"] = np.mean([s[0] for s in pa])
    r["para_p"] = np.mean([s[2] for s in pa])
    if do_chat:
        gs = [g() for g in gq]
        r["chat"] = np.mean([f["target"].strip() in tok.decode(g) for f, g in zip(facts, gs)])
        r["chat_examples"] = [tok.decode(g) for g in gs[:3]]
        same = [g() == b for g, b in zip(gu, base.chat_g)]
        r["chat_same"] = np.mean(same)
    s, last = nb()
    r["nbr_same"] = np.mean(s)
    r["nbr_kl"] = kl_of(base.nbr_lp, last)
    firsts = {tok.encode(f["target"])[0] for f in (facts if bleed_facts is None else bleed_facts)}
    r["nbr_bleed"] = np.mean([int(np.argmax(lp)) in firsts and int(np.argmax(lp0)) not in firsts
                              for lp, lp0 in zip(last, base.nbr_lp)])
    s, last = un()
    r["unrel_same"] = np.mean(s)
    r["unrel_kl"] = kl_of(base.unrel_lp, last)
    return r


def heldout(ckpt, data, tokens=262144, binary=None):
    """Val loss of a checkpoint on DATA/valid.bin (first `tokens`; masked for SFT data), by the compiled trainer
    (examples/hybrid_int_train.tern eval mode; built into build/ if missing)."""
    binary = Path(binary or ROOT / "build" / "hybrid_int_train")
    if not binary.exists():
        from tern.compiler import build
        prog = ROOT / "examples" / "hybrid_int_train.tern"
        binary.parent.mkdir(parents=True, exist_ok=True)
        build(prog.read_text(), str(binary), str(prog))
    mode = "ev" + "al"
    out = subprocess.run([str(binary), mode, str(ckpt), f"data={data}", f"eval_tokens={tokens}"], cwd=ROOT,
                         capture_output=True, text=True, timeout=1200, env=dict(os.environ))
    m = re.search(r"^eval \S+ \S+ ([0-9.]+)", out.stdout, re.M)
    if not m:
        raise RuntimeError(out.stdout + out.stderr)
    return float(m.group(1))
