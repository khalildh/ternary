"""Measuring an edit on the exact integer model (tern/intref_hybrid.py; docs/fact_editing.md).

Per fact (teacher-forced: "success" = every target token is the argmax, i.e. greedy decoding writes the target):
  exact       the edit prompt
  para        the paraphrases (mean over them)
  chat        the chat question in the template (SFT model): the greedy reply (24 tokens) contains the target
Specificity:
  nbr_same    neighbor prompts (other countries) whose greedy continuation (5 tokens) is unchanged
  nbr_bleed   neighbor prompts whose first token is now an edited target's first token
  nbr_true    neighbor prompts still answered with the true capital (teacher-forced, every token the argmax), of
              those the unedited model answered (nbr_true0: its accuracy); likewise nbr_other (the neighbors' language
              and continent), subj_other (the edited subjects' language and continent), states (US state capitals),
              each with its next-token KL and the change of log p(true object) (edit/facts.py probes); nbr_pref:
              neighbor prompts whose true capital is more likely than every edited target (CounterFact's NS;
              nbr_pref0 before the edit), states_pref likewise (the base model rarely answers a capital greedily:
              "The capital of France is the capital of the French Empire", so nbr_true is mostly undefined)
  nbr_kl, unrel_kl   KL(original || edited) of the next-token distribution at the prompt's end (nats)
  unrel_same  unrelated prompts with unchanged greedy continuations; chat_same likewise for unrelated chat
Held-out loss: `heldout` runs the compiled trainer's eval mode on a saved checkpoint.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import core, facts as FS, model as M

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
        self.probes = FS.probes()
        pt = {g: q_targets(q, tok, [(f["prompt"], f) for f in fs]) for g, fs in self.probes.items()}
        pl = {g: [q.score(p, len(p) - 1, len(p)) for p in self.probe_p(g)] for g in self.probes}
        q.run(cfg, par)
        pt = {g: v() for g, v in pt.items()}
        self.probe_ok = {g: [s[0] for s in v] for g, v in pt.items()}
        self.probe_pt = {g: [s[2] for s in v] for g, v in pt.items()}
        self._pref0 = {}
        self.probe_lp = {g: [logp(r()[0]) for r in v] for g, v in pl.items()}
        self.nbr_g = [g() for g in nbr_g]
        self.unrel_g = [g() for g in unrel_g]
        self.nbr_lp = [logp(r()[0]) for r in nbr_lp]
        self.unrel_lp = [logp(r()[0]) for r in unrel_lp]
        if chat:
            self.chat_g = [g() for g in chat_g]


    def probe_p(self, g):
        return [[0] + self.tok.encode(f["prompt"]) for f in self.probes[g]]

    def pref0(self, targets):
        """The unedited model's q_pref for these edited targets (cached)."""
        key = tuple(targets)
        if key not in self._pref0:
            q = Queries()
            get = q_pref(q, self, targets)
            q.run(self.cfg, self.par)
            self._pref0[key] = get()
        return self._pref0[key]


PREF_GROUPS = ("nbr", "states")


def q_pref(q, base, targets):
    """() -> {group: [per probe: p(true) > p(t) for every edited target t]} for the capital-wording probes
    (p: geometric mean over the target's tokens, teacher-forced; CounterFact's neighborhood comparison)."""
    jobs = {}
    for g in PREF_GROUPS:
        jobs[g] = [(q_targets(q, base.tok, [(f["prompt"], f)]),
                    q_targets(q, base.tok, [(f["prompt"], dict(f, target=t)) for t in targets if t != f["target"]]))
                   for f in base.probes[g]]

    def get():
        return {g: [bool(all(tr()[0][2] > x[2] for x in ot())) for tr, ot in v] for g, v in jobs.items()}
    return get


def edited_targets(facts, k=10):
    ts = sorted({f["target"] for f in facts})
    return [ts[i] for i in np.linspace(0, len(ts) - 1, min(k, len(ts))).round().astype(int)] if ts else []


def q_probes(q, base, subjects=None, targets=None):
    """() -> per probe group (edit/facts.py probes): group_true = fraction of the probes the unedited model answered
    (teacher-forced: every target token the argmax) that are still answered, group_true0 = the unedited model's
    accuracy, group_dlogp = mean change of log p(true object) (per token), group_kl = next-token KL; for the capital
    wording (nbr, states) with targets (the edits' targets, edited_targets): group_pref / group_pref0 = fraction of
    probes whose true object is more likely than every edited target, after / before.
    subjects: subj_other only for these (the edited subjects)."""
    jobs = {}
    for g, fs in base.probes.items():
        idx = [i for i, f in enumerate(fs) if g != "subj_other" or subjects is None or f["subject"] in subjects]
        if not idx:
            continue
        pp = base.probe_p(g)
        jobs[g] = (idx, q_targets(q, base.tok, [(fs[i]["prompt"], fs[i]) for i in idx]),
                   [q.score(pp[i], len(pp[i]) - 1, len(pp[i])) for i in idx])
    pref = q_pref(q, base, targets) if targets else None

    def get():
        r = {}
        for g, (idx, t, lps) in jobs.items():
            ok0 = [base.probe_ok[g][i] for i in idx]
            t = t()
            ok = [s[0] for s in t]
            r[g + "_true0"] = float(np.mean(ok0))
            r[g + "_true"] = float(np.mean([a for a, b in zip(ok, ok0) if b])) if any(ok0) else None
            r[g + "_dlogp"] = float(np.mean([np.log(s[2]) - np.log(base.probe_pt[g][i]) for s, i in zip(t, idx)]))
            r[g + "_kl"] = kl_of([base.probe_lp[g][i] for i in idx], [logp(x()[0]) for x in lps])
        if pref is not None:
            p1, p0 = pref(), base.pref0(targets)
            for g in PREF_GROUPS:
                r[g + "_pref"], r[g + "_pref0"] = float(np.mean(p1[g])), float(np.mean(p0[g]))
        return r
    return get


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
    edited = facts if bleed_facts is None else bleed_facts
    pr = q_probes(q, base, {f["subject"] for f in edited}, edited_targets(edited))
    q.run(cfg, par)
    r = pr()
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


def heldout(ckpt, data, tokens=262144, binary=None, batch=None):
    """Val loss of a checkpoint on DATA/valid.bin (first `tokens`; masked for SFT data), by the compiled trainer
    (examples/hybrid_int_train.tern eval mode; built into build/ if missing). batch: rows per forward (default the
    checkpoint's; 1 keeps the CPU path's memory to a few GB)."""
    binary = Path(binary or ROOT / "build" / "hybrid_int_train")
    if not binary.exists():
        from tern.compiler import build
        prog = ROOT / "examples" / "hybrid_int_train.tern"
        binary.parent.mkdir(parents=True, exist_ok=True)
        build(prog.read_text(), str(binary), str(prog))
    mode = "ev" + "al"
    out = subprocess.run([str(binary), mode, str(ckpt), f"data={data}", f"eval_tokens={tokens}"] +
                         ([f"batch={batch}"] if batch else []), cwd=ROOT,
                         capture_output=True, text=True, timeout=1200, env=dict(os.environ))
    m = re.search(r"^eval \S+ \S+ ([0-9.]+)", out.stdout, re.M)
    if not m:
        raise RuntimeError(out.stdout + out.stderr)
    return float(m.group(1))
