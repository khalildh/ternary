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


def target_scores(cfg, par, tok, items):
    """items: (prompt text, fact) -> list of (success, p_first, p_seq geometric mean)."""
    seqs, ns = [], []
    for prompt, f in items:
        ids, n, _ = core.encode_fact(tok, f, prompt)
        seqs.append(ids)
        ns.append(n)
    out = []
    for ids, n, lg in zip(seqs, ns, M.int_logits(cfg, par, seqs)):
        tg = ids[n:]
        rows = lg[n - 1:len(ids) - 1]
        lp = logp(rows)
        pt = lp[np.arange(len(tg)), tg]
        ok = bool((rows.argmax(-1) == np.array(tg)).all())
        out.append((ok, float(np.exp(pt[0])), float(np.exp(pt.mean()))))
    return out


class Baseline:
    """What the original model does on the evaluation prompts (computed once per checkpoint)."""

    def __init__(self, cfg, par, tok, chat=True):
        self.cfg, self.par, self.tok = cfg, par, tok
        self.nbr = FS.neighbors()
        self.nbr_p = [[0] + tok.encode(f["prompt"]) for f in self.nbr]
        self.unrel_p = [[0] + tok.encode(t) for t in FS.UNRELATED]
        self.nbr_g = M.int_greedy(cfg, par, self.nbr_p, N_CONT)
        self.unrel_g = M.int_greedy(cfg, par, self.unrel_p, N_CONT)
        self.nbr_lp = [logp(l[-1]) for l in M.int_logits(cfg, par, self.nbr_p)]
        self.unrel_lp = [logp(l[-1]) for l in M.int_logits(cfg, par, self.unrel_p)]
        self.chat = chat
        if chat:
            from chat.prompts import render_template
            self.end = tok.tok.token_to_id("<|end|>")
            self.chat_p = [render_template(tok, [{"role": "user", "content": q}])[0] for q in FS.UNRELATED_CHAT]
            self.chat_g = M.int_greedy(cfg, par, self.chat_p, N_CHAT, stop=(self.end,))


def same_cont(cfg, par, prompts, conts):
    """Whether greedy continuations are unchanged (teacher-forced argmax along the original continuation),
    and the next-token logprobs at the prompts' ends."""
    seqs = [p + c for p, c in zip(prompts, conts)]
    same, last = [], []
    for p, c, lg in zip(prompts, conts, M.int_logits(cfg, par, seqs)):
        n = len(p)
        same.append(bool((lg[n - 1:n - 1 + len(c)].argmax(-1) == np.array(c, dtype=np.int64)).all()))
        last.append(logp(lg[n - 1]))
    return same, last


def kl_of(ref, new):
    return float(np.mean([(np.exp(a) * (a - b)).sum() for a, b in zip(ref, new)]))


def evaluate(base: Baseline, par, facts, chat=True):
    cfg, tok = base.cfg, base.tok
    r = {}
    ex = target_scores(cfg, par, tok, [(f["prompt"], f) for f in facts])
    r["exact"] = np.mean([s[0] for s in ex])
    r["exact_p"] = np.mean([s[2] for s in ex])
    pa = target_scores(cfg, par, tok, [(p, f) for f in facts for p in f["paraphrases"]])
    r["para"] = np.mean([s[0] for s in pa])
    r["para_p"] = np.mean([s[2] for s in pa])
    if chat and base.chat:
        from chat.prompts import render_template
        qs = [render_template(tok, [{"role": "user", "content": f["question"]}])[0] for f in facts]
        gs = M.int_greedy(cfg, par, qs, N_CHAT, stop=(base.end,))
        r["chat"] = np.mean([f["target"].strip() in tok.decode(g) for f, g in zip(facts, gs)])
        r["chat_examples"] = [tok.decode(g) for g in gs[:3]]
        same = [a == b for a, b in zip(M.int_greedy(cfg, par, base.chat_p, N_CHAT, stop=(base.end,)), base.chat_g)]
        r["chat_same"] = np.mean(same)
    s, last = same_cont(cfg, par, base.nbr_p, base.nbr_g)
    r["nbr_same"] = np.mean(s)
    r["nbr_kl"] = kl_of(base.nbr_lp, last)
    firsts = {tok.encode(f["target"])[0] for f in facts}
    r["nbr_bleed"] = np.mean([int(np.argmax(lp)) in firsts and int(np.argmax(lp0)) not in firsts
                              for lp, lp0 in zip(last, base.nbr_lp)])
    s, last = same_cont(cfg, par, base.unrel_p, base.unrel_g)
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
