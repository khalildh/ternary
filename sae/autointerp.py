"""Automated interpretability of SAE units with an LLM: explain, then score by detection (EleutherAI, Paulo et al.
2024, arXiv:2410.13928), and for ternary latents a judgment of how the + and - polarities relate.

    uv run python -m sae.autointerp --sae build/sae/trit.npz --acts build/sae/vb --units 60 --pairs 30

Units (sae/interp.py: a latent of topk / binary, a polarity of trit / trit2) with >= --min-count activations on the
rows are drawn at random (seeded). Per unit:

- **explain**: --explain activating windows (stratified over the activation score's deciles: the score is the
  activation for topk, |pre| for the coded kinds, which carry no magnitude), 32 tokens each (24 before the row, 7
  after), every token where the unit fires marked <<like this>>; the LLM writes a one-sentence explanation.
- **detection**: held-out windows, unmarked and shuffled: --detect activating ones (stratified, disjoint from the
  explanation's), as many random non-activating ones (the unit fires nowhere in the window), and for a ternary
  polarity --detect / 2 windows where the *other* polarity of the same latent fires (hard negatives). The LLM says
  which windows the explanation fits. Score: balanced accuracy of activating vs random non-activating (0.5 chance);
  `opposite_rejected`: the fraction of the other polarity's windows it rejects (does the explanation also fit the
  other side?).
- **pairs** (trit / trit2, --pairs N): N two-sided latents (both polarities with >= 5% of the activations); the LLM
  sees 12 windows of each side and says whether the two sides are the same concept, two poles of one concept or
  axis ("opposite"), related (same topic / domain or syntactic role), or unrelated; compared with sae/interp.py's
  relatedness r of the same latents.

LLM backends: `api` (the `anthropic` package and ANTHROPIC_API_KEY) or `cli` (Claude Code headless: `claude -p` with
no tools, no MCP, a short system prompt, no extended thinking), default: api if available, else cli. Only the corpus's text windows (public
datasets: data/mix) are sent. Results are cached in OUT (json; a rerun skips finished units) with the cost and time.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import interp as IP
from . import model as SM

MODEL = "claude-haiku-4-5-20251001"

EXPLAIN_SYS = ("You are a meticulous AI researcher investigating features of a language model. You get text "
               "excerpts in which a feature is active; the tokens where it is active are marked <<like this>>. "
               "Find what the marked tokens and their contexts have in common: the token itself, its role, the topic, "
               "the kind of text. Be concise and specific. Reply with one line: 'Explanation: <one sentence>'.")
DETECT_SYS = ("You evaluate an explanation of a language-model feature. Given the explanation and numbered text "
              "excerpts, decide for each excerpt whether the feature would be active on some token of it. Reply with "
              "only a JSON list of 0 / 1 integers, one per excerpt, in order.")
PAIR_SYS = ("You analyze a signed feature of a language model. It fires with a + sign on some tokens and with a - "
            "sign on others (marked <<like this>>). Describe each side in a few words and classify how they relate: "
            "'same' (the same concept), 'opposite' (two poles of one concept or axis, e.g. positive vs negative, "
            "start vs end, singular vs plural), 'related' (the same topic, domain or syntactic role but not "
            "opposites), or 'unrelated'. Reply with only JSON: {\"plus\": \"...\", \"minus\": \"...\", "
            "\"relation\": \"same|opposite|related|unrelated\"}.")


# ------------------------------------------------------------------ the LLM

class LLM:
    def __init__(self, model=MODEL, backend=None, timeout=180):
        self.model, self.timeout = model, timeout
        self.cost, self.calls, self.secs = 0.0, 0, 0.0
        if backend is None:
            backend = "api" if os.environ.get("ANTHROPIC_API_KEY") and _has_anthropic() else "cli"
        self.backend = backend
        if backend == "api":
            import anthropic
            self.client = anthropic.Anthropic()
        else:
            self.exe = shutil.which("claude") or "/opt/homebrew/bin/claude"

    def __call__(self, system, prompt, max_tokens=400):
        t0 = time.time()
        if self.backend == "api":
            r = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                            messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            # haiku 4.5 list price: $1 / MTok in, $5 / MTok out
            cost = (r.usage.input_tokens * 1.0 + r.usage.output_tokens * 5.0) / 1e6
        else:
            cmd = [self.exe, "-p", "--model", self.model, "--output-format", "json", "--system-prompt", system,
                   "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", ""]
            env = dict(os.environ, MAX_THINKING_TOKENS="0")            # no extended thinking: ~10x cheaper here
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout, env=env)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-2000:] or r.stdout[-2000:])
            d = json.loads(r.stdout)
            text, cost = d.get("result", ""), float(d.get("total_cost_usd", 0.0))
        self.cost += cost
        self.calls += 1
        self.secs += time.time() - t0
        return text


def _has_anthropic():
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------ windows

class Windows:
    """Text windows around rows of an EvalSet, with the tokens where a unit fires marked."""

    def __init__(self, es, codes, vocab, before=24, after=7):
        self.es, self.codes, self.vocab, self.before, self.after = es, codes, vocab, before, after
        o = np.argsort(codes.unit, kind="stable")
        self.u_sorted, self.r_sorted = codes.unit[o], codes.r[o]
        self.u_start = np.searchsorted(self.u_sorted, np.arange(2 * codes.m + 1))

    def rows_of(self, u):
        return self.r_sorted[self.u_start[u]:self.u_start[u + 1]]

    def span(self, r):
        """Rows of the window around row r (the same dump and document, consecutive offsets)."""
        es = self.es
        lo, hi = max(0, r - self.before), min(len(es.off), r + self.after + 1)
        idx = np.arange(lo, hi)
        ok = (es.chunk[idx] == es.chunk[r]) & (es.doc[idx] == es.doc[r]) & (es.off[idx] - es.off[r] == idx - r)
        idx = idx[ok]
        return idx

    def text(self, r, active=None):
        """The window around row r; tokens of rows in `active` (a set) marked << >>."""
        out = []
        for i in self.span(r):
            t = self.vocab.text[int(self.es.tok[i])]
            out.append(f"<<{t}>>" if active is not None and int(i) in active else t)
        return "".join(out).replace("\n", "\\n")

    def stratified(self, u, n, rng, exclude=()):
        """n activating rows of unit u spread over the deciles of its score."""
        e = np.nonzero(self.codes.unit == u)[0]
        rows, sc = self.codes.r[e], self.codes.score[e]
        keep = ~np.isin(rows, np.asarray(list(exclude), np.int64))
        rows, sc = rows[keep], sc[keep]
        if len(rows) == 0:
            return []
        o = np.argsort(-sc)
        bins = np.array_split(rows[o], 10)
        per = int(np.ceil(n / 10))
        pick = []
        for b in bins:
            if len(b):
                pick += list(rng.choice(b, min(per, len(b)), replace=False))
        pick = np.array(pick)
        return list(rng.permutation(pick)[:n])

    def negatives(self, u, n, rng):
        """n rows whose windows contain no activation of u."""
        act = set(self.rows_of(u).tolist())
        out = []
        while len(out) < n:
            r = int(rng.integers(0, len(self.es.off)))
            if not any(int(i) in act for i in self.span(r)):
                out.append(r)
        return out


# ------------------------------------------------------------------ scoring

def parse_list(text, n):
    m = re.search(r"\[[\s\d,]*\]", text)
    if not m:
        return None
    v = json.loads(m.group(0))
    return v if len(v) == n else None


def explain(llm, W, u, rows):
    act = set(W.rows_of(u).tolist())
    ex = "\n".join(f"Example {i + 1}: {W.text(r, act)}" for i, r in enumerate(rows))
    t = llm(EXPLAIN_SYS, f"Text excerpts where the feature is active:\n\n{ex}\n")
    m = re.search(r"Explanation:\s*(.+)", t)
    return (m.group(1) if m else t).strip()


def detect(llm, W, explanation, groups, rng):
    """groups: {name: rows}; returns {name: fraction judged active}."""
    items = [(g, r) for g, rows in groups.items() for r in rows]
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    ex = "\n".join(f"{i + 1}. {W.text(r)}" for i, (_, r) in enumerate(items))
    prompt = f"Explanation of the feature: {explanation}\n\nExcerpts:\n{ex}\n\nReply with a JSON list of {len(items)} integers."
    for _ in range(2):
        v = parse_list(llm(DETECT_SYS, prompt), len(items))
        if v is not None:
            break
    if v is None:
        return None
    out = {}
    for g in groups:
        sel = [int(bool(v[i])) for i, (gg, _) in enumerate(items) if gg == g]
        out[g] = float(np.mean(sel)) if sel else float("nan")
    return out


def score_unit(llm, W, u, signed, n_explain, n_detect, seed):
    rng = np.random.default_rng(seed + int(u))
    ex_rows = W.stratified(u, n_explain, rng)
    expl = explain(llm, W, u, ex_rows)
    groups = {"act": W.stratified(u, n_detect, rng, exclude=ex_rows), "neg": W.negatives(u, n_detect, rng)}
    other = u ^ 1
    if signed and W.codes.count[other] >= 5:
        groups["opp"] = W.stratified(other, n_detect // 2, rng)
    d = detect(llm, W, expl, groups, rng)
    res = dict(unit=int(u), latent=int(u // 2), polarity="+-"[u % 2] if signed else "+", count=int(W.codes.count[u]),
               explanation=expl)
    if d is not None:
        res.update(detection=0.5 * (d["act"] + 1 - d["neg"]), hit=d["act"], false_alarm=d["neg"])
        if "opp" in d:
            res["opposite_rejected"] = 1 - d["opp"]
    return res


def judge_pair(llm, W, lat, n, seed):
    rng = np.random.default_rng(seed + 7 * int(lat))
    parts = []
    for u, name in ((2 * lat, "+"), (2 * lat + 1, "-")):
        act = set(W.rows_of(u).tolist())
        rows = W.stratified(u, n, rng)
        parts.append(f"Side {name}:\n" + "\n".join(f"{name}{i + 1}: {W.text(r, act)}" for i, r in enumerate(rows)))
    t = llm(PAIR_SYS, "\n\n".join(parts))
    m = re.search(r"\{.*\}", t, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return dict(latent=int(lat), plus=d.get("plus"), minus=d.get("minus"), relation=d.get("relation"), raw=t[:400])


# ------------------------------------------------------------------ driver

def run(sae, acts, out, n_units=60, n_pairs=0, min_count=40, n_explain=30, n_detect=10, model=MODEL, backend=None,
        workers=4, seed=0, max_rows=None):
    p, cfg, _ = SM.load(sae)
    es = IP.EvalSet(acts, max_rows)
    vocab = IP.Vocab(es.tokenizer(), int(es.dumps[0].meta.get("cfg", [32768])[0]))
    codes = IP.Codes(p, cfg, es.x)
    W = Windows(es, codes, vocab)
    out = Path(out)
    done = json.loads(out.read_text()) if out.exists() else dict(units={}, pairs={})
    rng = np.random.default_rng(seed)
    cand = np.nonzero(codes.count >= min_count)[0]
    units = [int(u) for u in rng.permutation(cand)[:n_units]]
    llm = LLM(model, backend)
    t0 = time.time()

    def save():
        done.update(sae=str(sae), kind=cfg.kind, m=cfg.m, k=cfg.k, model=model, backend=llm.backend,
                    candidates=int(len(cand)), cost_usd=done.get("cost_usd", 0.0) + llm.cost, calls=done.get("calls", 0) + llm.calls)
        out.write_text(json.dumps(done, indent=1))

    todo = [u for u in units if str(u) not in done["units"]]
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(score_unit, llm, W, u, cfg.signed, n_explain, n_detect, seed): u for u in todo}
        for f in cf.as_completed(futs):
            try:
                done["units"][str(futs[f])] = f.result()
            except Exception as e:                       # noqa: BLE001 (a failed call: skip the unit)
                print(f"unit {futs[f]}: {e}", flush=True)
    if n_pairs and cfg.signed:
        pos, neg = codes.count[0::2], codes.count[1::2]
        two = np.nonzero((np.minimum(pos, neg) >= 0.05 * (pos + neg)) & (pos + neg >= 200))[0]
        es.cls = vocab.cls[es.tok].astype(np.int32)
        coh = IP.coherence(es, codes, p, cfg, emb=IP.load_emb(es.dumps[0].meta.get("checkpoint")), seed=seed)
        rmap = {int(a // 2): float(r) for a, r in zip(coh["pairs"][:, 0], coh["r"])}
        two = np.array([v for v in two if int(v) in rmap])           # (coherence samples at most 2000 latents)
        lats = [int(v) for v in rng.permutation(two)[:n_pairs]]
        todo = [v for v in lats if str(v) not in done["pairs"]]
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(judge_pair, llm, W, v, 12, seed): v for v in todo}
            for f in cf.as_completed(futs):
                try:
                    d = f.result()
                    d["r"] = rmap.get(d["latent"])
                    done["pairs"][str(futs[f])] = d
                except Exception as e:                   # noqa: BLE001
                    print(f"pair {futs[f]}: {e}", flush=True)
    done["seconds"] = done.get("seconds", 0.0) + time.time() - t0
    save()
    return summarize(done)


def summarize(done):
    us = [u for u in done["units"].values() if "detection" in u]
    s = dict(units=len(us), cost_usd=round(done.get("cost_usd", 0.0), 4), calls=done.get("calls"),
             seconds=round(done.get("seconds", 0.0)))
    if us:
        det = np.array([u["detection"] for u in us])
        cnt = np.array([u["count"] for u in us], np.float64)
        s.update(detection_mean=float(det.mean()), detection_median=float(np.median(det)),
                 detection_freq_weighted=float((det * cnt).sum() / cnt.sum()),
                 detection_sem=float(det.std(ddof=1) / np.sqrt(len(det))) if len(det) > 1 else float("nan"),
                 hit=float(np.mean([u["hit"] for u in us])), false_alarm=float(np.mean([u["false_alarm"] for u in us])))
        opp = [u["opposite_rejected"] for u in us if "opposite_rejected" in u]
        if opp:
            s["opposite_rejected"] = float(np.mean(opp))
    ps = [v for v in done.get("pairs", {}).values() if v.get("relation")]
    if ps:
        rel = [v["relation"] for v in ps]
        s["pairs"] = {k: rel.count(k) for k in ("same", "opposite", "related", "unrelated")}
        rs = {k: [v["r"] for v in ps if v["relation"] == k and v.get("r") is not None] for k in s["pairs"]}
        s["pairs_mean_r"] = {k: float(np.mean(v)) for k, v in rs.items() if v}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--acts", required=True, nargs="+")
    ap.add_argument("--units", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=0)
    ap.add_argument("--min-count", type=int, default=40)
    ap.add_argument("--explain", type=int, default=30)
    ap.add_argument("--detect", type=int, default=10)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", choices=("api", "cli"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default SAE.autointerp.json")
    a = ap.parse_args(argv)
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    s = run(a.sae, a.acts, a.out or str(a.sae) + ".autointerp.json", a.units, a.pairs, a.min_count, a.explain,
            a.detect, a.model, a.backend, a.workers, a.seed)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
