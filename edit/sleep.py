"""Sleep: consolidating the cube's fast fact store into pre-allocated slots of a new layer (docs/sleep.md).

After Behrouz & Mirrokni, "Language Models Need Sleep" (arXiv 2606.03979): a wake phase writes facts into a fast store
(here: rome writes into layer 8's cube), and a sleep phase distils the model *with* the fast store (the teacher) into
newly unlocked parameters of a model *without* it (the student), the old parameters frozen, then resets the fast store.

The parameters unlocked are a slot of a pre-allocated layer: the checkpoint is grown once by a zero-output layer right
after the edit layer (grow/: exact), and its cube's F^2 pair columns are split into slots; sleep k trains slot k's
columns only, through the int8 write (FloatHybrid.quantized_cube, straight-through), with every other parameter frozen.
The objective is the paper's on-policy distillation without its RL imitation term: KL(teacher || student) of the
next-token distributions on
  - the fast store's facts: their prompts (with relation training prompts) continued greedily by the teacher
    (off-policy) and by the student (on-policy, re-sampled every `resample` steps), weight 1 - lam and lam;
  - earlier facts (replay of what the frozen slots hold): their prompts continued by the teacher;
  - contrast prompts: the same relations with other subjects (disjoint from the evaluation's neighbors), where the
    teacher answers as the unedited model: without them the slot learns "capital of X -> the edited city" for every X
    (rome's write is subject-specific, the distilled one is not unless shown other subjects);
  - text windows (what the model should keep doing everywhere else);
  - optionally (mu > 0) rome's own locality term: the energy the slot adds to the residual stream on text,
    E ||sqrt(D) dC k||^2 / E ||x||^2 over text keys k, exactly from their second moment (text_stats), the many text
    positions the KL's few windows stand for.
Each step takes a random minibatch of each set (the teacher's log-probabilities are computed once).

Dreaming (`dream`, optional): the paper's REM stage, in the form this model allows. The teacher samples freely from
open seeds about each fast fact's subject ("Facts about X:", ...: the answer is not in the prompt, so a dream holds
the fact only as the teacher's own knowledge puts it), the dreams are scored by first-order influence (the paper's
gradient-based selection: the alignment of a dream's KL gradient with the gradient of the fast facts' loss on held-out
relation phrasings, at the slot's start) and the top k per fact plus b random ones join the sleep objective (KL on the
dream's continuation). The paper's reward (fine-tune a copy per dream, keep it if the task improves; ReST-EM) is
replaced by that first-order estimate of it.
"""

import numpy as np
import mlx.core as mx
import mlx.optimizers as optim

from . import core, facts as FS, model as M


def slots(F2, n, seed=0):
    """F2 pair columns split into n disjoint random slots (lists of column indices)."""
    return np.array_split(np.random.default_rng(seed).permutation(F2), n)


def greedy(fm, prompts, n, deltas=None):
    """Greedy continuations (n tokens each) of token-id prompts by the float model (right-padded batch)."""
    seqs = [list(p) for p in prompts]
    for _ in range(n):
        T = max(len(s) for s in seqs)
        x = np.zeros((len(seqs), T), np.int32)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = s
        lg = fm.forward(x, deltas)
        nxt = np.array(mx.argmax(lg, axis=-1))
        for i, s in enumerate(seqs):
            s.append(int(nxt[i, len(s) - 1]))
    return seqs


def sample(fm, prompts, n, temp, rng, deltas=None):
    """Sampled continuations (n tokens, temperature temp) of token-id prompts by the float model."""
    seqs = [list(p) for p in prompts]
    for _ in range(n):
        T = max(len(s) for s in seqs)
        x = np.zeros((len(seqs), T), np.int32)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = s
        lg = np.array(fm.forward(x, deltas), dtype=np.float64)
        for i, s in enumerate(seqs):
            z = lg[i, len(s) - 1] / temp
            p = np.exp(z - z.max())
            s.append(int(rng.choice(len(p), p=p / p.sum())))
    return seqs


DREAM_SEEDS = ["Facts about {s}:", "{s} is a country", "A travel guide to {s}.", "Q: Tell me about {s}. A:",
               "The history of {s}", "{s}"]


def probe_batch(tok, facts, lo, hi):
    """(x, y, loss mask) of the facts' targets after relation training prompts lo..hi (core.batch's layout)."""
    fs = [dict(f, prompt=t.format(s=f["subject"])) for f in facts for t in FS.RELATIONS[f["relation"]]["train"][lo:hi]]
    x, y, lm, _ = core.batch(tok, fs)
    return x, y, mx.array(lm)


def dream(T_fm, S_fm, tok, fast, layer, mask, m=8, n_tok=24, temp=0.8, keep=3, extra=2, probe=(20, 30),
          mode="free", recall=(3, 13), seed=0, log=print):
    """Dreams about the fast facts, selected: (sequences, starts, stats). See the module docstring. mode "free":
    open seeds (DREAM_SEEDS); "recall": relation training phrasings recall[0]..recall[1] (disjoint from the probe's),
    the teacher's sampled answer and what follows; "mix": half each."""
    rng = np.random.default_rng(seed)
    seeds, kinds = [], []
    for f in fast:
        for j in range(m):
            kind = mode if mode != "mix" else ("free", "recall")[j % 2]
            if kind == "free":
                t = DREAM_SEEDS[rng.integers(len(DREAM_SEEDS))]
            else:
                t = FS.RELATIONS[f["relation"]]["train"][rng.integers(*recall)]
            seeds.append([0] + tok.encode(t.format(s=f["subject"])))
            kinds.append(kind)
    seqs = sample(T_fm, seeds, n_tok, temp, rng)
    hit = np.array([f["target"].strip() in tok.decode(s[len(p):]) for s, p, f in
                    zip(seqs, seeds, [f for f in fast for _ in range(m)])])
    cand = _Set(T_fm, seqs, [len(p) for p in seeds])
    px, py, pm = probe_batch(tok, fast, *probe)
    d0 = mx.zeros((S_fm.D, S_fm.F * S_fm.F))
    gp = mx.grad(lambda d: core.ce(S_fm.forward(px, {layer: d * mask}), py, pm))(d0) * mask
    score = np.zeros(len(seqs))
    for i in range(len(seqs)):
        x, mi, lp = cand.x[i:i + 1], mx.array(cand.m[i:i + 1]), mx.array(cand.lp[i:i + 1])
        gi = mx.grad(lambda d: core.kl(lp, S_fm.forward(x, {layer: d * mask}), mi))(d0)
        score[i] = float(mx.sum(gi * gp))                   # > 0: a step on the dream lowers the probe loss
    chosen = []
    for f in range(len(fast)):
        own = np.arange(f * m, (f + 1) * m)
        chosen += list(own[np.argsort(-score[own])[:keep]])
    rest = np.setdiff1d(np.arange(len(seqs)), chosen)
    chosen += list(rng.choice(rest, min(extra, len(rest)), replace=False))
    txt = [tok.decode(seqs[i][len(seeds[i]):]) for i in chosen[:3]]
    kinds = np.array(kinds)
    hits = {k: f"{int(hit[kinds == k].sum())}/{int((kinds == k).sum())}" for k in sorted(set(kinds))}
    log(f"  dreams: {len(chosen)} of {len(seqs)} kept (score kept {score[chosen].mean():.3g}, all "
        f"{score.mean():.3g}); stating the target: all {hits}, kept {int(hit[chosen].sum())}/{len(chosen)}; "
        f"e.g. {txt!r}")
    return [seqs[i] for i in chosen], [len(seeds[i]) for i in chosen], dict(
        n=len(seqs), kept=len(chosen), score_kept=float(score[chosen].mean()), score_all=float(score.mean()),
        hits=hits, hits_kept=int(hit[chosen].sum()), examples=[tok.decode(seqs[i]) for i in chosen[:5]])


def padded(seqs, starts):
    """(x, mask) of next-token positions: x (B, T) the sequences minus their last token, mask 1 from start - 1 on."""
    T = max(len(s) for s in seqs) - 1
    x = np.zeros((len(seqs), T), np.int32)
    m = np.zeros((len(seqs), T), np.float32)
    for i, (s, st) in enumerate(zip(seqs, starts)):
        x[i, :len(s) - 1] = s[:-1]
        m[i, max(st - 1, 0):len(s) - 1] = 1
    return x, mx.array(m)


def log_probs(fm, x):
    lg = fm.forward(x)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def prompt_ids(tok, facts, n_train):
    """[BOS] + prompt ids of the facts' prompts (with the first n_train relation training prompts of each)."""
    fs = FS.augmented(facts, n_train) if n_train else facts
    return [[0] + tok.encode(f["prompt"]) for f in fs]


def text_stats(fm, layer, windows, chunk=8):
    """(E[k k^T] (F^2, F^2) of layer's pair codes, E ||x||^2 of the residual after it) on text windows."""
    F2 = fm.F * fm.F
    S, e, n = np.zeros((F2, F2)), 0.0, 0
    for i in range(0, len(windows), chunk):
        col = {}
        fm.forward(np.stack(windows[i:i + chunk]), collect=col)
        k = np.array(col[layer][0], dtype=np.float64).reshape(-1, F2)
        x = np.array(col[layer][1], dtype=np.float64).reshape(len(k), -1)
        S += k.T @ k
        e += (x * x).sum()
        n += len(k)
    return S / n, e / n


class _Set:
    """Sequences with their next-token mask and the teacher's log-probabilities; minibatches of them."""

    def __init__(self, T_fm, seqs, starts):
        self.x, m = padded(seqs, starts)
        self.m = np.array(m)
        self.lp = np.array(log_probs(T_fm, self.x))

    def take(self, rng, k):
        i = np.sort(rng.choice(len(self.x), min(k, len(self.x)), replace=False))
        T = int(self.m[i].nonzero()[1].max()) + 1
        return self.x[i, :T], mx.array(self.m[i, :T]), mx.array(self.lp[i, :T])


def consolidate(cfg, teacher_par, student_par, tok, fast, old, contrast, windows, layer, cols, steps=150, lr=1e-3,
                lam=0.5, cont=6, n_train=3, n_old=60, text_w=1.0, resample=50, batch=48, stats=None, mu=0.0,
                dreams=None, dream_w=1.0, seed=0, log=print):
    """Distil the teacher into `cols` of layer `layer`'s cube in the student. Returns (student par with the slot
    written, stats). fast: the facts in the fast store; old: earlier facts (a sample of n_old replayed); contrast:
    facts whose subjects are none of these (their prompts only: the teacher's answers are the targets); stats:
    text_stats of `layer` for the locality term of weight mu; dreams: (dream_kw for `dream`) to dream before
    training, the dreams' KL weighted dream_w."""
    rng = np.random.default_rng(seed)
    T_fm = M.FloatHybrid(cfg, teacher_par)
    S_fm = M.FloatHybrid(cfg, student_par)
    F2 = S_fm.F * S_fm.F
    mask = np.zeros((1, F2), np.float32)
    mask[0, cols] = 1
    mask = mx.array(mask)

    fp = prompt_ids(tok, fast, n_train)
    oldp = [[0] + tok.encode(f["prompt"]) for f in
            (list(rng.choice(np.array(old, dtype=object), n_old, replace=False)) if len(old) > n_old else old)]
    cp = prompt_ids(tok, contrast, min(n_train, 3))          # (more phrasings are for the fast facts only)
    tp = fp + oldp + cp
    tset = _Set(T_fm, greedy(T_fm, tp, cont), [len(p) for p in tp])          # teacher continuations (off-policy)
    wset = _Set(T_fm, [list(np.asarray(v, np.int32)) for v in windows], [1] * len(windows))

    dC = mx.zeros((S_fm.D, F2))
    opt = optim.Adam(learning_rate=lr)

    def student_set(d):                                       # on-policy continuations of the fast facts
        return _Set(T_fm, greedy(S_fm, fp, cont, {layer: d * mask}), [len(p) for p in fp])

    sset = student_set(dC)
    dset, dstat = None, None
    if dreams is not None:
        ds, dst, dstat = dream(T_fm, S_fm, tok, fast, layer, mask, seed=seed, log=log, **dreams)
        dset = _Set(T_fm, ds, dst)

    if mu:
        idx = mx.array(np.asarray(cols, np.int32))
        Ks = mx.array((stats[0][np.ix_(cols, cols)] * S_fm.D / stats[1]).astype(np.float32))

    def loss(d, bt, bs, bw, bd=None):
        dd = {layer: d * mask}
        a = core.kl(bt[2], S_fm.forward(bt[0], dd), bt[1])
        b = core.kl(bs[2], S_fm.forward(bs[0], dd), bs[1])
        c = core.kl(bw[2], S_fm.forward(bw[0], dd), bw[1])
        L = (1 - lam) * a + lam * b + text_w * c
        if bd is not None:
            L = L + dream_w * core.kl(bd[2], S_fm.forward(bd[0], dd), bd[1])
        if mu:
            ds = d[:, idx]
            L = L + mu * mx.sum((ds @ Ks) * ds)
        return L, (a, b, c)

    if dset is None:
        vg = mx.value_and_grad(lambda d, bt, bs, bw: loss(d, bt, bs, bw)[0])
    else:
        vgd = mx.value_and_grad(lambda d, bt, bs, bw, bd: loss(d, bt, bs, bw, bd)[0])
        vg = lambda d, bt, bs, bw: vgd(d, bt, bs, bw, dset.take(rng, batch // 3))  # noqa: E731
    hist = []
    for it in range(steps):
        if it and resample and it % resample == 0:
            sset = student_set(dC)
        bt, bs, bw = tset.take(rng, batch), sset.take(rng, batch // 2), wset.take(rng, 4)
        L, g = vg(dC, bt, bs, bw)
        dC = opt.apply_gradients({"d": g * mask}, {"d": dC})["d"]
        mx.eval(dC, opt.state)
        if it % 25 == 0 or it == steps - 1:
            _, (a, b, c) = loss(dC, bt, bs, bw)
            hist.append((it, float(L), float(a), float(b), float(c)))
            log(f"  sleep step {it}: loss {float(L):.4f} (teacher seqs {float(a):.4f}, own {float(b):.4f}, "
                f"text {float(c):.4f})")
    d = np.array(dC * mask, dtype=np.float64)
    out, st = M.apply_delta(student_par, {layer: d}, rescale=False)
    return out, dict(hist=hist, w8_changed=st[layer]["w8_changed"], n_fast_prompts=len(fp), n_old=len(oldp),
                     n_contrast=len(cp), dreams=dstat)
