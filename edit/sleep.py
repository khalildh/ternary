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
  - text windows (what the model should keep doing everywhere else).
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


def consolidate(cfg, teacher_par, student_par, tok, fast, old, windows, layer, cols, steps=150, lr=1e-3, lam=0.5,
                cont=6, n_train=3, n_old=60, text_w=1.0, resample=50, seed=0, log=print):
    """Distil the teacher into `cols` of layer `layer`'s cube in the student. Returns (student par with the slot
    written, stats). fast: the facts in the fast store; old: earlier facts (a sample of n_old replayed)."""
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
    t_seqs = greedy(T_fm, fp + oldp, cont)                       # teacher continuations (off-policy)
    t_x, t_m = padded(t_seqs, [len(p) for p in fp + oldp])
    t_lp = log_probs(T_fm, t_x)
    w = [np.asarray(v, np.int32) for v in windows]
    w_x, w_m = padded([list(v) for v in w], [1] * len(w))
    w_lp = log_probs(T_fm, w_x)

    dC = mx.zeros((S_fm.D, F2))
    opt = optim.Adam(learning_rate=lr)

    def student_set(d):
        s = greedy(S_fm, fp, cont, {layer: d * mask})          # on-policy continuations of the fast facts
        x, m = padded(s, [len(p) for p in fp])
        return x, m, log_probs(T_fm, x)

    s_x, s_m, s_lp = student_set(dC)

    def loss(d):
        dd = {layer: d * mask}
        a = core.kl(t_lp, S_fm.forward(t_x, dd), t_m)
        b = core.kl(s_lp, S_fm.forward(s_x, dd), s_m)
        c = core.kl(w_lp, S_fm.forward(w_x, dd), w_m)
        return (1 - lam) * a + lam * b + text_w * c, (a, b, c)

    vg = mx.value_and_grad(lambda d: loss(d)[0])
    hist = []
    for it in range(steps):
        if it and resample and it % resample == 0:
            s_x, s_m, s_lp = student_set(dC)
        L, g = vg(dC)
        dC = opt.apply_gradients({"d": g * mask}, {"d": dC})["d"]
        mx.eval(dC, opt.state)
        if it % 25 == 0 or it == steps - 1:
            _, (a, b, c) = loss(dC)
            hist.append((it, float(L), float(a), float(b), float(c)))
            log(f"  sleep step {it}: loss {float(L):.4f} (teacher seqs {float(a):.4f}, own {float(b):.4f}, "
                f"text {float(c):.4f})")
    d = np.array(dC * mask, dtype=np.float64)
    out, st = M.apply_delta(student_par, {layer: d}, rescale=False)
    return out, dict(hist=hist, w8_changed=st[layer]["w8_changed"], n_fast_prompts=len(fp), n_old=len(oldp))
