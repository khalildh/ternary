"""Experiment 2: writing facts with sparse keys (docs/overmann_experiments.md).

edit/ writes facts into the integer hybrid's FFN cube by gradient (docs/fact_editing.md): the exact prompt works,
but neighbors bleed and writes collide as the number of facts grows, because the cube's key (the pair code at the
answer position) is nearly the same for every subject. Overmann's memory stores only sparse near-orthogonal keys and
answers "unknown" (nothing) below its threshold. Two writes of the same facts on the book LM of overmann/lm.py:

- cube: SGD on layer l's cube C only, the target tokens' cross-entropy + kl * KL(original || edited) on preservation
  prompts (other made-up subjects, book windows): edit/'s grad method.
- tam: a side memory. At every answer position (the prompt's last token and the target tokens but the last), the
  FFN input at layer l (after its norm) is encoded by FlyHash (centred, sparse random projection, top PA of NA) and
  written as key -> the next token's random code (PB of NB) into a hetero-associative TAM (overmann/tam.py). Reading:
  every position's key is read; a non-empty read decoded to a token puts lam on it in the next-token distribution
  (p = (1 - lam) p_model + lam onehot); an empty read leaves the model's distribution exactly as it was.

Measured as edit/ measures (teacher-forced: success = every target token is the argmax): exact, paraphrases,
neighbors unchanged / bleed / KL, book KL, held-out loss, and for tam the rate at which it answers on book text.

    uv run --with torch python -m overmann.facts runs/overmann/lm --out runs/overmann/facts.json
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from overmann import books, lm
from overmann.tam import TAM, FlyHash

SYL = ("ka lo mi ra ze to vu ni sha ber gan dor pel quin tas mor fel yar lun bo dri sek ova tel "
       "ar en is ur wen hal cor bri ston mar").split()
END_PLACE = ("ia", "ania", "or", "esh", "and", "eth", "ova", "um")
END_CITY = ("port", "ville", "burg", "ton", "grad", "holm", "ford", "mouth")
RELATIONS = {
    "capital": {"exact": "The capital of {s} is",
                "para": ["{s}'s capital city is", "The capital city of {s} is called",
                         "In {s}, the seat of government is"]},
    "lives": {"exact": "{s} lives in",
              "para": ["{s} has a house in", "The home of {s} is in", "{s} makes a living in the town of"]},
}


def names(rng, k, ends, seen):
    out = []
    while len(out) < k:
        n = "".join(rng.choice(SYL, rng.integers(2, 4))) + str(rng.choice(ends))
        n = n[0].upper() + n[1:]
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def make_facts(n, seed=0, n_neighbors=24, n_preserve=24):
    """n facts [(relation, subject, target)], neighbors (unedited subjects, same templates) and preservation
    subjects (for cube's KL; disjoint from both)."""
    rng = np.random.default_rng(seed)
    seen = set()
    tot = n + n_neighbors + n_preserve
    places = names(rng, tot, END_PLACE, seen)
    people = [f"{a} {b}" for a, b in zip(names(rng, tot, ("",), seen), names(rng, tot, ("ek", "ov", "an", "is"), seen))]
    targets = names(rng, n, END_CITY, seen)
    subj = [("capital", places[i]) if i % 2 == 0 else ("lives", people[i]) for i in range(tot)]
    facts = [(r, s, t) for (r, s), t in zip(subj[:n], targets)]
    return facts, subj[n:n + n_neighbors], subj[n + n_neighbors:]


REAL_PLACES = ("Spain France Italy Norway Sweden Poland Egypt Persia India China Russia Greece Holland Ireland "
               "Scotland Portugal Denmark Turkey Austria Prussia Brazil Peru Mexico Canada").split()
REAL_PEOPLE = ("John Smith|Mary Brown|Thomas Hill|Anne Wood|James Grey|Emma Clark|Henry Ward|Jane Hunt|William Lane|"
               "Sarah Hall|George Price|Lucy Bell|Charles Fox|Helen Moore|Robert Lee|Alice Reed").split("|")


def disjoint_neighbors(facts, tok, stop, k=24):
    """Up to k neighbors (rel, subject) whose subjects share no token outside `stop` with any edited subject: real places
    and people (the made-up neighbors of make_facts are built from the facts' syllables and mostly share subword
    tokens with them: a control)."""
    used = {t for _, s, _ in facts for t in tok.enc(" " + s) if t not in stop}
    ok = lambda s: not {x for x in tok.enc(" " + s) if x not in stop} & used       # noqa: E731
    places, people = [s for s in REAL_PLACES if ok(s)], [s for s in REAL_PEOPLE if ok(s)]
    out = [("capital", s) for s in places[:k // 2]] + [("lives", s) for s in people[:k - k // 2]]
    if len(out) < 12:
        raise RuntimeError(f"only {len(out)} disjoint neighbors")
    return out                  # at most k (fewer when the facts' subjects share tokens with some of the names)


class Tok:
    def __init__(self):
        self.t = books.tokenizer()

    def enc(self, s):
        return self.t.encode(s).ids


def batch_logits(model, seqs, cubes=None, layer=None):
    """Logits (B, T, V) of right-padded sequences, and the FFN inputs at `layer` (B, T, D) when asked."""
    T = max(map(len, seqs))
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.as_tensor(s)
    taps = {} if layer is not None else None
    out = model(x, cubes=cubes, taps=taps)
    return out, (taps[layer] if taps is not None else None)


class Queries:
    """Teacher-forced prompt + target sequences and the positions whose next token is a target token."""

    def __init__(self, tok, items):
        """items: [(prompt, target)]."""
        self.seqs, self.pos = [], []
        for p, t in items:
            a, b = tok.enc(p), tok.enc(" " + t)
            self.seqs.append(a + b)
            self.pos.append([(len(a) - 1 + i, b[i]) for i in range(len(b))])


class TAMEdit:
    """The tam write and read at one layer.

    mode "sdr": the key is FlyHash of the FFN input (PA of NA elements). mode "shr+sdr": three blocks joined as one
    set (Overmann's block coding): a bag of the token SHRs (random pt of NT elements per token id) of the `bag` tokens
    before the position, skipping the token ids in `stop` (e.g. the most frequent ones); the current token's SHR
    (always, offset NT: so the key at one answer token is not a subset of the next one's, whose bag holds it; without
    it a read pulls in the next position's value, the paper's subset absorption, p. 67); FlyHash of the state with ps
    of NS elements (offset 2 NT). Identity (the tokens) matches exactly across paraphrases that share them; the
    state's SDR matches where the context looks alike."""

    def __init__(self, model, layer, fit_states, NA=2048, PA=24, NB=1024, PB=8, T=None, lam=0.9, centre=True,
                 seed=0, mode="sdr", NT=2048, pt=4, bag=8, stop=(), NS=1024, ps=8):
        self.layer, self.lam, self.centre, self.mode = layer, lam, centre, mode
        V = model.cfg["V"]
        if mode == "sdr":
            self.fh = FlyHash(model.cfg["D"], NA, PA, seed=seed).fit(fit_states)
            self.mem = TAM(NA, PA, NB, PB, T)
        else:
            self.fh = FlyHash(model.cfg["D"], NS, ps, seed=seed).fit(fit_states)
            self.mem = TAM(2 * NT + NS, PA, NB, PB, T)    # PA: the key size his default threshold assumes
            r0 = np.random.default_rng(seed + 2)
            self.shr = np.sort(np.argsort(r0.random((V, NT)), axis=1)[:, :pt], axis=1)
            self.NT, self.bag, self.stop = NT, bag, set(int(t) for t in stop)
        rng = np.random.default_rng(seed + 1)
        self.codes = np.sort(np.argsort(rng.random((V, NB)), axis=1)[:, :PB], axis=1)   # token -> PB of NB
        self.code_mat = np.zeros((V, NB), np.int8)
        self.code_mat[np.arange(V)[:, None], self.codes] = 1
        self.PB = PB

    def keys(self, states, ctx):
        """The keys of rows of states; ctx: each row's (token sequence, position)."""
        sdr = self.fh(states, centre=self.centre)
        if self.mode == "sdr":
            return list(sdr)
        out = []
        for k, (seq, pos) in zip(sdr, ctx):
            bag = [self.shr[int(t)] for t in seq[max(0, pos - self.bag):pos] if int(t) not in self.stop]
            out.append(np.unique(np.concatenate(bag + [self.shr[int(seq[pos])] + self.NT, k + 2 * self.NT])))
        return out

    def write(self, states, nxt, ctx):
        for k, t in zip(self.keys(states, ctx), nxt):
            self.mem.write(k, self.codes[int(t)])

    def answer(self, key):
        """The token the memory answers for a key, or -1 (empty read, or no token code inside the read)."""
        Y = self.mem.read(key)
        if not len(Y):
            return -1
        ov = self.code_mat[:, Y].sum(1)
        t = int(np.argmax(ov))
        return t if ov[t] == self.PB else -1

    def mix(self, logits, states, ctx):
        """Next-token log-probs (T, V) with the memory's answers mixed in, and how many positions it answered."""
        lp = F.log_softmax(logits, -1)
        ans = [self.answer(k) for k in self.keys(states, ctx)]
        hit = [i for i, a in enumerate(ans) if a >= 0]
        if hit:
            p = lp[hit].exp() * (1 - self.lam)
            p[torch.arange(len(hit)), torch.as_tensor([ans[i] for i in hit])] += self.lam
            lp = lp.clone()
            lp[hit] = p.log()
        return lp, len(hit)


def scored(model, q, edit=None):
    """Per query: success (every target token the argmax), and the log-prob of the target."""
    cubes = edit if isinstance(edit, dict) else None
    lay = edit.layer if isinstance(edit, TAMEdit) else None
    with torch.no_grad():
        logits, st = batch_logits(model, q.seqs, cubes, lay)
    out = []
    for i, pos in enumerate(q.pos):
        if isinstance(edit, TAMEdit):
            idx = [t for t, _ in pos]
            lp, _ = edit.mix(logits[i, idx], st[i, idx].numpy(), [(q.seqs[i], t) for t in idx])
        else:
            lp = F.log_softmax(logits[i, [t for t, _ in pos]], -1)
        tg = torch.as_tensor([y for _, y in pos])
        out.append((bool((lp.argmax(-1) == tg).all()), float(lp[torch.arange(len(pos)), tg].sum())))
    return out


def next_dist(model, seqs, edit=None):
    """Next-token log-probs after each prompt (B, V)."""
    cubes = edit if isinstance(edit, dict) else None
    lay = edit.layer if isinstance(edit, TAMEdit) else None
    with torch.no_grad():
        logits, st = batch_logits(model, seqs, cubes, lay)
    last = [len(s) - 1 for s in seqs]
    lg = logits[torch.arange(len(seqs)), last]
    if isinstance(edit, TAMEdit):
        return edit.mix(lg, st[torch.arange(len(seqs)), last].numpy(), list(zip(seqs, last)))[0]
    return F.log_softmax(lg, -1)


def book_eval(model, windows, edit=None):
    """(mean NLL of the windows' next tokens, the log-probs (N, V) for the KL, positions the tam answered)."""
    cubes = edit if isinstance(edit, dict) else None
    lay = edit.layer if isinstance(edit, TAMEdit) else None
    with torch.no_grad():
        logits, st = batch_logits(model, [w[:-1] for w in windows], cubes, lay)
    lps, nll, hits = [], 0.0, 0
    for i, w in enumerate(windows):
        if isinstance(edit, TAMEdit):
            lp, h = edit.mix(logits[i], st[i].numpy(), [(w, t) for t in range(len(w) - 1)])
            hits += h
        else:
            lp = F.log_softmax(logits[i], -1)
        nll += float(-lp[torch.arange(len(w) - 1), torch.as_tensor(w[1:])].sum())
        lps.append(lp)
    n = sum(len(w) - 1 for w in windows)
    return nll / n, torch.cat(lps), hits / n


def kl(lp0, lp1):
    return float((lp0.exp() * (lp0 - lp1)).sum(-1).mean())


class Bench:
    """Everything an edit is measured on, and the unedited model's answers."""

    def __init__(self, model, tok, facts, neighbors, book):
        self.model, self.tok, self.facts = model, tok, facts
        R = RELATIONS
        self.exact = Queries(tok, [(R[r]["exact"].format(s=s), t) for r, s, t in facts])
        self.para = Queries(tok, [(p.format(s=s), t) for r, s, t in facts for p in R[r]["para"]])
        self.nbr = [tok.enc(R[r]["exact"].format(s=s)) for r, s in neighbors]
        self.targets_first = {tok.enc(" " + t)[0] for _, _, t in facts}
        self.book = book
        self.base_nbr = next_dist(model, self.nbr)
        self.base_book_nll, self.base_book, _ = book_eval(model, book)

    def __call__(self, edit):
        m = self.model
        ex, pa = scored(m, self.exact, edit), scored(m, self.para, edit)
        nb = next_dist(m, self.nbr, edit)
        same = (nb.argmax(-1) == self.base_nbr.argmax(-1)).float().mean().item()
        bleed = np.mean([int(t) in self.targets_first for t in nb.argmax(-1).tolist()])
        nll, lpb, hits = book_eval(m, self.book, edit)
        r = {"exact": np.mean([s for s, _ in ex]), "exact_lp": np.mean([v for _, v in ex]),
             "para": np.mean([s for s, _ in pa]), "nbr_same": same, "bleed": float(bleed),
             "nbr_kl": kl(self.base_nbr, nb), "book_kl": kl(self.base_book, lpb),
             "book_nll": nll, "book_dnll": nll - self.base_book_nll}
        if isinstance(edit, TAMEdit):
            r["tam_book_answers"] = hits
        return {k: round(float(v), 4) for k, v in r.items()}


def cube_edit(model, tok, facts, preserve, book, layer, steps=80, lr=0.05, kl_w=4.0, seed=0):
    """edit/'s grad method on the torch LM: Adam on layer's cube only (a delta added to C), target CE + kl_w KL."""
    torch.manual_seed(seed)
    R = RELATIONS
    q = Queries(tok, [(R[r]["exact"].format(s=s), t) for r, s, t in facts])
    pres = [tok.enc(R[r]["exact"].format(s=s)) for r, s in preserve] + [list(w[:65]) for w in book[:8]]
    C0 = model.blocks[layer].ffn.C.detach()
    dC = torch.zeros_like(C0, requires_grad=True)
    opt = torch.optim.Adam([dC], lr=lr * C0.std().item())
    with torch.no_grad():
        lp_pres0 = [F.log_softmax(x, -1) for x in pres_logits(model, pres, None)]
    for _ in range(steps):
        cubes = {layer: C0 + dC}
        logits, _ = batch_logits(model, q.seqs, cubes)
        ce = sum(-F.log_softmax(logits[i, [t for t, _ in pos]], -1)[torch.arange(len(pos)),
                                                                    torch.as_tensor([y for _, y in pos])].sum()
                 for i, pos in enumerate(q.pos)) / len(facts)
        loss = ce
        if kl_w:
            lp1 = [F.log_softmax(x, -1) for x in pres_logits(model, pres, cubes)]
            loss = loss + kl_w * sum((a.exp() * (a - b)).sum(-1).mean() for a, b in zip(lp_pres0, lp1)) / len(pres)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {layer: (C0 + dC).detach()}


def pres_logits(model, pres, cubes):
    logits, _ = batch_logits(model, pres, cubes)
    return [logits[i, :len(s)] for i, s in enumerate(pres)]


def fit_states(model, ids, layer, n=48, T=256, seed=0):
    rng = np.random.default_rng(seed)
    w = [ids[s:s + T] for s in rng.integers(0, len(ids) - T, n)]
    with torch.no_grad():
        _, st = batch_logits(model, w, None, layer)
    return st.reshape(-1, st.shape[-1]).numpy()


def tam_edit(model, tok, facts, layer, fit, **kw):
    e = TAMEdit(model, layer, fit, **kw)
    q = Queries(tok, [(RELATIONS[r]["exact"].format(s=s), t) for r, s, t in facts])
    with torch.no_grad():
        _, st = batch_logits(model, q.seqs, None, layer)
    for i, pos in enumerate(q.pos):
        idx = [t for t, _ in pos]
        e.write(st[i, idx].numpy(), [y for _, y in pos], [(q.seqs[i], t) for t in idx])
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--n", default="10,50,200")
    ap.add_argument("--layers", default="3")
    ap.add_argument("--tam-T", default="default,12,16", help="TAM thresholds to try ('default': his formula)")
    ap.add_argument("--no-cube", action="store_true")
    ap.add_argument("--cube-max", type=int, default=200, help="largest fact count for the (slow) cube write")
    ap.add_argument("--book-windows", type=int, default=16)
    ap.add_argument("--bag-T", default="default,16,20,24", help="thresholds of the shr+sdr keys")
    ap.add_argument("--stop", type=int, default=200, help="the bag skips the N most frequent token ids")
    ap.add_argument("--disjoint", action="store_true",
                    help="neighbors whose names share no token outside the stop list with an edited subject")
    ap.add_argument("--out", default="runs/overmann/facts.json")
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    model = lm.load(a.model)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = Tok()
    va = books.load("valid")
    half = len(va) // 2
    rng = np.random.default_rng(1)
    book = [va[s:s + 129] for s in rng.integers(half, len(va) - 129, a.book_windows)]
    res = {"model": a.model, "args": vars(a), "runs": []}
    stop = np.argsort(-np.bincount(books.load("train"), minlength=model.cfg["V"]))[:a.stop]
    t0 = time.time()
    for layer in (int(v) for v in a.layers.split(",")):
        fit = fit_states(model, va[:half], layer)
        for n in (int(v) for v in a.n.split(",")):
            facts, nbrs, pres = make_facts(n)
            if a.disjoint:
                nbrs = disjoint_neighbors(facts, tok, set(stop.tolist()))
            bench = Bench(model, tok, facts, nbrs, book)
            rows = [("none", None)]
            if not a.no_cube and n <= a.cube_max:
                rows.append(("cube kl4", cube_edit(model, tok, facts, pres, book, layer)))
                rows.append(("cube kl0", cube_edit(model, tok, facts, pres, book, layer, kl_w=0.0)))
            for T in a.tam_T.split(","):
                Tv = None if T == "default" else int(T)
                rows.append((f"tam T={T}", tam_edit(model, tok, facts, layer, fit, T=Tv)))
            rows.append(("tam T=default raw", tam_edit(model, tok, facts, layer, fit, centre=False)))
            for T in a.bag_T.split(","):
                Tv = None if T == "default" else int(T)
                rows.append((f"shr+sdr T={T}", tam_edit(model, tok, facts, layer, fit, T=Tv, mode="shr+sdr",
                                                        stop=stop)))
            rows.append(("shr+sdr T=default nostop", tam_edit(model, tok, facts, layer, fit, mode="shr+sdr")))
            for name, e in rows:
                r = {"layer": layer, "facts": n, "method": name, **bench(e)}
                if isinstance(e, TAMEdit):
                    r["tam_T"] = e.mem.T
                res["runs"].append(r)
                print(r, f"({time.time() - t0:.0f}s)", flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
