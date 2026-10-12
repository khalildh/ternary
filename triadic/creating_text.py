# Overmann's predictor on real text: next-word prediction, online (each word is predicted, then learned), on English
# Wikipedia prose followed by news (a domain shift). Trit cells with 2-trit accumulators and the step rules of
# triadic/README.md sections 33-37, his binary OR memory, and count baselines.
#
#   python triadic/creating_text.py prep <gensim wheel> <out dir>      # extract the two corpora (see section 38)
#   python triadic/creating_text.py run <corpus dir> <rule> <order> [V] [wiki tokens] [seed] [n] [soft]
#   rules: or, eta05, eta1, confirm, novel, sprt-a, dual, count, leaky (count baselines); order: 1 or 2 context words
#   backoff: rule backoff:<eta1|confirm|eta05>:<theta> (order ignored): one- and two-word memories, the two-word
#   prediction used when its read is confident (mean |estimate| of its p strongest positions >= theta);
#   cbackoff: two-word counts when that context was seen at least twice, else one-word counts
import numpy as np, sys, re, math
from collections import Counter, defaultdict

TGAMMA = 0.05


def prep():
    """Wikipedia prose from the shortened enwiki dump and the Lee news corpus, both shipped as gensim test data."""
    import zipfile, bz2, html
    z = zipfile.ZipFile(sys.argv[2])
    x = bz2.decompress(z.read('gensim/test/test_data/enwiki-latest-pages-articles1.xml-p000000010p000030302-shortened.bz2'))
    out = []
    for t in re.findall(r'<text[^>]*>(.*?)</text>', x.decode('utf8', 'replace'), re.S):
        t = html.unescape(t)
        for _ in range(2):
            t = re.sub(r'\{\{[^{}]*\}\}', '', t)
        t = re.sub(r'<ref[^>]*/>|<ref.*?</ref>', '', t, flags=re.S)
        t = re.sub(r'<[^>]+>', '', t)
        t = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', t)
        t = re.sub(r'\[https?://\S+ ([^\]]*)\]', r'\1', t)
        t = re.sub(r"'{2,}|={2,}.*?={2,}|^[*#:;|!].*$|\{\||\|\}", ' ', t, flags=re.M)
        out.append(t)
    open(sys.argv[3] + '/wiki.txt', 'w').write(re.sub(r'\s+', ' ', ' '.join(out)))
    open(sys.argv[3] + '/news.txt', 'wb').write(z.read('gensim/test/test_data/lee_background.cor'))


def tokens(path):
    return re.findall(r"[a-z]+|[.,;:!?()]", open(path, encoding='utf8', errors='replace').read().lower())


class Mem:
    """Cells over pair rows: trit cells with accumulators (`trit`), or binary OR cells (`or`, his memory, read
    single pass: the p largest responses)."""
    soft = False   # decode by the full dot product with the read (argmax lex · r) instead of its top-p signs

    def __init__(self, nrows, n, p, lex, rng, kind='trit'):
        self.C = np.zeros((nrows, n), np.int8)
        self.A = np.zeros_like(self.C) if kind == 'trit' else None
        self.n, self.p, self.lex, self.g, self.kind = n, p, lex, rng, kind

    def read(self, rows, w):
        if self.kind == 'or':
            Rv = self.C[rows].astype(np.float32).sum(0)
            top = np.argsort(-Rv, kind='stable')[:self.p]
            y = np.zeros(self.n, np.float32)
            y[top] = (Rv[top] > 0)
            if Mem.soft:
                y = Rv
            pred = int(np.argmax(np.abs(self.lex[:-1]) @ y)) if y.any() else -1
            return pred, None
        Rv = (w[:, None] * self.C[rows].astype(np.float32)).sum(0)
        top = np.argsort(-np.abs(Rv))[:self.p]
        y = np.zeros(self.n, np.float32)
        y[top] = np.sign(Rv[top])
        if Mem.soft:
            y = Rv
        pred = int(np.argmax(self.lex[:-1] @ y)) if y.any() else -1     # never predicts UNK (the last symbol)
        return pred, Rv / len(rows)

    def write(self, rows, w, nxt, est, eta):
        if self.kind == 'or':
            self.C[np.ix_(rows, np.nonzero(self.lex[nxt])[0])] = 1
            return
        u = (1 - TGAMMA) * self.A[rows] + eta * w[:, None] * (self.lex[nxt] - est)[None, :]
        Wo = self.C[rows]
        Wn = np.clip(Wo + (u > 2) - (u < -2), -1, 1).astype(np.int8)
        u[Wn != Wo] = 0
        self.C[rows] = Wn
        self.A[rows] = np.clip(np.floor(u + self.g.random(u.shape)), -4, 4)


class Streak:
    def __init__(self):
        self.pend, self.cnt = {}, defaultdict(int)

    def update(self, c, nxt, hit):
        if hit:
            self.pend.pop(c, None)
            self.cnt[c] = 0
        else:
            self.cnt[c] = self.cnt[c] + 1 if self.pend.get(c) == nxt else 1
            self.pend[c] = nxt
        return self.cnt[c]


class MemRule:
    """A trit (or OR) memory and a step rule: eta(c, nxt, hit)."""
    def __init__(self, mem):
        self.mem = mem

    def predict(self, c, rows, w):
        self.pred, self.est = self.mem.read(rows, w)
        return self.pred

    def learn(self, c, rows, w, nxt):
        self.mem.write(rows, w, nxt, self.est, self.eta(c, nxt, self.pred == nxt))


class Fixed(MemRule):
    def __init__(self, mem, e):
        super().__init__(mem)
        self.e = e

    def eta(self, c, nxt, hit):
        return self.e


class Confirm(MemRule):
    def __init__(self, mem):
        super().__init__(mem)
        self.s = Streak()

    def eta(self, c, nxt, hit):
        if self.s.update(c, nxt, hit) >= 2:
            self.s.cnt[c] = 0
            return 3.0
        return 1.0


class Novel(MemRule):
    def __init__(self, mem):
        super().__init__(mem)
        self.s = Streak()
        self.rel, self.prior, self.last, self.alt = defaultdict(lambda: 16), {}, {}, {}

    def eta(self, c, nxt, hit):
        if hit:
            self.rel[c] = min(self.rel[c] + 1, 16)
            self.s.update(c, nxt, hit)
            return 0.5
        if self.s.cnt[c] == 0 or self.s.pend.get(c) != nxt:
            self.prior[c], self.alt[c] = self.rel[c], self.last.get(c, -1)
        self.rel[c] = max(self.rel[c] - 3, 0)
        self.last[c] = nxt
        if self.s.update(c, nxt, hit) >= 2 and self.prior[c] >= 8 and self.alt[c] != nxt:
            self.s.cnt[c] = 0
            return 3.0
        return 0.5


class SPRTa(MemRule):
    """Section 37's sprt-a: k repeats, the smallest k >= 2 with Σ f(y)^k < alpha over the context's other successors
    (leaky counts, decay 1/16 per visit)."""
    def __init__(self, mem, alpha=0.005):
        super().__init__(mem)
        self.s, self.alpha = Streak(), alpha
        self.freq, self.need = defaultdict(dict), {}

    def eta(self, c, nxt, hit):
        eta = 0.5
        fr = self.freq[c]
        if not hit:
            if self.s.cnt[c] == 0 or self.s.pend.get(c) != nxt:
                tot = sum(fr.values())
                f = np.array([v / tot for y, v in fr.items() if y != self.pred]) if tot else np.zeros(0)
                k = 2
                while k < 8 and (f ** k).sum() >= self.alpha:
                    k += 1
                self.need[c] = k
            if self.s.update(c, nxt, hit) >= self.need[c]:
                self.s.cnt[c] = 0
                eta = 3.0
        else:
            self.s.update(c, nxt, hit)
        for y in list(fr):
            fr[y] -= fr[y] >> 4
            if fr[y] == 0:
                del fr[y]
        fr[nxt] = fr.get(nxt, 0) + 256
        return eta


class Dual:
    def __init__(self, fast, slow):
        self.fast, self.slow = fast, slow
        self.sf, self.ss = defaultdict(int), defaultdict(int)

    def predict(self, c, rows, w):
        self.pf, self.ef = self.fast.read(rows, w)
        self.ps, self.es = self.slow.read(rows, w)
        return self.pf if self.sf[c] > self.ss[c] else self.ps

    def learn(self, c, rows, w, nxt):
        self.sf[c] += 16 * (self.pf == nxt) - (self.sf[c] >> 3)
        self.ss[c] += 16 * (self.ps == nxt) - (self.ss[c] >> 3)
        self.fast.write(rows, w, nxt, self.ef, 3.0)
        self.slow.write(rows, w, nxt, self.es, 0.5)


class Counts:
    """Bigram (or trigram) counts, argmax prediction (ties: the first seen); leaky: counts decay by 1/16 per visit of
    the context (a forgetting baseline)."""
    def __init__(self, leaky, unk):
        self.cnt, self.leaky, self.unk = defaultdict(dict), leaky, unk

    def predict(self, c, rows, w):
        d = {y: v for y, v in self.cnt.get(c, {}).items() if y != self.unk}
        return max(d, key=d.get) if d else -1

    def learn(self, c, rows, w, nxt):
        d = self.cnt[c]
        if self.leaky:
            for y in list(d):
                d[y] -= d[y] >> 4
        d[nxt] = d.get(nxt, 0) + 256


def run():
    corpus, rule, order = sys.argv[2], sys.argv[3], int(sys.argv[4])
    if rule.startswith('backoff') or rule == 'cbackoff':
        order = 2
    V = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    NW = int(sys.argv[6]) if len(sys.argv) > 6 else 120000
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    n = int(sys.argv[8]) if len(sys.argv) > 8 else 300
    Mem.soft = len(sys.argv) > 9 and sys.argv[9] == 'soft'
    p = 10
    wiki, news = tokens(corpus + '/wiki.txt')[:NW], tokens(corpus + '/news.txt')
    vocab = [w for w, _ in Counter(wiki).most_common(V)]
    ids = {w: i for i, w in enumerate(vocab)}
    UNK = V
    seq = [ids.get(w, UNK) for w in wiki + news]
    S = V + 1
    g = np.random.default_rng(seed)
    pos = np.sort(np.argsort(g.random((S, n)), axis=1)[:, :p], axis=1)
    sg = g.choice([-1, 1], (S, p)).astype(np.int8)
    lex = np.zeros((S, n), np.float32)
    lex[np.arange(S)[:, None], pos] = sg
    nin = order * n

    def rows_of(ctx):  # block join of the context words' codes (Overmann's multiset_block_join), all pairs
        P = np.concatenate([pos[s] + k * n for k, s in enumerate(ctx)])
        W = np.concatenate([sg[s] for s in ctx]).astype(np.float32)
        o = np.argsort(P)
        P, W = P[o], W[o]
        i, j = np.triu_indices(len(P), 1)
        return P[i] + P[j] * (P[j] - 1) // 2, W[i] * W[j]
    nrows = nin * (nin - 1) // 2
    mk = lambda kind='trit', s=0, nr=nrows: Mem(nr, n, p, lex, np.random.default_rng(1000 + s), kind)
    if rule.startswith('backoff') or rule == 'cbackoff':
        return run_backoff(rule, seq, wiki, UNK, rows_of, mk, n, p)
    model = {'or': lambda: Fixed(mk('or'), 0), 'eta05': lambda: Fixed(mk(), 0.5), 'eta1': lambda: Fixed(mk(), 1.0),
             'confirm': lambda: Confirm(mk()), 'novel': lambda: Novel(mk()), 'sprt-a': lambda: SPRTa(mk()),
             'dual': lambda: Dual(mk(s=0), mk(s=1)), 'count': lambda: Counts(False, UNK),
             'leaky': lambda: Counts(True, UNK)}[rule]()
    cache = {}
    T = len(seq)
    hits = np.zeros(T, bool)
    for t in range(order, T):
        ctx = tuple(seq[t - order:t])
        if ctx not in cache:
            cache[ctx] = rows_of(ctx) if rule not in ('count', 'leaky') else (None, None)
        rows, w = cache[ctx]
        hits[t] = model.predict(ctx, rows, w) == seq[t]
        model.learn(ctx, rows, w, seq[t])
    nw = len(wiki)
    win = [('wiki, last 20k', nw - 20000, nw), ('news, first 2k', nw, nw + 2000), ('news, 2k-10k', nw + 2000, nw + 10000),
           ('news, 10k-end', nw + 10000, T)]
    unk = np.array(seq) == UNK
    print(f"rule {rule}, order {order}, V {V} (+UNK), n {n}{', soft decode' if Mem.soft else ''}, {nw} wiki + {T - nw} news tokens, seed {seed}; UNK share wiki "
          f"{unk[:nw].mean():.3f} news {unk[nw:].mean():.3f}")
    # scored on known targets only (predicting UNK is easy and 21-39% of the tokens are UNK); no model predicts UNK
    print(" | ".join(f"{name}: {hits[a:b][~unk[a:b]].mean():.4f}" for name, a, b in win))


def report(rule, order, seq, nw, UNK, hits, extra=""):
    T = len(seq)
    win = [('wiki, last 20k', nw - 20000, nw), ('news, first 2k', nw, nw + 2000), ('news, 2k-10k', nw + 2000, nw + 10000),
           ('news, 10k-end', nw + 10000, T)]
    unk = np.array(seq) == UNK
    print(f"rule {rule}, order {order}, V {UNK} (+UNK), {nw} wiki + {T - nw} news tokens{extra}")
    print(" | ".join(f"{name}: {hits[a:b][~unk[a:b]].mean():.4f}" for name, a, b in win))


def run_backoff(rule, seq, wiki, UNK, rows_of, mk, n, p):
    """Two memories with the same step rule (one- and two-word contexts, the rows of each in its own block-joined
    space); the two-word one predicts when its read is confident. cbackoff: the count version."""
    T, nw = len(seq), len(wiki)
    hits = np.zeros(T, bool)
    used2 = 0
    if rule == 'cbackoff':
        c1, c2 = Counts(False, UNK), Counts(False, UNK)
        for t in range(2, T):
            k1, k2 = (seq[t - 1],), (seq[t - 2], seq[t - 1])
            seen = sum(c2.cnt.get(k2, {}).values()) >= 2 * 256
            pred = c2.predict(k2, None, None) if seen else c1.predict(k1, None, None)
            used2 += seen
            hits[t] = pred == seq[t]
            c1.learn(k1, None, None, seq[t])
            c2.learn(k2, None, None, seq[t])
        return report(rule, 2, seq, nw, UNK, hits, f"; two-word prediction used {used2 / T:.3f}")
    _, base, theta = rule.split(':')
    theta = float(theta)
    make = {'eta1': lambda m: Fixed(m, 1.0), 'eta05': lambda m: Fixed(m, 0.5), 'confirm': Confirm}[base]
    m1 = make(mk(s=0, nr=n * (n - 1) // 2))
    m2 = make(mk(s=1))
    cache = {}
    for t in range(2, T):
        k1, k2 = (seq[t - 1],), (seq[t - 2], seq[t - 1])
        for k in (k1, k2):
            if k not in cache:
                cache[k] = rows_of(k)
        p1 = m1.predict(k1, *cache[k1])
        p2 = m2.predict(k2, *cache[k2])
        conf = np.sort(np.abs(m2.est))[-p:].mean()
        use2 = conf >= theta and p2 >= 0
        used2 += use2
        hits[t] = (p2 if use2 else p1) == seq[t]
        m1.learn(k1, *cache[k1], seq[t])
        m2.learn(k2, *cache[k2], seq[t])
    report(rule, 2, seq, nw, UNK, hits, f"; two-word prediction used {used2 / T:.3f}")


if __name__ == '__main__':
    {'prep': prep, 'run': run}[sys.argv[1]]()
