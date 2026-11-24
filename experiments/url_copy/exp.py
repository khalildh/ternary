# Standalone synthetic URL-copy experiment: char vs fresh BPE tokenizer, greedy vs candidate-constrained decoding.
# All data, tokenizers and weights generated here. No external code/data.
import random, re, json, time, math, sys, os
import torch, torch.nn as nn, torch.nn.functional as F
OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
DATA_SEED = 1234
LET_NOW = 'abcdefghijklmnopqrstuvyz'   # no w, no x  (x added only via 'wx' or allowed separately)
LET_X = LET_NOW + 'x'
TLDS = ['.com', '.org', '.net', '.io', '.in', '.dev', '.co']
DIG = '0123456789'

def rstr(r, lo, hi, alpha=LET_X):
    return ''.join(r.choice(alpha) for _ in range(r.randint(lo, hi)))

def train_host(r):
    # In TRAIN, 'w' only ever occurs as 'wx' (mimics a wx.test-heavy prior). 30% of hosts start with 'wx'.
    core = rstr(r, 3, 8)
    if r.random() < 0.30: core = 'wx' + core[:r.randint(1, 6)]
    elif r.random() < 0.15:
        i = r.randint(1, len(core) - 1); core = core[:i] + 'wx' + core[i:]
    return core + r.choice(TLDS)

def plain_host(r):  # no 'w' at all
    return rstr(r, 3, 8) + r.choice(TLDS)

def w_host(r):  # contains 'w' followed by a non-x letter (never seen in training)
    core = rstr(r, 3, 8, LET_NOW)
    nxt = r.choice(LET_NOW)
    if r.random() < 0.5: core = 'w' + nxt + core[:r.randint(1, 6)]
    else:
        i = r.randint(1, len(core) - 1); core = core[:i] + 'w' + nxt + core[i:]
    return core + r.choice(TLDS)

def path(r, nseg_lo, nseg_hi, q_prob):
    p = ''.join('/' + rstr(r, 2, 7, LET_X + DIG) for _ in range(r.randint(nseg_lo, nseg_hi)))
    if r.random() < q_prob:
        p += '?' + '&'.join(rstr(r, 1, 4) + '=' + rstr(r, 1, 4, LET_X + DIG) for _ in range(r.randint(1, 2)))
    return p

def url(host, p): return 'https://' + host + p

def make_data():
    r = random.Random(DATA_SEED)
    train_hosts = set()
    while len(train_hosts) < 5000: train_hosts.add(train_host(r))
    train_hosts = sorted(train_hosts)
    used = set(train_hosts)
    def fresh(gen, n):
        s = []
        while len(s) < n:
            h = gen(r)
            if h not in used: used.add(h); s.append(h)
        return s
    def ex(target_url, other_url, rr):
        which = rr.choice('ab')
        a, b = (target_url, other_url) if which == 'a' else (other_url, target_url)
        return dict(a=a, b=b, which=which, tgt=target_url)
    train = []
    for _ in range(60000):
        h1, h2 = r.sample(train_hosts, 2)
        train.append(ex(url(h1, path(r, 0, 3, 0.3)), url(h2, path(r, 0, 3, 0.3)), r))
    splits = {}
    for split, n in [('val', 300), ('test', 1000)]:
        for bucket, gen, pl in [('ord', plain_host, (0, 3, 0.3)), ('w', w_host, (0, 3, 0.3)), ('pathq', plain_host, (2, 3, 1.0))]:
            hs = fresh(gen, n); ds = fresh(plain_host, n)   # distractor hosts are also unseen, no 'w'
            splits[f'{split}_{bucket}'] = [ex(url(hs[i], path(r, *pl)), url(ds[i], path(r, 0, 3, 0.3)), r) for i in range(n)]
    return train, splits, train_hosts

# ---------------- tokenizers ----------------
ALPHA = sorted(set(LET_X + 'w' + DIG + ':/.?=&-_'))
SPECIALS = ['<pad>', '<bos>', '<A>', '<B>', '<open_a>', '<open_b>', '<sep>', '<eos>']
class CharTok:
    name = 'char'
    def __init__(self):
        self.itos = SPECIALS + ALPHA; self.stoi = {s: i for i, s in enumerate(self.itos)}
    def encode(self, s): return [self.stoi[c] for c in s]
    def decode(self, ids): return ''.join(self.itos[i] for i in ids if i >= len(SPECIALS))
class BPETok:
    name = 'bpe'
    def __init__(self, texts, n_merges):
        self.merges = []
        words = {}
        for t in texts:
            for w in self.pre(t): words[w] = words.get(w, 0) + 1
        seqs = {w: list(w) for w in words}
        vocab = list(ALPHA)
        for _ in range(n_merges):
            pc = {}
            for w, c in words.items():
                s = seqs[w]
                for i in range(len(s) - 1): pc[(s[i], s[i+1])] = pc.get((s[i], s[i+1]), 0) + c
            if not pc: break
            best = max(pc.items(), key=lambda kv: (kv[1], kv[0]))[0]
            self.merges.append(best); nt = best[0] + best[1]; vocab.append(nt)
            for w in words:
                s = seqs[w]; o = []; i = 0
                while i < len(s):
                    if i < len(s) - 1 and (s[i], s[i+1]) == best: o.append(nt); i += 2
                    else: o.append(s[i]); i += 1
                seqs[w] = o
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.itos = SPECIALS + vocab; self.stoi = {s: i for i, s in enumerate(self.itos)}; self.cache = {}
    @staticmethod
    def pre(t): return re.findall(r'[a-z0-9]+|[^a-z0-9]', t)
    def enc_word(self, w):
        if w in self.cache: return self.cache[w]
        s = list(w)
        while len(s) > 1:
            pairs = [(self.rank.get((s[i], s[i+1]), 1e9), i) for i in range(len(s) - 1)]
            rk, i = min(pairs)
            if rk == 1e9: break
            s = s[:i] + [s[i] + s[i+1]] + s[i+2:]
        self.cache[w] = s; return s
    def encode(self, t): return [self.stoi[p] for w in self.pre(t) for p in self.enc_word(w)]
    def decode(self, ids): return ''.join(self.itos[i] for i in ids if i >= len(SPECIALS))

def build(tok, e):
    S = {s: i for i, s in enumerate(SPECIALS)}
    prompt = [S['<bos>'], S['<A>']] + tok.encode(e['a']) + [S['<B>']] + tok.encode(e['b']) + [S['<open_a>' if e['which'] == 'a' else '<open_b>'], S['<sep>']]
    return prompt, tok.encode(e['tgt']) + [S['<eos>']]

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.l1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True); s.l2 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(s, x, m):
        y = s.l1(x); x = x + s.att(y, y, y, attn_mask=m, need_weights=False)[0]; return x + s.ff(s.l2(x))
class GPT(nn.Module):
    def __init__(s, V, d=128, L=4, h=4, T=256):
        super().__init__(); s.te = nn.Embedding(V, d); s.pe = nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.lf = nn.LayerNorm(d); s.T = T; s.h = h
        nn.init.normal_(s.te.weight, std=0.02); nn.init.normal_(s.pe.weight, std=0.02)
    def forward(s, x, npad=None):
        B, T = x.shape; m = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        if npad is None: pos = torch.arange(T, device=x.device)[None]
        else:
            ar = torch.arange(T, device=x.device); pos = (ar[None] - npad[:, None]).clamp(min=0)
            kp = ar[None] < npad[:, None]                       # left-pad keys masked
            mm = (m[None] | kp[:, None, :]) & ~torch.eye(T, dtype=torch.bool, device=x.device)[None]
            m = mm.repeat_interleave(s.h, 0)
        h = s.te(x) + s.pe(pos)
        for b in s.blocks: h = b(h, m)
        return s.lf(h) @ s.te.weight.T   # tied embeddings

def pad_batch(seqs, pad=0):
    T = max(len(q) for q in seqs); return torch.tensor([q + [pad] * (T - len(q)) for q in seqs])

@torch.no_grad()
def greedy(model, tok, exs, bs=500):
    model.eval(); outs = []; EOS = SPECIALS.index('<eos>')
    for i in range(0, len(exs), bs):
        chunk = exs[i:i+bs]; prompts = [build(tok, e)[0] for e in chunk]
        mn = max(len(build(tok, e)[1]) for e in chunk) + 10
        P = max(map(len, prompts)); npad = torch.tensor([P - len(p) for p in prompts], device=DEV)
        x = torch.tensor([[0] * (P - len(p)) + p for p in prompts], device=DEV); done = torch.zeros(len(chunk), dtype=torch.bool, device=DEV); gen = []
        for _ in range(mn):
            if x.shape[1] >= model.T: break
            nt = model(x, npad)[:, -1].argmax(-1); nt = torch.where(done, torch.full_like(nt, EOS), nt)
            gen.append(nt); done |= nt == EOS; x = torch.cat([x, nt[:, None]], 1)
            if done.all(): break
        G = torch.stack(gen, 1).tolist()
        for g in G:
            g = g[:g.index(EOS)] if EOS in g else g; outs.append(tok.decode(g))
    return outs

def candidates(e, pool, r):
    t = e['tgt']; other = e['b'] if e['which'] == 'a' else e['a']; c = [t, other]
    wx = re.sub(r'w(?!x)', 'wx', t)
    if wx != t: c.append(wx)
    host_end = t.index('/', 8) if '/' in t[8:] else len(t)
    while len(c) < 6:   # one-char host edits (near misses)
        i = r.randrange(8, host_end); v = t[:i] + r.choice(LET_X) + t[i+1:]
        if v not in c: c.append(v)
    while len(c) < 9:
        v = r.choice(pool)['tgt']
        if v not in c: c.append(v)
    return c

@torch.no_grad()
def constrained(model, tok, exs, pool, seed):
    model.eval(); r = random.Random(seed); preds = []
    for e in exs:
        cands = candidates(e, pool, r); p, _ = build(tok, e)
        seqs = [p + tok.encode(c) + [SPECIALS.index('<eos>')] for c in cands]
        x = pad_batch(seqs).to(DEV); lp = F.log_softmax(model(x[:, :-1]).float(), -1)
        scores = []
        for k, s in enumerate(seqs):
            tgt = torch.tensor(s[len(p):], device=DEV); pos = torch.arange(len(p) - 1, len(s) - 1, device=DEV)
            scores.append(lp[k, pos, tgt].sum().item())
        preds.append(cands[max(range(len(cands)), key=lambda k: scores[k])])
    return preds

def split_url(u):
    m = re.match(r'https://([^/?]*)(.*)', u); return (m.group(1), m.group(2)) if m else (u, '')

def metrics(exs, preds):
    n = len(exs); ex = hp = pa = wxs = wxany = 0; wtargets = 0
    for e, p in zip(exs, preds):
        t = e['tgt']; th, tp = split_url(t); ph, pp = split_url(p)
        ex += p == t; hp += ph == th; pa += pp == tp
        if re.search(r'w(?!x)', th):
            wtargets += 1; wxany += ('wx' in ph); wxs += (ph == re.sub(r'w(?!x)', 'wx', th))
    return dict(n=n, exact=ex/n, host=hp/n, path=pa/n, w_targets=wtargets, pred_host_has_wx=wxany, pred_host_is_exact_w_to_wx=wxs)

def run(tokname, seed, train, splits, tok, steps, bs=64, lr=1e-3, eval_every=1000):
    torch.manual_seed(seed); random.seed(seed)
    model = GPT(len(tok.itos)).to(DEV); nparam = sum(p.numel() for p in model.parameters())
    emb = model.te.weight.numel() + model.pe.weight.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    enc = [build(tok, e) for e in train]
    r = random.Random(seed); log = []; best = (-1, None); t0 = time.time(); tokens_seen = 0
    val_keys = ['val_ord', 'val_w', 'val_pathq']
    def val_eval(step):
        res = {k: metrics(splits[k], greedy(model, tok, splits[k])) for k in val_keys}
        return res, sum(res[k]['exact'] for k in val_keys) / 3
    res0, m0 = val_eval(0); log.append(dict(step=0, val=res0, val_mean=m0))
    print(tokname, seed, 'step0 val_mean', m0, flush=True)
    for step in range(1, steps + 1):
        lrs = lr * min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups: g['lr'] = lrs
        model.train(); b = [enc[r.randrange(len(enc))] for _ in range(bs)]
        seqs = [p + a for p, a in b]; x = pad_batch(seqs).to(DEV)
        y = torch.full_like(x, -100)
        for i, (p, a) in enumerate(b): y[i, len(p)-1:len(p)-1+len(a)] = torch.tensor(a)   # loss on answer only
        tokens_seen += sum(len(q) for q in seqs)
        logits = model(x[:, :-1]); loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y[:, :-1].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0 or step == steps:
            res, m = val_eval(step); log.append(dict(step=step, loss=loss.item(), val=res, val_mean=m, t=time.time()-t0))
            print(tokname, seed, step, 'loss %.4f' % loss.item(), 'val_mean %.3f' % m, {k: round(res[k]['exact'], 3) for k in val_keys}, '%.0fs' % (time.time()-t0), flush=True)
            if m > best[0]: best = (m, step, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2]); torch.save(best[2], f'{OUT}/ckpt_{tokname}_s{seed}_{steps}.pt')
    out = dict(tok=tokname, seed=seed, params=nparam, emb_params=emb, nonemb_params=nparam-emb, vocab=len(tok.itos), steps=steps, batch=bs,
               train_tokens_seen=tokens_seen, best_val_step=best[1], best_val_mean=best[0], train_time_s=time.time()-t0, log=log, test={})
    pool = splits['test_ord']
    for k in ['test_ord', 'test_w', 'test_pathq']:
        g = greedy(model, tok, splits[k]); c = constrained(model, tok, splits[k], pool, 999)
        out['test'][k] = dict(greedy=metrics(splits[k], g), constrained=metrics(splits[k], c),
                              greedy_examples=[(e['tgt'], p) for e, p in zip(splits[k][:8], g)],
                              greedy_fail_examples=[(e['tgt'], p) for e, p in zip(splits[k], g) if p != e['tgt']][:10])
    print(tokname, seed, 'TEST', json.dumps({k: (round(v['greedy']['exact'], 3), round(v['constrained']['exact'], 3)) for k, v in out['test'].items()}), flush=True)
    return out

if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else '0,1').split(',')]
    toknames = (sys.argv[3] if len(sys.argv) > 3 else 'char,bpe').split(',')
    tag = sys.argv[4] if len(sys.argv) > 4 else ''
    train, splits, train_hosts = make_data()
    json.dump(dict(train_sample=train[:20], **{k: v[:10] for k, v in splits.items()}), open(f'{OUT}/data_sample.json', 'w'), indent=1)
    texts = sorted(set([e['a'] for e in train] + [e['b'] for e in train]))
    # sanity: training never contains 'w' not followed by 'x'
    assert not any(re.search(r'w(?!x)', t) for t in texts)
    assert not any(re.search(r'w(?!x)', split_url(e['tgt'])[0]) for k in ['test_ord', 'test_pathq', 'val_ord', 'val_pathq'] for e in splits[k])
    assert all(re.search(r'w(?!x)', split_url(e['tgt'])[0]) for k in ['test_w', 'val_w'] for e in splits[k])
    th = set(train_hosts)
    assert not any(split_url(e['tgt'])[0] in th for k in splits for e in splits[k])
    t0 = time.time(); bpe = BPETok(texts, 400); print('bpe trained', len(bpe.itos), '%.0fs' % (time.time()-t0), flush=True)
    toks = {'char': CharTok(), 'bpe': bpe}
    # tokenizer diagnostics: roundtrip + train frequency of tokens used by test targets
    diag = {}
    for name, tk in toks.items():
        freq = {}
        for e in train[:20000]:
            for i in tk.encode(e['tgt']): freq[i] = freq.get(i, 0) + 1
        d = {}
        for k in ['test_ord', 'test_w', 'test_pathq']:
            us = [e['tgt'] for e in splits[k]]; encs = [tk.encode(u) for u in us]
            d[k] = dict(roundtrip_exact=sum(tk.decode(c) == u for c, u in zip(encs, us)) / len(us), mean_tokens=sum(map(len, encs)) / len(encs),
                        frac_urls_with_token_unseen_in_train_targets=sum(any(freq.get(i, 0) == 0 for i in c) for c in encs) / len(encs),
                        frac_urls_with_token_freq_lt10=sum(any(freq.get(i, 0) < 10 for i in c) for c in encs) / len(encs))
        if 'w' in tk.stoi: d['train_target_freq_of_single_w_token'] = freq.get(tk.stoi['w'], 0)
        if 'wx' in tk.stoi: d['wx_is_bpe_token'] = True
        d['example_test_w_segmentation'] = [[tk.itos[i] for i in tk.encode(e['tgt'])] for e in splits['test_w'][:3]]
        diag[name] = d
    print(json.dumps(diag, indent=1), flush=True)
    json.dump(dict(diag=diag, bpe_merges_first50=[a + '+' + b for a, b in bpe.merges[:50]]), open(f'{OUT}/tokenizer_diag.json', 'w'), indent=1)
    results = []
    for seed in seeds:
        for name in toknames:
            results.append(run(name, seed, train, splits, toks[name], steps))
            json.dump(results, open(f'{OUT}/results{tag}.json', 'w'), indent=1)
    print('ALL DONE', flush=True)
