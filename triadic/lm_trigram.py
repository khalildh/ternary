# Triadic memory as a trigram language model on TinyStories.
#   x = token t-2, y = token t-1, z = token t; plain counter writes C += x⊗y⊗z.
#   Prediction: r = read(x, y) (length n), score_v = code_v · r ≈ p·count(x, y, v) + crosstalk;
#   P_mem = softmax(β·score/|r| + α·log P_unigram), mixed with the count unigram (and bigram) like the count trigram.
# Token codes (sparse ternary, p of n positions, ±1):
#   random  : random positions and signs per token
#   learned : (inputs x, y and/or output z) the trained embedding (8192 x 768) of a phase0/phase2 checkpoint, randomly projected
#             to n dims, each dim standardized over the vocabulary, top-p magnitudes kept with signs
# Baselines: interpolated count unigram / bigram / trigram. g and the λs are fit on a tuning
# slice of valid.bin; loss is reported on a separate test slice, split by whether the (t-2, t-1)
# context occurred in the training tokens.
# usage: python lm_trigram.py <train tokens> [n] [p] [checkpoint dir]
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repo (run as a script)
from ternary.paths import DATA, RUNS

V = 8192
NTRAIN = int(float(sys.argv[1]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
p = int(sys.argv[3]) if len(sys.argv) > 3 else 8
CKPT = Path(sys.argv[4]) if len(sys.argv) > 4 else RUNS / "lf-best-5m"
NTUNE, NTEST = 5000, 50000
rng = np.random.default_rng(0)

train = np.array(np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:NTRAIN], dtype=np.int64)
valid = np.array(np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")[:NTUNE + NTEST + 2], dtype=np.int64)
tune = (valid[:NTUNE], valid[1:NTUNE + 1], valid[2:NTUNE + 2])
test = (valid[NTUNE:NTUNE + NTEST], valid[NTUNE + 1:NTUNE + NTEST + 1], valid[NTUNE + 2:NTUNE + NTEST + 2])
A, B, Z = train[:-2], train[1:-1], train[2:]

def logsoftmax(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))

# ---------- count baselines ----------
uni = np.bincount(train, minlength=V) + 1.0
logu = np.log(uni / uni.sum())
def keyed(keys):
    u, c = np.unique(keys, return_counts=True); return u, c
bi_k, bi_c = keyed(B * V + Z)                      # (t-1, t)
ctx1_k, ctx1_c = keyed(B)
tri_k, tri_c = keyed((A * V + B) * V + Z)          # (t-2, t-1, t)
ctx2_k, ctx2_c = keyed(A * V + B)
def lookup(keys, ks, cs):
    i = np.searchsorted(ks, keys); i = np.minimum(i, len(ks) - 1)
    return np.where(ks[i] == keys, cs[i], 0).astype(np.float64)
def count_probs(a, b, z):
    pu = np.exp(logu[z])
    pb = lookup(b * V + z, bi_k, bi_c) / np.maximum(lookup(b, ctx1_k, ctx1_c), 1)
    pt = lookup((a * V + b) * V + z, tri_k, tri_c) / np.maximum(lookup(a * V + b, ctx2_k, ctx2_c), 1)
    return pu, pb, pt
def fit_counts():
    pu, pb, pt = count_probs(*tune)
    best = None
    for l3 in np.linspace(0, 0.9, 10):
        for l2 in np.linspace(0, 0.95 - l3, 10):
            loss = -np.log(l3 * pt + l2 * pb + (1 - l2 - l3) * pu).mean()
            if best is None or loss < best[0]: best = (loss, l3, l2)
    return best[1:]
seen_ctx = lookup(test[0] * V + test[1], ctx2_k, ctx2_c) > 0

def report(name, nll, acc):
    print(f"{name:<34} | loss {nll.mean():.3f} | seen ctx {nll[seen_ctx].mean():.3f} | unseen ctx {nll[~seen_ctx].mean():.3f} | top-1 {acc:.3f}", flush=True)

print(f"train tokens {NTRAIN:.0e}, n={n} p={p}, test {NTEST} tokens ({seen_ctx.mean():.0%} with a context seen in training)")
pu, pb, pt = count_probs(*test)
pb_test_u, pb_test_b = pu, pb
report("unigram", -np.log(pu), np.mean(test[2] == np.argmax(uni)))
_, l2b = None, None
best = min(((-np.log(l2 * count_probs(*tune)[1] + (1 - l2) * count_probs(*tune)[0]).mean(), l2) for l2 in np.linspace(0, 0.99, 34)))
l2b = best[1]
report("bigram counts (interp.)", -np.log(l2b * pb + (1 - l2b) * pu), float('nan'))
l3, l2 = fit_counts()
report(f"trigram counts (interp. {l3:.2f}/{l2:.2f})", -np.log(l3 * pt + l2 * pb + (1 - l2 - l3) * pu), float('nan'))

# ---------- codes ----------
def topp_codes(H):
    pos = np.sort(np.argsort(-np.abs(H), axis=1)[:, :p], axis=1)
    sg = np.sign(np.take_along_axis(H, pos, 1)).astype(np.int8)
    return pos, sg
def random_codes():
    return topp_codes(rng.standard_normal((V, n)))
def learned_codes():
    import mlx.core as mx
    E = np.array(mx.load(str(CKPT / "model.safetensors"))["embed.weight"].astype(mx.float32))
    H = E @ rng.standard_normal((E.shape[1], n))
    H = (H - H.mean(0)) / H.std(0)                  # standardize each dim over the vocabulary
    return topp_codes(H)

def memory_lm(codes_in, codes_out, name):
    pos, sg = codes_in; opos, osg = codes_out
    t0 = time.time()
    C = np.zeros(n**3, np.int32)
    for a in range(0, len(A), 20000):
        xa, ya, za = A[a:a + 20000], B[a:a + 20000], Z[a:a + 20000]
        f = (pos[xa][:, :, None, None]*n*n + pos[ya][:, None, :, None]*n + opos[za][:, None, None, :]).ravel()
        s = (sg[xa][:, :, None, None]*sg[ya][:, None, :, None]*osg[za][:, None, None, :]).ravel()
        C += np.bincount(f, weights=s, minlength=n**3).astype(np.int32)
    C = C.reshape(n, n, n)
    D = np.zeros((V, n), np.float32); np.put_along_axis(D, opos.astype(np.int64), osg.astype(np.float32), 1)
    def scores(a, b):
        out = []
        for k in range(0, len(a), 1000):
            xa, ya = a[k:k + 1000], b[k:k + 1000]
            w = (sg[xa][:, :, None]*sg[ya][:, None, :]).astype(np.float32)          # B,p,p
            R = (w[..., None] * C[pos[xa][:, :, None], pos[ya][:, None, :]]).sum((1, 2))  # B,n
            R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
            out.append(R @ D.T)
        return np.concatenate(out)
    def pmem(a, b, g):                                   # g = (β, α): softmax(β·score/|r| + α·log P_unigram)
        beta, alpha = g
        P = []
        for k in range(0, len(a), 5000):
            S = scores(a[k:k + 5000], b[k:k + 5000])
            P.append(np.exp(logsoftmax(beta * S + alpha * logu)))
        return np.concatenate(P)
    tz, ez = tune[2], test[2]
    put, pbt = count_probs(*tune)[:2]; pue, pbe = pb_test_u, pb_test_b
    best = None
    for g in [(beta, alpha) for beta in [2, 4, 8, 16, 32, 64] for alpha in [0, 0.5, 1]]:
        pm = pmem(tune[0], tune[1], g)[np.arange(NTUNE), tz]
        for l3 in np.linspace(0, 0.9, 10):
            loss1 = -np.log(l3 * pm + (1 - l3) * put).mean()
            for l2 in np.linspace(0, 0.95 - l3, 10):
                loss = -np.log(l3 * pm + l2 * pbt + (1 - l2 - l3) * put).mean()
                if best is None or loss < best[0]: best = (loss, g, l3, l2)
    _, g, l3, l2 = best
    best1 = min((-np.log(l * pmem(tune[0], tune[1], g)[np.arange(NTUNE), tz] + (1 - l) * put).mean(), l) for l in np.linspace(0, 0.95, 20))
    l1 = best1[1]
    pm, acc = [], 0
    for k in range(0, NTEST, 5000):
        sl = slice(k, k + 5000)
        P = pmem(test[0][sl], test[1][sl], g)
        pm.append(P[np.arange(len(P)), ez[sl]]); acc += (P.argmax(1) == ez[sl]).sum()
    pm = np.concatenate(pm)
    report(f"{name}, + unigram ({l1:.2f})", -np.log(l1 * pm + (1 - l1) * pue), acc / NTEST)
    report(f"{name}, + bi/unigram ({l3:.2f}/{l2:.2f}, g={g})", -np.log(l3 * pm + l2 * pbe + (1 - l2 - l3) * pue), float('nan'))
    print(f"{'':34}   ({time.time() - t0:.0f}s)", flush=True)

rc, lc = random_codes(), learned_codes()
for nm, (cp, cs) in (("random", rc), ("learned", lc)):
    key = cp.astype(np.int64) * 2 + (cs > 0)
    print(f"{nm} codes: {len(np.unique(key, axis=0))} distinct of {V}", flush=True)
memory_lm(rc, rc, "triadic, random codes")
memory_lm(lc, lc, "triadic, learned codes")
memory_lm(lc, rc, "triadic, learned in / random out")
