"""Same architecture/budget for both arms. Controller reads raw word tokens of the request and of the
6 definitions (verbalized from frozen registry); outputs slot pointer + arg-swap bit. No tool IDs in input."""
import json, glob, random, sys, time, copy, torch, torch.nn as nn
from lang import *
from registry_circuit import load
from executor import execute, truth
torch.set_num_threads(2)
K, LR, LD = 6, 28, 27
SP = json.load(open("splits/train_literal.json")) and None
S = {f.split("/")[-1][:-5]: json.load(open(f)) for f in glob.glob("splits/*.json")}
words = set()
for v in S.values():
    for e in v: words |= set(e["req"].split()); [words.update(d.split()) for d in e["defs"]]
VOC = ["<pad>", "<sep>", "<none>"] + sorted(words - {"<none>"}); T = {w: i for i, w in enumerate(VOC)}
W = load("../registry_v2.npz")
NONCOMM = {"sub", "rem"}

def enc(e, cond, rng):
    defs = list(e["defs"])
    if cond == "absent": defs = ["<none>"] * K
    if cond == "shuffled":
        while True:
            p = list(range(K)); rng.shuffle(p)
            if all(p[i] != i for i in range(K)): break
        defs = [defs[p[i]] for i in range(K)]
    r = [T[w] for w in e["req"].split()][:LR]; x = r + [0] * (LR - len(r))
    for d in defs:
        t = ([T["<sep>"]] + [T[w] for w in d.split()])[:LD]; x += t + [0] * (LD - len(t))
    return x, defs

class Ctl(nn.Module):
    def __init__(s, d=64):
        super().__init__(); n = LR + K * LD
        s.tok = nn.Embedding(len(VOC), d); s.pos = nn.Embedding(max(LR, LD), d); s.seg = nn.Embedding(K + 1, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True), 2, enable_nested_tensor=False)
        s.ptr = nn.Linear(d, 1); s.sw = nn.Linear(d, 1)
        s.register_buffer("pi", torch.tensor(list(range(LR)) + list(range(LD)) * K))
        s.register_buffer("si", torch.tensor([0] * LR + sum([[k + 1] * LD for k in range(K)], [])))
        s.register_buffer("seps", torch.tensor([LR + k * LD for k in range(K)]))
    def forward(s, x):
        h = s.enc(s.tok(x) + s.pos(s.pi) + s.seg(s.si), src_key_padding_mask=(x == 0))[:, s.seps]
        return s.ptr(h).squeeze(-1), s.sw(h).squeeze(-1)

def evaluate(m, eps, cond, seed=0, keep=0):
    rng = random.Random(seed); m.eval(); X, shown = zip(*[enc(e, cond, rng) for e in eps])
    with torch.no_grad(): lp, ls = m(torch.tensor(X))
    pk = lp.argmax(1); sw = (ls.gather(1, pk[:, None]).squeeze(1) > 0).tolist(); pk = pk.tolist()
    sel = ordn = ordc = ans = 0; samples = []
    for e, p, s_, d in zip(eps, pk, sw, shown):
        n1, n2 = e["n_text"]; x, y = (n2, n1) if s_ else (n1, n2)
        st, r = execute(W, f"CALL {e['ids'][p]} ({x},{y})")
        ok = st == "OK" and r == truth(e["verb"], e["mod"], e["a"], e["b"])
        sel += p == e["tgt"]; ans += ok
        if p == e["tgt"] and e["verb"] in NONCOMM: ordn += 1; ordc += int(s_) == e["swap"]
        if len(samples) < keep: samples.append(dict(request=e["req"], numbers_in_text=e["n_text"], picked_def=d[p], correct_def=e["defs"][e["tgt"]], swap=s_, call=f"CALL {e['ids'][p]} ({x},{y})", result=r, expected=truth(e["verb"], e["mod"], e["a"], e["b"]), ok=ok))
    n = len(eps)
    return dict(select=round(sel / n, 3), order_noncomm_given_correct_select=round(ordc / max(ordn, 1), 3), order_n=ordn, answer=round(ans / n, 3)), samples

if __name__ == "__main__":
    arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.manual_seed(seed); rng = random.Random(seed)
    tr, va = S["train_" + arm], S["val_" + arm]
    m = Ctl(); opt = torch.optim.AdamW(m.parameters(), 1e-3); best = (-1, None, -1); t0 = time.time()
    for st in range(1, steps + 1):
        m.train(); b = rng.sample(tr, 128)
        X = torch.tensor([enc(e, "supplied", rng)[0] for e in b]); y = torch.tensor([e["tgt"] for e in b]); sw = torch.tensor([e["swap"] for e in b]).float()
        lp, ls = m(X); loss = nn.functional.cross_entropy(lp, y) + nn.functional.binary_cross_entropy_with_logits(ls[torch.arange(len(y)), y], sw)
        opt.zero_grad(); loss.backward(); opt.step()
        if st % 500 == 0:
            v, _ = evaluate(m, va, "supplied"); score = v["select"] + v["order_noncomm_given_correct_select"]
            if score > best[0]: best = (score, copy.deepcopy(m.state_dict()), st)
            print(f"{arm} s{seed} step{st} loss {loss.item():.4f} val {v} {time.time()-t0:.0f}s", flush=True)
    m.load_state_dict(best[1]); torch.save(best[1], f"ctl_{arm}_s{seed}.pt")
    res = {"selected_step": best[2], "train_time_s": round(time.time() - t0)}
    for k in sorted(x for x in S if x.startswith("test_")):
        res[k] = {c: evaluate(m, S[k], c, seed)[0] for c in ("supplied", "absent", "shuffled")}
    # vocab coverage: fraction of test request tokens that occur in this arm's training requests
    seen = set(w for e in tr for w in e["req"].split())
    for k in sorted(x for x in S if x.startswith("test_")):
        toks = [w for e in S[k] for w in e["req"].split()]; res[k]["req_token_coverage"] = round(sum(w in seen for w in toks) / len(toks), 3)
    if seed == 0: res["samples_D"] = evaluate(m, S["test_D_newcombo_heldouttmpl"][:6], "supplied", 0, keep=6)[1]
    json.dump(res, open(f"results_{arm}_s{seed}.json", "w"), indent=1, default=str); print("DONE", time.time() - t0)
