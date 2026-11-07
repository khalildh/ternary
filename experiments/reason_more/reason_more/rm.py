"""reason_more pilot. Task: start digit v0 then L ops (+k or *k, mod 10); predict final digit.
Learned recurrent controller: each step reads input via attention, updates GRU state (= reason_more),
emits answer logits + halt prob. NO executor/oracle is called inside the model; external code only
generates data and scores. Arms: fixed T=1 (one pass), fixed T=4, fixed T=8, learned halting (cap 8)."""
import sys, random, json, time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
CAP, D = 8, 128
# tokens: 0 pad, 1..10 digits 0-9, 11 '+', 12 '*'
def sample(rng, L):
    v = rng.randrange(10); toks = [1 + v]
    for _ in range(L):
        o, k = rng.choice("+*"), rng.randrange(10)
        v = (v + k) % 10 if o == "+" else (v * k) % 10
        toks += [11 if o == "+" else 12, 1 + k]
    return toks, v
MAXT = 1 + 2 * 8
def pad(b): return torch.tensor([t + [0] * (MAXT - len(t)) for t in b])
rng0 = random.Random(777)
TEST = {L: [sample(rng0, L) for _ in range(2000)] for L in range(3, 9)}
VAL = [sample(rng0, rng0.randint(3, 6)) for _ in range(2000)]
BLOCK = {tuple(t) for L in TEST for t, _ in TEST[L]} | {tuple(t) for t, _ in VAL}

class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(13, D); s.pos = nn.Embedding(MAXT, D)
        s.h0 = nn.Parameter(torch.zeros(D)); s.q = nn.Linear(D, D); s.cell = nn.GRUCell(D, D)
        s.ans = nn.Linear(D, 10); s.halt = nn.Linear(D, 1)
    def forward(s, x, T):
        m = x != 0; e = s.emb(x) + s.pos(torch.arange(x.shape[1])); h = s.h0.expand(x.shape[0], D)
        outs, lams = [], []
        for t in range(T):  # one reason_more step: attend + learned state update
            a = torch.einsum("bd,btd->bt", s.q(h), e).masked_fill(~m, -1e9).softmax(-1)
            h = s.cell(torch.einsum("bt,btd->bd", a, e), h)
            outs.append(s.ans(h)); lams.append(torch.sigmoid(s.halt(h)).squeeze(-1))
        return torch.stack(outs, 1), torch.stack(lams, 1)

def halt_dist(lam):  # p(halt at t), forced halt at last step
    lam = lam.clone(); lam[:, -1] = 1.0
    surv = torch.cumprod(torch.cat([torch.ones_like(lam[:, :1]), 1 - lam[:, :-1]], 1), 1)
    return lam * surv

def predict(net, arm, data):
    T = {"T1": 1, "T4": 4, "T8": 8, "halt": CAP}[arm]
    with torch.no_grad():
        o, lam = net(pad([t for t, _ in data]), T)
    y = torch.tensor([v for _, v in data])
    if arm != "halt": return (o[:, -1].argmax(-1) == y).float().mean().item(), float(T), 0.0
    stop = (lam > 0.5); stop[:, -1] = True; idx = stop.float().argmax(1)
    pred = o[torch.arange(len(y)), idx].argmax(-1)
    return (pred == y).float().mean().item(), (idx + 1).float().mean().item(), (idx == CAP - 1).float().mean().item()

if __name__ == "__main__":
    arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.manual_seed(seed); rng = random.Random(seed); net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    COST, BETA, PRIOR = 0.01, 0.01, 0.2
    geo = torch.tensor([PRIOR * (1 - PRIOR) ** t for t in range(CAP)]); geo[-1] = 1 - geo[:-1].sum()
    best, t0, log = (-1, None, 0), time.time(), []
    for st in range(1, steps + 1):
        b = []
        while len(b) < 256:
            t, v = sample(rng, rng.randint(1, 6))
            if tuple(t) not in BLOCK: b.append((t, v))
        x, y = pad([t for t, _ in b]), torch.tensor([v for _, v in b])
        T = {"T1": 1, "T4": 4, "T8": 8, "halt": CAP}[arm]; o, lam = net(x, T)
        if arm != "halt": loss = F.cross_entropy(o[:, -1], y)
        else:
            p = halt_dist(lam); ce = torch.stack([F.cross_entropy(o[:, t], y, reduction="none") for t in range(CAP)], 1)
            steps_e = (p * torch.arange(1, CAP + 1)).sum(1)
            kl = (p * (torch.log(p + 1e-9) - torch.log(geo))).sum(1)
            loss = (p * ce).sum(1).mean() + COST * steps_e.mean() + BETA * kl.mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if st % 250 == 0:
            acc, ms, _ = predict(net, arm, VAL)
            if acc > best[0]: best = (acc, {k: v.clone() for k, v in net.state_dict().items()}, st)
            print(f"{arm} s{seed} {st} loss {loss.item():.3f} val {acc:.3f} steps {ms:.2f} {time.time()-t0:.0f}s", flush=True)
    net.load_state_dict(best[1]); res = {"arm": arm, "seed": seed, "selected_step": best[2], "val": best[0], "train_s": round(time.time() - t0)}
    for L in TEST:
        a, ms, cap = predict(net, arm, TEST[L]); res[f"L{L}"] = dict(acc=round(a, 3), mean_steps=round(ms, 2), cap_hit=round(cap, 3))
    json.dump(res, open(f"res_{arm}_s{seed}.json", "w"), indent=1); print("DONE", json.dumps(res))
