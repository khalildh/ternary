"""Exact draft/verify with a separate draft model, on the spec decoder (tern/intref_hybrid_decode.py), tiny random
models on the CPU. The big model's output under speculative decoding must equal plain generate() token for token,
for any drafter (a smaller random hybrid, an oracle, or junk)."""
import sys, time, inspect
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

I64 = np.int64

def random_model(cfgv, seed):
    cfg = IH.Cfg(*cfgv)
    V, D, NL, F = cfg.V, cfg.D, cfg.NL, cfg.F
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    return cfg, IH.from_float(cfg, np.concatenate(parts).astype(np.float32))

# the spec's forward_rows returns only the last row's logits in causal mode; the verify pass needs every row's
# (as Dec.pass_rows / causal_logits do). Same code, one line changed.
src = inspect.getsource(HD.Decoder.forward_rows)
src = src.replace("xl = x if bidir else x[N - Rr:]", "xl = x if (bidir or getattr(self, 'all_rows', False)) else x[N - Rr:]")
src = "\n".join(l[4:] for l in src.splitlines())
ns = dict(vars(HD)); exec(src, ns)
class VDecoder(HD.Decoder):
    forward_rows = ns["forward_rows"]
    def causal_rows(self, toks):
        """logits (C, V) of the C positions pos .. pos+C-1 (one row), causal, pos advanced by C"""
        self.all_rows = True
        try:
            return self.forward_rows(np.asarray(toks, I64).reshape(-1, 1))
        finally:
            self.all_rows = False

def spec_generate(big, drafter, prompt, n, k, temp, top_k, seed):
    """Dec.speculate's loop with an external drafter(a, p, k-1) -> k-1 draft ids after token a at position p.
    Returns (ids, rounds, accepted-per-round list, verify passes)."""
    lg = big.prefill(np.asarray(prompt, I64).reshape(-1, 1))[0]
    outs, acc, rounds = [], [], 0
    while True:
        p = big.pos
        a = HD.sample(lg, temp, top_k, seed, p)          # the AR draw at p (counter = the position)
        outs.append(a)
        if len(outs) == n or p >= big.tmax: break
        kk = min(k, big.tmax - p, n - len(outs) + 1)
        cur = [a] + list(drafter(a, p, kk - 1))
        L = big.causal_rows(cur)                        # one verify pass over the kk rows, pos -> p + kk
        rounds += 1
        m = 0
        for i in range(1, kk):
            t = HD.sample(L[i - 1], temp, top_k, seed, p + i)
            if t != cur[i]: break
            m += 1; outs.append(t)
        acc.append(m)
        if len(outs) >= n: break
        big.pos = p + 1 + m                             # the rollback: the stale cache past it is overwritten
        lg = L[m]
    return outs, rounds, acc

class ModelDrafter:
    """a separate (smaller) hybrid drafting greedily from its own cache, rolled back like the big model"""
    def __init__(self, dec, prompt):
        self.d = dec
        self.d.prefill(np.asarray(prompt[:-1], I64).reshape(-1, 1)) if len(prompt) > 1 else None
        self.pending = prompt[-1]
    def __call__(self, a, p, g):
        d = self.d
        d.pos = p                                       # roll back to the big model's position
        out = []
        lg = d.step([a])[0]
        for _ in range(g):
            t = int(np.argmax(lg)); out.append(t)
            lg = d.step([t])[0]
        return out

def main():
    CFG_BIG = [70, 32, 3, 2, 6, 4, 2, 24]     # V D NL H F KVQ B T
    CFG_SMALL = [70, 16, 1, 2, 4, 4, 2, 24]
    cfg, par = random_model(CFG_BIG, 0)
    cfg2, par2 = random_model(CFG_SMALL, 1)
    prompt = [0, 5, 69, 12, 12, 40, 3]
    n = 14
    fails = 0; tot = 0
    t0 = time.time()
    for temp, top_k, seed in [(0, 0, 0), (HD.q16("1.5"), 9, 3), (HD.q16("4.0"), 0, 5), (HD.q16("0.8"), 40, 7)]:
        ref = HD.generate(HD.Decoder(cfg, par, tmax=cfg.T), [prompt], n, temp, top_k, seed)[0]
        for k in (1, 3, 4, 8):
            # 1. a separate random hybrid as the drafter
            big = VDecoder(cfg, par, tmax=cfg.T)
            dr = ModelDrafter(HD.Decoder(cfg2, par2, tmax=cfg2.T), prompt)
            got, r, acc = spec_generate(big, dr, prompt, n, k, temp, top_k, seed)
            ok = got == ref; tot += 1; fails += not ok
            print(f"temp={temp:6d} topk={top_k:2d} seed={seed} k={k} drafter=d16L1  rounds={r:2d} acc={sum(acc):2d} exact={ok}")
            # 2. an oracle: the AR output with every 3rd token changed (the acceptance + rollback paths)
            big = VDecoder(cfg, par, tmax=cfg.T)
            P = len(prompt)
            orc = list(ref); orc[1::3] = [(t + 1) % cfg.V for t in orc[1::3]]
            drafter = lambda a, p, g: [orc[p + i - P + 1] if p + i - P + 1 < len(orc) else 0 for i in range(1, g + 1)]
            got, r, acc = spec_generate(big, drafter, prompt, n, k, temp, top_k, seed)
            ok = got == ref; tot += 1; fails += not ok
            print(f"temp={temp:6d} topk={top_k:2d} seed={seed} k={k} drafter=oracle3 rounds={r:2d} acc={sum(acc):2d} exact={ok}")
            # 3. the AR output itself: every draft accepted, ceil((n-1)/(k-1)) rounds at k>1
            big = VDecoder(cfg, par, tmax=cfg.T)
            drafter = lambda a, p, g: [ref[p + i - P + 1] if p + i - P + 1 < len(ref) else 0 for i in range(1, g + 1)]
            got, r, acc = spec_generate(big, drafter, prompt, n, k, temp, top_k, seed)
            ok = got == ref; tot += 1; fails += not ok
            print(f"temp={temp:6d} topk={top_k:2d} seed={seed} k={k} drafter=oracle  rounds={r:2d} acc={sum(acc):2d} exact={ok}")
    print(f"{tot - fails}/{tot} exact, {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
