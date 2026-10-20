"""Recovery of a trit vocabulary table by distillation (docs/next_pretraining.md, "A trit vocabulary table").

E (V x D, the tied embedding / head) becomes t * s: trits t (V x D) and a per-row scale s, initialized from the
model's E (threshold THR of the row's mean |E|, s the per-row least-squares fit). The trits train with the latent-free
update of phase0/optim.LatentFree (acc_frac 5, det flips, reset zero, per-tensor g^2 normalizer; written out here so
the step compiles), the loss KL(teacher || student) (teacher: the same model with its original E), optionally mixed
with the next-token loss. The model is the float twin edit/model.FloatHybrid (MLX).

Options (key=value on the command line, see DEFAULTS): the gamma schedule (cos / const / lin / step, decay to
gmin x gamma), batch B x T, the scales (frozen / refit to E0 every N steps / Adam at a small lr), a top-k teacher
(k log-probs + tail mass per position, precomputed for a pool of windows) vs the full KL, CE mixing, and the rest
of the model training too (layers >= `unfreeze`, Adam at `lr_rest`, float).

    uv run python -m phase0.trit_e_distill ck=runs/vlm3-s2mix/step_13917 tokens=2e6 tag=base
Writes runs/tritE/distill/<tag>.jsonl (val vs tokens / seconds) and <tag>_t.npy / <tag>_s.npy.
"""
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as mo
import numpy as np

from edit import model as M

mx.set_cache_limit(1 << 30)            # a shared machine: keep MLX's buffer cache small
mx.set_memory_limit(8 << 30)

DEFAULTS = dict(ck="runs/vlm3-s2mix/step_13917", tokens=2e6, B=8, T=256, gamma=5e-4, tau=0.05, sched="cos",
                gmin=0.1, thr=0.7, scales="frozen", refit=200, lr_s=1e-5, teacher="full", k=64, pool=2000,
                ce=0.0, kl=1.0, unfreeze=-1, lr_rest=1e-5, flip="det", evals=10, tag="base", seed=1,
                out="runs/tritE/distill", save=1, compile=0, init="", warm=0)


def parse(argv):
    o = dict(DEFAULTS)
    for a in argv:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown option {k}")
        d = DEFAULTS[k]
        o[k] = type(d)(float(v)) if isinstance(d, (int, float)) and not isinstance(d, bool) else v
    return o


def main(argv):
    o = parse(argv)
    B, T = o["B"], o["T"]
    cfg, par = M.load(o["ck"])
    fh = M.FloatHybrid(cfg, par, tmax=max(T, 256))
    E0 = np.array(fh.E)
    a = np.abs(E0).mean(1, keepdims=True)
    T0 = (np.sign(E0) * (np.abs(E0) > o["thr"] * a)).astype(np.float32)
    s0 = ((T0 * E0).sum(1, keepdims=True) / np.maximum((T0 * T0).sum(1, keepdims=True), 1)).astype(np.float32)
    E0m = mx.array(E0)
    tr = np.memmap("data/mix/train.bin", np.uint16, mode="r")
    va = np.memmap("data/mix/valid.bin", np.uint16, mode="r")
    vrng = np.random.default_rng(0)                       # the val set of trit_e_kd2.py: 48 windows of 256
    vwin = np.stack([va[o_:o_ + 257] for o_ in vrng.integers(0, len(va) - 257, 48)]).astype(np.int32)
    rng = np.random.default_rng(int(o["seed"]))
    mx.random.seed(int(o["seed"]))

    # the trainable rest of the model (float, Adam), layers >= unfreeze
    rest_names = []
    if o["unfreeze"] >= 0:
        for l in range(int(o["unfreeze"]), cfg.NL):
            rest_names += [(l, n) for n in ("qkv", "o", "xy", "C")]

    def set_rest(rp):
        for (l, n) in rest_names:
            fh.L[l][n] = rp[f"{l}.{n}"]

    rest0 = {f"{l}.{n}": fh.L[l][n] for (l, n) in rest_names}

    def forward(E, tok, rp=None):
        if rp is not None:
            set_rest(rp)
        fh.E = E
        return fh.forward(tok)

    def val_loss(E, rp=None):
        tot = 0.0
        for i in range(0, len(vwin), 8):
            w = vwin[i:i + 8]
            lg = forward(E, w[:, :-1], rp)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            tot += mx.mean(-mx.take_along_axis(lp, mx.array(w[:, 1:])[..., None], axis=-1)).item()
        return tot / (len(vwin) / 8)

    v_orig = val_loss(E0m)
    v0 = val_loss(mx.array(T0 * s0))
    print(f"val: original E {v_orig:.4f}, ternarized {v0:.4f}", flush=True)

    # teacher top-k pool
    K = int(o["k"])
    pool = None
    if o["teacher"] == "topk":
        P = int(o["pool"])
        offs = rng.integers(0, len(tr) - T - 1, P)
        ptok = np.stack([tr[x:x + T + 1] for x in offs]).astype(np.int32)
        pidx, plp, ptail = [], [], []
        t_ = time.time()
        for i in range(0, P, 8):
            lg = forward(E0m, ptok[i:i + 8, :-1])
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            idx = mx.argpartition(-lp, kth=K - 1, axis=-1)[..., :K]
            v = mx.take_along_axis(lp, idx, axis=-1)
            tail = mx.log(mx.maximum(1 - mx.sum(mx.exp(v), axis=-1), 1e-9))
            mx.eval(idx, v, tail)
            pidx.append(idx.astype(mx.int32)); plp.append(v.astype(mx.float16)); ptail.append(tail)
        pool = (mx.array(ptok), mx.concatenate(pidx), mx.concatenate(plp), mx.concatenate(ptail))
        mx.eval(*pool)
        print(f"teacher pool: {P} windows x {T}, k {K} ({time.time() - t_:.0f}s); tail mass "
              f"{float(mx.mean(mx.exp(pool[3])).item()):.4f}", flush=True)

    def kd_full(sl, tok):
        tl = mx.stop_gradient(forward(E0m, tok, rest0 if rest_names else None))   # the original model
        tlp = tl - mx.logsumexp(tl, axis=-1, keepdims=True)
        slp = sl - mx.logsumexp(sl, axis=-1, keepdims=True)
        return mx.mean(mx.sum(mx.exp(tlp) * (tlp - slp), axis=-1)), slp

    def kd_topk(sl, idx, tlp, ttail):
        slp = sl - mx.logsumexp(sl, axis=-1, keepdims=True)
        sk = mx.take_along_axis(slp, idx, axis=-1)
        stail = mx.log(mx.maximum(1 - mx.sum(mx.exp(sk), axis=-1), 1e-9))
        tlp = tlp.astype(mx.float32)
        kl = mx.sum(mx.exp(tlp) * (tlp - sk), axis=-1) + mx.exp(ttail) * (ttail - stail)
        return mx.mean(kl), slp

    def loss_fn(p, batch):
        E = p["t"] * p["s"]
        rp = p.get("rest")
        tok, tgt = batch[0][:, :-1], batch[0][:, 1:]
        sl = forward(E, tok, rp)
        if pool is None:
            kl, slp = kd_full(sl, tok) if o["kl"] > 0 else (mx.array(0.0), sl - mx.logsumexp(sl, -1, keepdims=True))
        else:
            kl, slp = kd_topk(sl, *batch[1:])
        ce = mx.mean(-mx.take_along_axis(slp, tgt[..., None], axis=-1))
        return o["kl"] * kl + o["ce"] * ce, (kl, ce)

    vg = mx.value_and_grad(loss_fn)
    if o["compile"]:
        vg = mx.compile(vg)

    steps = int(o["tokens"] // (B * T))
    G = o["gamma"]

    def gamma_at(st):
        x = min(st / steps, 1.0)
        if o["sched"] == "const":
            return G
        if o["sched"] == "lin":
            return G * (1 - (1 - o["gmin"]) * x)
        return G * (o["gmin"] + (1 - o["gmin"]) * 0.5 * (1 + math.cos(math.pi * x)))

    tau, beta, F = o["tau"], 0.99, 5
    q = tau / 2 / (1 << F)

    def lf_update(t, g, acc, g2, gamma, stp):
        """phase0/optim.LatentFree.apply_single, acc_frac 5."""
        g2 = beta * g2 + (1 - beta) * mx.mean(g * g)
        gn = g / (mx.sqrt(g2 / (1 - mx.power(beta, stp))) + 1e-12)
        a_ = (1 - gamma) * acc + gamma * gn
        if o["flip"] == "det":
            want = mx.abs(a_) > tau
        else:
            want = mx.random.uniform(shape=a_.shape) < mx.clip(mx.abs(a_) / tau - 1, 0, 1)
        new = mx.clip(t - mx.where(want, mx.sign(a_), 0), -1, 1)
        moved = new != t
        a_ = mx.where(moved, 0.0, a_)
        lvl = mx.floor(a_ / q + mx.random.uniform(shape=a_.shape))
        a_ = mx.clip(lvl, -(4 << F), min(4 << F, 127)) * q
        return new, a_, g2, mx.sum(moved)

    params = {"t": mx.array(T0), "s": mx.array(s0)}
    st0 = 0
    acc = mx.zeros(T0.shape, mx.float32)
    g2 = mx.zeros((), mx.float32)
    if o["init"]:                                   # continue from a saved run: trits, scales, and (if saved) the
        pre = o["init"]                             # accumulators + normalizer (a restart without them costs)
        params = {"t": mx.array(np.load(pre + "_t.npy").astype(np.float32)), "s": mx.array(np.load(pre + "_s.npy"))}
        if Path(pre + "_acc.npy").exists() and o["warm"] >= 0:
            acc = mx.array(np.load(pre + "_acc.npy").astype(np.float32) * q)
            g2_, st0 = np.load(pre + "_g2.npy")
            g2, st0 = mx.array(np.float32(g2_)), int(st0)
        print(f"init from {pre} (accumulators {'restored' if st0 else 'zero'}): val "
              f"{val_loss(params['t'] * params['s']):.4f}", flush=True)
    if rest_names:
        params["rest"] = dict(rest0)
    opt_s = mo.Adam(learning_rate=o["lr_s"])
    opt_r = mo.Adam(learning_rate=o["lr_rest"])

    def refit_s(t):
        return mx.sum(t * E0m, axis=1, keepdims=True) / mx.maximum(mx.sum(t * t, axis=1, keepdims=True), 1)

    out = Path(o["out"]); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"{o['tag']}.jsonl", "w")
    rec = dict(o); rec.update(v_orig=v_orig, v0=v0, steps=steps)
    logf.write(json.dumps(rec) + "\n"); logf.flush()
    eval_at = set(int(round(steps * (i + 1) / o["evals"])) for i in range(int(o["evals"])))
    t0 = time.time(); kls, ces, mv = [], [], []
    best = (v0, None)
    for st in range(1, steps + 1):
        if pool is None:
            w = np.stack([tr[x:x + T + 1] for x in rng.integers(0, len(tr) - T - 1, B)]).astype(np.int32)
            batch = (mx.array(w),)
        else:
            ii = mx.array(rng.integers(0, pool[0].shape[0], B).astype(np.int32))
            batch = (pool[0][ii], pool[1][ii], pool[2][ii], pool[3][ii])
        (L, (kl, ce)), g = vg(params, batch)
        nt, acc, g2, moved = lf_update(params["t"], g["t"], acc, g2, mx.array(gamma_at(st) * min(1.0, st / max(o["warm"], 1)), mx.float32),
                                       mx.array(float(st + st0), mx.float32))
        newp = {"t": nt, "s": params["s"]}
        if o["scales"] == "adam":
            newp["s"] = opt_s.apply_gradients({"s": g["s"]}, {"s": params["s"]})["s"]
        elif o["scales"] == "refit" and st % int(o["refit"]) == 0:
            newp["s"] = refit_s(nt)
        if rest_names:
            newp["rest"] = opt_r.apply_gradients(g["rest"], params["rest"])
        params = newp
        mx.eval(params, acc, g2, kl, ce, moved)
        kls.append(kl); ces.append(ce); mv.append(moved)
        if st in eval_at:
            v = val_loss(params["t"] * params["s"], params.get("rest"))
            el = time.time() - t0
            r = dict(step=st, tokens=st * B * T, sec=round(el, 1), val=round(v, 4),
                     frac=round((v0 - v) / (v0 - v_orig), 4),
                     kl=round(float(np.mean([x.item() for x in kls])), 4),
                     ce=round(float(np.mean([x.item() for x in ces])), 4),
                     moved_per_step=round(float(np.mean([x.item() for x in mv])), 1),
                     s_mean=round(float(mx.mean(params["s"]).item()), 6))
            kls, ces, mv = [], [], []
            print(json.dumps(r), flush=True)
            logf.write(json.dumps(r) + "\n"); logf.flush()
            if v < best[0]:
                best = (v, st)
    if o["save"]:
        np.save(out / f"{o['tag']}_t.npy", np.array(params["t"]).astype(np.int8))
        np.save(out / f"{o['tag']}_s.npy", np.array(params["s"]).astype(np.float32))
        np.save(out / f"{o['tag']}_acc.npy", np.round(np.array(acc) / q).astype(np.int8))   # the int8 levels
        np.save(out / f"{o['tag']}_g2.npy", np.array([float(g2.item()), steps + st0], np.float64))
    print(f"done: best val {best[0]:.4f} at step {best[1]}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
