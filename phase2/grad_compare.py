"""One training step from the same model state: integer reference vs MLX float, per tensor.

Takes an integer model state (the smoke init, or the state after `--warm N` reference steps), the
next batch of the trainer's LCG, and computes

    MLX (float32)  the float gradient of the mean loss for every parameter (phase0.model with the
                   integer model's values: embedding E8 * e / 2^32, gains / 2^16, trits, scales / 2^24)
    integer        tern/intref_trainstep.py's step (its capture hook): every gradient handed to the
                   update rules, and per BitLinear the int8 weight gradient G, the trit flips, the
                   normalized pressure (G K) >> S

and compares them per tensor: cosine, norm ratio (integer in real units / float), sign agreement
(over the larger half of the float gradient's elements), and for the BitLinears the trit flips
of the integer step vs the flips the float gradient would make from the same accumulators
(eta * g / rms(g) pressure, this step's RMS as MLX's normalizer).

Integer gradient variants, to tell the sources of deviation apart:

    int      the trainer's step as is (int8 stochastic errors for dx and dW)
    exact    exact_dx (no error quantization on the dx path) and the exact dW = sum dy (x) h
             from the integer backward: the integer backward's precision only
    dWex     the trainer's dx path (quantized), exact dW from its dy: dx noise compounding only
    mean8    the mean of `--seeds` int8 weight gradients (different error seeds): bias check

    uv run python -m phase2.grad_compare --warm 0
    uv run python -m phase2.grad_compare --warm 100 --seeds 8
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import intref as R  # noqa: E402
from tern import intref_bwd as B  # noqa: E402
from tern import intref_init as I  # noqa: E402
from tern import intref_trainstep as S  # noqa: E402

DATA = ROOT / "data"
F_E, F_G, F_W = 32, 16, 24


# ------------------------------------------------------------------ MLX side


def mlx_model(M, preset, vocab):
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from phase0.model import PRESETS, ModelConfig, Transformer

    cfg = ModelConfig(**PRESETS[preset], vocab_size=vocab, ternary=True, latent_free=True, compute_dtype="float32")
    model = Transformer(cfg)
    f = lambda a: mx.array(np.asarray(a, np.float64).astype(np.float32))  # noqa: E731
    p = [("embed.weight", f(M.E8.astype(np.float64) * (M.Escale[:, None] / 2.0**F_E))),
         ("norm.weight", f(M["norm"] / 2.0**F_G))]
    for i in range(M.n_layers):
        for k, name in R.LAYER_NORMS.items():
            p.append((f"layers.{i}.{name}.weight", f(M[f"layers.{i}.{k}"] / 2.0**F_G)))
        for k, name in R.LAYER_LINEARS.items():
            p.append((f"layers.{i}.{name}.weight", f(M[f"layers.{i}.{k}.codes"])))
            p.append((f"layers.{i}.{name}.scale", f(np.array([int(M[f"layers.{i}.{k}.scale"]) / 2.0**F_W]))))
    model.update(tree_unflatten(p))
    return model


def mlx_grads(model, tokens, targets):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from phase0.model import loss_fn

    def f(params, x, y):
        model.update(params)
        return loss_fn(model, x, y)

    loss, g = mx.value_and_grad(f)(model.trainable_parameters(), mx.array(tokens), mx.array(targets))
    mx.eval(loss, g)
    return float(loss.item()), {k: np.array(v, dtype=np.float64) for k, v in tree_flatten(g)}


# ------------------------------------------------------------------ metrics


def metrics(gi, gf):
    """cos, norm ratio |gi| / |gf|, sign agreement over the larger half of |gf|."""
    gi, gf = np.asarray(gi, np.float64).reshape(-1), np.asarray(gf, np.float64).reshape(-1)
    ni, nf = np.linalg.norm(gi), np.linalg.norm(gf)
    cos = float(gi @ gf / (ni * nf)) if ni and nf else float("nan")
    big = np.abs(gf) >= np.median(np.abs(gf))
    sign = float(np.mean(np.sign(gi[big]) == np.sign(gf[big]))) if big.any() else float("nan")
    return dict(cos=round(cos, 4), ratio=round(float(ni / nf) if nf else float("nan"), 4), sign=round(sign, 4),
                zero=round(float(np.mean(gi == 0)), 4))


def real_dW(dy, q8, a):
    """Exact dW (wrt the effective weight, real units, sum loss) from the integer dy and the input h."""
    h = q8.astype(np.float64) * (a.astype(np.float64)[:, None] / 2.0**24)
    return (dy.astype(np.float64) / 2.0**24).T @ h


def g8_real(dy, a, G):
    """The int8 weight gradient G in real units: G * m 2^k / (127 2^48) (tern/intref_bwd.py iqerr8w)."""
    u = dy.astype(object) * a.astype(object)[:, None]
    Mx = int(np.abs(u).max()) if u.size else 0
    k = max(0, Mx.bit_length() - 30)
    m = max(int(np.abs(R.rshr(np.asarray(u, dtype=np.int64) if Mx < 2**62 else u, k)).max()), 1)
    return G.astype(np.float64) * (m * 2.0**k / (127 * 2.0**48))


def float_flips(acc, W, g, eta, gamma):
    """Trits the float rule would flip from the integer accumulators: pressure eta * g / rms(g) (Q16 levels)."""
    rms = np.sqrt(np.mean(g * g))
    u = acc * (1 - gamma / 65536) + (eta / 65536) * (g / rms if rms else 0 * g)
    d = (u > 2).astype(np.int64) - (u < -2)
    return np.clip(W - d, -1, 1) != W


# ------------------------------------------------------------------ the integer step with capture


def int_step(tr, exact_dx=False, seed=None):
    """One reference step on a deep copy of `tr` (the original is not advanced). Returns (cap, trainer copy)."""
    t2 = copy.deepcopy(tr)
    t2.cap, t2.exact_dx = {}, exact_dx
    if seed is not None:
        t2.hp = copy.copy(t2.hp)
        t2.hp.seed = seed
    t2.step()
    return t2.cap, t2


def compare(tr, a):
    hp = tr.hp
    N = hp.B * hp.T
    M = tr.M
    cap, after = int_step(tr)
    cap_ex, _ = int_step(tr, exact_dx=True)
    model = mlx_model(M, a.preset, a.vocab)
    lf, gf = mlx_grads(model, cap["tokens"], cap["targets"])
    li = cap["loss_sum"] / N / 65536
    rows = []
    un = 1 / (2.0**24 * N)  # Q24 sums of the sum loss -> mean loss

    def add(name, kind, variants, ref):
        for v, g in variants.items():
            rows.append(dict(tensor=name, kind=kind, var=v, **metrics(g, ref)))

    add("embed", "embed", {"int": cap["dEmb"] * un, "exact": cap_ex["dEmb"] * un}, gf["embed.weight"])
    add("embed(head part)", "embed", {"int": cap["dE_head"] * un}, gf["embed.weight"])  # the head-only part vs the total
    add("norm", "gain", {"int": cap["dg_final"] * un, "exact": cap_ex["dg_final"] * un}, gf["norm.weight"])
    q19 = {"q", "k", "v", "gate", "up"}
    for i in reversed(range(M.n_layers)):
        for k, name in R.LAYER_NORMS.items():
            add(f"L{i}.{k}", "gain", {"int": cap["dgain"][i, k] * un, "exact": cap_ex["dgain"][i, k] * un},
                gf[f"layers.{i}.{name}.weight"])
        for k, name in R.LAYER_LINEARS.items():
            p = f"layers.{i}.{name}"
            sc = int(M[f"layers.{i}.{k}.scale"]) / 2.0**F_W
            # scale: dot = scale * dL/dscale (sum loss), Q19 (q k v gate up) or Q16 (o down)
            fd = 2.0**19 if k in q19 else 2.0**16
            fs = sc * gf[p + ".scale"]
            add(f"L{i}.{k}.scale", "scale", {"int": np.array([cap["dots"][i, k] / fd / N]),
                                             "exact": np.array([cap_ex["dots"][i, k] / fd / N])}, fs)
            c, ce = cap[i, k], cap_ex[i, k]
            gw = gf[p + ".weight"] / sc  # wrt the effective weight
            variants = {"int": g8_real(c["dy"], c["a"], c["G"]) / N,
                        "exact": real_dW(ce["dy"], ce["q8"], ce["a"]) / N,
                        "dWex": real_dW(c["dy"], c["q8"], c["a"]) / N}
            if a.seeds > 1:
                acc = np.zeros_like(variants["int"])
                for s in range(a.seeds):
                    cs, _ = int_step(tr, seed=1000 + s) if s else (cap, None)
                    acc += g8_real(cs[i, k]["dy"], cs[i, k]["a"], cs[i, k]["G"]) / N
                variants[f"mean{a.seeds}"] = acc / a.seeds
            add(f"L{i}.{k}", "W", variants, gw)
            # dy (the output error) vs float: the dx-chain precision at this layer's output
            # trit flips
            fi = c["W_new"] != c["W"]
            ff = float_flips(c["acc"].astype(np.float64), c["W"].astype(np.int64), gf[p + ".weight"], c["eta"], c["gamma"])
            ffi = float_flips(c["acc"].astype(np.float64), c["W"].astype(np.int64), c["G"].astype(np.float64), c["eta"], c["gamma"])
            delta = (c["G"] * c["K"]) >> c["S"]
            rows[-1].update(flips_int=int(fi.sum()), flips_float=int(ff.sum()),
                            flips_both=int((fi & ff).sum()), flips_intG_thisnorm=int(ffi.sum()),
                            press_rms=round(float(np.sqrt(np.mean((delta / 65536.0) ** 2)) / max(c["eta"] / 65536, 1e-12)), 3))
    return dict(loss_int=li, loss_mlx=lf, step=tr.t + 1, rows=rows)


def report(res):
    print(f"step {res['step']}: loss int {res['loss_int']:.4f}  mlx {res['loss_mlx']:.4f}")
    hdr = f"{'tensor':16s} {'var':6s} {'cos':>7s} {'ratio':>7s} {'sign':>6s} {'zero':>6s}"
    print(hdr + "   flips int/float/both/intG-thisnorm  pressure-rms/eta")
    for r in res["rows"]:
        extra = ""
        if "flips_int" in r:
            extra = f"   {r['flips_int']}/{r['flips_float']}/{r['flips_both']}/{r['flips_intG_thisnorm']}  {r['press_rms']}"
        print(f"{r['tensor']:16s} {r['var']:6s} {r['cos']:7.3f} {r['ratio']:7.3f} {r['sign']:6.3f} {r['zero']:6.3f}{extra}")


def load_checkpoint(tr, src, at):
    """The trainer at step `at` from a compiled run: model, trit accumulators, normalizer (r2, c rebuilt
    from the saved rms), data LCG advanced. The non-ternary rules' states start fresh (they do not
    affect the gradients compared here)."""
    from tern.intops_train import load_ragged

    z = np.load(src / "model_out.npz")
    tr.M = R.IntModel({k: np.array(z[k]) for k in z.files})
    st = load_ragged(src / "state_out.npy")
    j = 0
    for i in range(tr.M.n_layers):
        for k in S.LINEARS:
            s_ = tr.states[i, k]
            s_.acc[...] = np.asarray(st[2 * j]).reshape(s_.acc.shape)
            t, flips, rms, _, _ = (int(v) for v in st[2 * j + 1])
            c = 0
            for _ in range(t):
                c = c - (c >> 7) + ((1 << 32) >> 7)
            s_.t, s_.flips, s_.c, s_.r2 = t, flips, c, ((rms * rms) >> 8) * c >> 32
            j += 1
    for _ in range(at):
        for _ in range(tr.hp.B):
            tr.lcg = S.lcg(tr.lcg)
    tr.t = at
    tr.pst["embed"].P, tr.pst["embed"].e = tr.M.E8.astype(np.int64), tr.M.Escale.copy()
    M = tr.M
    for i in range(M.n_layers):
        for k in S.GAINS:
            tr.pst[i, k].P = np.array(M[f"layers.{i}.{k}"], np.int64)
        for k in S.LINEARS:
            tr.pst[i, k].P = np.array([int(M[f"layers.{i}.{k}.scale"])])
    tr.pst["norm"].P = np.array(M["norm"], np.int64)
    tr.pst["scales"].P = np.array([int(M[f"layers.{i}.{k}.scale"]) for i in range(M.n_layers) for k in S.LINEARS])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="smoke")
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=int, default=S.HP.lr)
    p.add_argument("--params", type=int, default=S.HP.params)
    p.add_argument("--warm", type=int, nargs="*", default=[0], help="compare after these many reference steps")
    p.add_argument("--seeds", type=int, default=1, help="average the int8 dW over this many error seeds")
    p.add_argument("--hp", default="", help="extra HP fields, k=v,k=v")
    p.add_argument("--from", dest="src", help="start from a run directory's model_out.npz / state_out.npy "
                   "(the compiled trainer's checkpoint after --at steps)")
    p.add_argument("--at", type=int, default=600, help="the checkpoint's step count (data LCG and schedule position)")
    p.add_argument("--json")
    a = p.parse_args()
    c = I.PRESETS[a.preset]
    m = I.init_model(a.vocab, c["dim"], c["n_layers"], c["n_heads"], c["ffn_dim"], a.seed)
    extra = {k: int(v) for k, v in (kv.split("=") for kv in a.hp.split(",") if kv)}
    hp = S.HP(B=a.batch, T=a.seq, steps=a.steps, warmup=a.warmup, seed=a.seed + 1, eval_every=0,
              params=a.params, lr=a.lr, **extra)
    tr = S.Trainer(m, hp, DATA / "train.bin")
    if a.src:
        load_checkpoint(tr, Path(a.src), a.at)
        a.warm = [a.at]
    out = []
    for w in sorted(a.warm):
        while tr.t < w:
            r = tr.step()
            if tr.t % 10 == 0:
                print(f"  warm step {tr.t}: loss {r['loss_sum'] / r['tokens'] / 65536:.4f} sat {r['sat']}", flush=True)
        res = compare(tr, a)
        report(res)
        out.append(res)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
