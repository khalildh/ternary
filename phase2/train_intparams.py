"""Phase 2: integer-only training of the NON-ternary parameters (simulation in MLX).

The fused latent-free trainer (phase2/fused.py) steps the ternary BitLinear weights with
the integer-friendly 2-trit rule, but trains the embedding (tied with the head), the
RMSNorm / subln gains and the BitLinear per-layer scales with fp32 AdamW (12 bytes per
parameter: weight, m, v). Here those parameters live in integer formats, and every step
the model sees only their dequantized values (transient floats, like the trits):

    embed   int8 (or int16) E[r, i] with a per-row scale e_r (real = E · e_r), as in
            docs/integer_spec.md. Rows are renormalized by powers of two: a row whose
            update would exceed the integer range is halved (stochastically rounded) and
            its scale doubled; a row whose max falls below qmax/4 is doubled, scale halved.
    gains   fixed point Q16 in int32 (real = G / 2^16)
    scales  fixed point Q24 in int32 (real = S / 2^24)

The gradient (w.r.t. the dequantized value) is normalized per tensor (or per embedding row)
by a running mean square, ĝ = g / sqrt(EMA(mean g²)), as in the trit rule, and one of:

    sr    P ← P − SR(lr·ĝ/unit + lr·wd·real/unit)          stateless; SR = stochastic rounding
    ef    trit-rule generalization: a 2-trit accumulator A (−4..4, half a unit per level),
          u = (1−γ)A + 2·(lr·ĝ + lr·wd·real)/unit; if |u| > 2 the value steps ±1 and u −= ±2;
          A ← clip(SR(u), −4, 4). At most one unit per step.
    lion  sign update with a 2-trit momentum m (−4..4, `--mom-q` ĝ-units per level):
          P ← P − SR(lr·sign(β1·m·q + (1−β1)·ĝ)/unit + lr·wd·real/unit),
          m ← clip(SR((β2·m·q + (1−β2)·ĝ)/q), −4, 4)
    adamw the float baseline (fp32 parameter + AdamW, what phase2/train_fused.py does)

`--embed-rule` and `--small-rule` (gains and scales) pick the rule per group. The update
arithmetic is float32 here (the formats, ranges and rounding are what is being simulated);
tern/intref_params.py is the exact integer reference of the chosen rule.

    uv run python -m phase2.train_intparams --embed-rule sr --small-rule sr --name ip-sr
"""

import argparse
import json
import math
import time
from functools import partial

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

import numpy as np

from phase0 import optim
from ternary.corpus import CORPUS, CORPUS_HELP, TokenStream, set_corpus, vocab_size
from phase0.model import PRESETS, ModelConfig, loss_fn
from phase0.train import RUNS_DIR, FlipTracker, evaluate, peak_memory_gb
from phase2.fused import ROUNDINGS, LatentFreeState, fuse, make_model, round_levels

RULES = ("sr", "ef", "lion", "adamw")
TRIT_BITS = math.log2(243) / 5
TRIT2_BITS = math.log2(9)
F_GAIN, F_SCALE = 16, 24
BETA = 1 - 2**-7  # running mean square, as the integer trit rule


def kind_of(path):
    if path == "embed.weight":
        return "embed"
    return "scale" if path.endswith(".scale") else "gain"


def sr(x):
    """Stochastic rounding to an integer (in float32): floor(x + U), U ~ uniform[0, 1)."""
    return mx.floor(x + mx.random.uniform(shape=x.shape))


class IntParam:
    """One non-ternary tensor in an integer format plus its update-rule state."""

    def __init__(self, path, value, rule, args):
        self.path, self.kind, self.rule, self.args = path, kind_of(path), rule, args
        v = value.astype(mx.float32)
        st = {}
        if self.kind == "embed":
            self.qmax = 127 if args.embed_bits == 8 else 32767
            self.dtype = mx.int8 if args.embed_bits == 8 else mx.int16
            rmax = mx.maximum(mx.max(mx.abs(v), axis=1), 1e-12)
            st["e"] = rmax / self.qmax  # per-row scale (integer Q32 in the reference)
            st["P"] = mx.clip(mx.round(v / st["e"][:, None]), -self.qmax, self.qmax).astype(self.dtype)
            nrm = v.shape[0] if args.embed_norm == "row" else 1
        else:
            f = F_GAIN if self.kind == "gain" else F_SCALE
            self.unit = 2.0**-f
            self.qmax = 2**31 - 1
            self.dtype = mx.int32
            st["P"] = mx.round(v / self.unit).astype(mx.int32)
            nrm = 1
        st["r2"] = mx.zeros((nrm,), mx.float32)
        self.rounding = getattr(args, "rounding", "sr")
        if self.rounding != "sr":
            assert rule == "sr", "--rounding applies to the sr rule (docs/rounding.md)"
        if self.rounding == "rtn-ef":
            st["res"] = mx.zeros(v.shape, mx.float32)  # rounding remainder, in units of the LSB
        st["n_same"] = mx.zeros((), mx.float32)  # elements whose update rounded to zero
        if rule in ("ef", "lion"):
            st["A"] = mx.zeros(v.shape, mx.int8)  # 2-trit accumulator / momentum, -4..4
        st["n_clip"] = mx.zeros((), mx.float32)  # values clipped at the integer range
        st["n_up"] = mx.zeros((), mx.float32)  # embedding rows halved (scale doubled)
        st["n_down"] = mx.zeros((), mx.float32)  # embedding rows doubled (scale halved)
        self.st = st

    def real(self):
        P = self.st["P"].astype(mx.float32)
        return P * self.st["e"][:, None] if self.kind == "embed" else P * self.unit

    def unit_of(self):
        return self.st["e"][:, None] if self.kind == "embed" else self.unit

    def update(self, g, t, lr):
        a, st = self.args, self.st
        g = g.astype(mx.float32)
        msq = mx.mean(mx.square(g), axis=1) if st["r2"].size > 1 else mx.mean(mx.square(g)).reshape(1)
        st["r2"] = BETA * st["r2"] + (1 - BETA) * msq
        rms = mx.sqrt(st["r2"] / (1 - BETA**t)) + 1e-30
        gn = g / (rms[:, None] if st["r2"].size > 1 else rms[0])
        P = st["P"].astype(mx.float32)
        unit = self.unit_of()
        wd = a.wd if self.kind == "embed" else 0.0
        decay = lr * wd * P  # real lr·wd·value, in units
        if self.rule == "sr" and self.rounding == "sr":
            P = P - sr(lr * gn / unit + decay)
        elif self.rule == "sr":  # rounding study: deterministic variants of the same step
            d, res = round_levels(-(lr * gn / unit + decay), self.rounding, st.get("res"),
                                  getattr(a, "param_res_bits", 0))
            if res is not None:
                st["res"] = res
            P = P + d
        elif self.rule == "ef":
            u = (1 - a.ef_gamma) * st["A"].astype(mx.float32) + 2 * (lr * gn / unit + decay)
            d = mx.where(u > 2, 1.0, mx.where(u < -2, -1.0, 0.0))
            P = P - d
            st["A"] = mx.clip(sr(u - 2 * d), -4, 4).astype(mx.int8)
        elif self.rule == "lion":
            q = a.mom_q
            m = st["A"].astype(mx.float32) * q
            direction = mx.sign(a.beta1 * m + (1 - a.beta1) * gn)
            P = P - sr(lr * a.lion_mult * direction / unit + decay)
            st["A"] = mx.clip(sr((a.beta2 * m + (1 - a.beta2) * gn) / q), -4, 4).astype(mx.int8)
        st["n_same"] = st["n_same"] + mx.sum(P == st["P"].astype(mx.float32))
        if self.kind == "embed":
            P = self._renorm(P)
        clipped = mx.abs(P) > self.qmax
        st["n_clip"] = st["n_clip"] + mx.sum(clipped)
        st["P"] = mx.clip(P, -self.qmax, self.qmax).astype(self.dtype)

    def _renorm(self, P):
        st = self.st
        rmax = mx.max(mx.abs(P), axis=1)
        up = rmax > self.qmax
        down = (rmax < self.qmax / 4) & (rmax > 0) & ~up
        if self.rounding == "sr":
            half = sr(P / 2)
        elif self.rounding == "rtn-ef":  # (P + res)·e = (P + res)/2 · 2e: round that, keep the remainder
            half, res = round_levels((P + st["res"]) / 2 - st["res"], "rtn-ef", st["res"],
                                     getattr(self.args, "param_res_bits", 0))
            st["res"] = mx.where(up[:, None], res, mx.where(down[:, None], st["res"] * 2, st["res"]))
        else:
            half, _ = round_levels(P / 2, self.rounding)
        P = mx.where(up[:, None], half, mx.where(down[:, None], P * 2, P))
        st["e"] = mx.where(up, st["e"] * 2, mx.where(down, st["e"] / 2, st["e"]))
        st["n_up"] = st["n_up"] + mx.sum(up)
        st["n_down"] = st["n_down"] + mx.sum(down)
        return P

    def ideal_bytes(self):
        """Persistent bytes: value at its bit width + per-row scale + rule state (2 trits = 3.17 bits)."""
        n = self.st["P"].size
        bits = self.args.embed_bits if self.kind == "embed" else 32
        b = n * bits / 8
        if self.kind == "embed":
            b += self.st["e"].size * 4
        b += self.st["r2"].size * 8
        if self.rule in ("ef", "lion"):
            b += n * TRIT2_BITS / 8
        if self.rounding == "rtn-ef":
            b += n * (getattr(self.args, "param_res_bits", 0) or 32) / 8
        return b

    def stored_bytes(self):
        return sum(v.nbytes for k, v in self.st.items() if not k.startswith("n_"))


class ExactParam:
    """The same tensor driven by the exact integer reference (tern/intref_params.py) on the CPU.

    The float gradient from MLX is turned into an int32 gradient with a per-tensor power-of-two
    unit (max |G| ~ 2^24; the rule normalizes it away), standing in for the integer backward pass."""

    def __init__(self, path, value, rule, args, seed):
        from tern import intref_params as R

        self.R, self.path, self.kind, self.rule, self.args = R, path, kind_of(path), rule, args
        v = np.array(value.astype(mx.float32))
        if self.kind == "embed":
            P, e = R.quantize_embedding(v)
            self.st = R.ParamState(P, seed, rule, e=e)
        else:
            f = F_GAIN if self.kind == "gain" else F_SCALE
            self.st = R.ParamState(np.round(v * 2.0**f).astype(np.int64), seed, rule, f=f)

    def real(self):
        return mx.array(self.R.real(self.st).astype(np.float32))

    def update(self, g, lr):
        a = self.args
        g = np.array(g.astype(mx.float32), dtype=np.float64)
        top = np.abs(g).max()
        sh = 24 - math.ceil(math.log2(top)) if top > 0 else 0
        G = np.round(np.ldexp(g, sh)).astype(np.int64)
        mult = a.lion_mult if self.rule == "lion" else 1.0
        lrq = round(lr * mult * 2**32)
        lrwd = round(lr * a.wd * 2**32) if self.kind == "embed" else 0
        self.R.update(self.st, G, lrq, lrwd, round(2**16 / a.mom_q), round(a.beta1 * 2**16), round(a.beta2 * 2**16))


def setup(model, args, total, warmup):
    gamma = optim.cosine(args.gamma, total, warmup)
    lr_sched = optim.cosine(args.lr, total, warmup)
    lf = LatentFreeState(model, "trit2", gamma, args.tau, args.beta, getattr(args, "acc_rounding", "sr"),
                         getattr(args, "res_bits", 0))
    ctx = fuse(model, lf)
    trit_set = {f"{n}.weight" for n in lf.names}
    floats = [(k, v) for k, v in tree_flatten(model.trainable_parameters()) if k not in trit_set]
    rule_of = {k: args.embed_rule if kind_of(k) == "embed" else args.small_rule for k, _ in floats}
    exact = {k: ExactParam(k, v, rule_of[k], args, args.seed * 1000 + i) for i, (k, v) in enumerate(floats)
             if args.exact and rule_of[k] in ("sr", "lion")}
    ints = {k: IntParam(k, v, rule_of[k], args) for k, v in floats if rule_of[k] != "adamw" and k not in exact}
    adam_keys = [k for k, _ in floats if rule_of[k] == "adamw"]
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=args.wd)

    def adam_params():
        p = dict(tree_flatten(model.trainable_parameters()))
        return tree_unflatten([(k, p[k]) for k in adam_keys])

    if adam_keys:
        opt.init(adam_params())

    def dequant():
        return [(k, ip.real()) for k, ip in ints.items()] + [(k, ep.real()) for k, ep in exact.items()]

    model.update(tree_unflatten(dequant()))  # the model starts from the quantized values
    int_state = {k: ip.st for k, ip in ints.items()}
    state = [model.state, opt.state, int_state, lf.acc, lf.g2, mx.random.state, *lf.state()]

    def loss_f(fparams, x, y):
        model.update(fparams)
        return loss_fn(model, x, y)

    grad_fn = mx.value_and_grad(loss_f)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y, t):
        ctx["t"], ctx["gam"], ctx["new"] = t, gamma(t - 1), {}
        fp = dict(tree_flatten(model.trainable_parameters()))
        fparams = tree_unflatten([(k, fp[k]) for k, _ in floats])
        loss, gf = grad_fn(fparams, x, y)
        gf = dict(tree_flatten(gf))
        lr = lr_sched(t - 1)
        for k, ip in ints.items():
            ip.update(gf[k], t, lr)
        if adam_keys:  # the float baseline clips (all its float grads) to norm 1, as phase2 does
            ga = [gf[k] for k in adam_keys]
            norm = mx.sqrt(sum(mx.sum(mx.square(g.astype(mx.float32))) for g in ga))
            c = mx.minimum(1.0, 1.0 / (norm + 1e-6))
            gtree = tree_unflatten([(k, g * c) for k, g in zip(adam_keys, ga)])
            model.update(opt.apply_gradients(gtree, adam_params()))
        model.update(tree_unflatten(dequant()))
        new_trits = []
        for n in lf.names:
            trit, lf.acc[n], lf.g2[n] = ctx["new"][n]
            new_trits.append((f"{n}.weight", trit))
        model.update(tree_unflatten(new_trits))
        lf.commit()
        return loss, [gf[k] for k in exact]

    if not exact:
        return step, state, lf, opt, ints, adam_keys

    def exact_step(x, y, t):
        loss, grads = step(x, y, t)
        mx.eval(loss, grads, state)
        lr = float(lr_sched(t - 1).item())
        for ep, g in zip(exact.values(), grads):
            ep.update(g, lr)
        model.update(tree_unflatten([(k, ep.real()) for k, ep in exact.items()]))
        return loss

    exact_step.exact = exact
    return exact_step, state, lf, opt, ints, adam_keys


def stats(ints):
    out = {"nan": 0, "same_embed": 0.0, "size_embed": 0, "same_small": 0.0, "size_small": 0}
    for k, ip in ints.items():
        g = "embed" if ip.kind == "embed" else "small"
        out[f"same_{g}"] += ip.st["n_same"].item()
        out[f"size_{g}"] += ip.st["P"].size
        for s in ("n_clip", "n_up", "n_down"):
            out[s] = out.get(s, 0) + int(ip.st[s].item())
        out["nan"] += int(mx.sum(mx.isnan(ip.real())).item())
        if ip.kind == "embed":
            P = ip.st["P"].astype(mx.float32)
            e = ip.st["e"]
            out["embed_at_qmax"] = float(mx.mean(mx.abs(P) == ip.qmax).item())
            out["embed_rowmax_mean"] = float(mx.mean(mx.max(mx.abs(P), axis=1)).item())
            out["embed_scale_range"] = [float(mx.min(e).item()), float(mx.max(e).item())]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embed-rule", default="sr", choices=RULES)
    p.add_argument("--small-rule", default="sr", choices=RULES, help="rule for norm gains and BitLinear scales")
    p.add_argument("--embed-bits", type=int, default=8, choices=(8, 16))
    p.add_argument("--embed-norm", default="row", choices=("row", "tensor"),
                   help="gradient normalizer granularity for the embedding")
    p.add_argument("--lr", type=float, default=1.5e-3, help="peak lr (cosine), all non-ternary rules")
    p.add_argument("--wd", type=float, default=0.1, help="decoupled weight decay (embedding only)")
    p.add_argument("--ef-gamma", type=float, default=0.0, help="ef: accumulator decay")
    p.add_argument("--lion-mult", type=float, default=1.0, help="lion: lr multiplier for the sign step")
    p.add_argument("--mom-q", type=float, default=0.5, help="lion: momentum level size in ĝ units")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--rounding", default="sr", choices=ROUNDINGS,
                   help="sr rule: rounding of the update to the integer grid (docs/rounding.md)")
    p.add_argument("--param-res-bits", type=int, default=0,
                   help="--rounding rtn-ef: store the residual in steps of 2^-bits LSB (0: float32)")
    p.add_argument("--acc-rounding", default="sr", choices=ROUNDINGS,
                   help="rounding of the trit accumulator (docs/rounding.md)")
    p.add_argument("--res-bits", type=int, default=0, help="--acc-rounding rtn-ef: residual bits (0: float32)")
    p.add_argument("--exact", action="store_true",
                   help="drive the sr / lion tensors with the exact integer reference (tern/intref_params.py)")
    p.add_argument("--gamma", type=float, default=3e-3)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--preset", default="100m", choices=PRESETS)
    p.add_argument("--tokens", type=float, default=1e6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--compute-dtype", default="bfloat16")
    p.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    set_corpus(args.corpus)

    vocab = vocab_size()
    cfg = ModelConfig(**PRESETS[args.preset], vocab_size=vocab, ternary=True, latent_free=True,
                      compute_dtype=args.compute_dtype)
    model = make_model(cfg, args.seed)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_ternary = sum(w.size for w in model.ternary_weights().values())
    n_float = n_params - n_ternary

    tokens_per_step = args.batch_size * args.seq_len
    total = math.ceil(args.tokens / tokens_per_step)
    warmup = min(args.warmup, total // 10 or 1)
    train_step, state, lf, opt, ints, adam_keys = setup(model, args, total, warmup)
    mx.eval(state)
    step_count = mx.zeros((), mx.float32)
    rng = np.random.default_rng(args.seed)
    train, val = TokenStream("train"), TokenStream("valid")
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), model=vars(cfg), n_params=n_params), indent=2))
    log = open(out / "log.jsonl", "w")
    flips = FlipTracker(model)
    print(f"{args.name}: {n_params / 1e6:.1f}M params ({n_float / 1e6:.2f}M non-ternary), embed={args.embed_rule}"
          f"/int{args.embed_bits}/{args.embed_norm}, small={args.small_rule}, {total} steps")

    train_time, tokens, nonfinite = 0.0, 0, False
    last = dict(step=0, embed=0.0, small=0.0, acc=0.0)

    def same_fracs(step, s):
        """Fractions of element updates since the last record that rounded to zero (value unchanged)."""
        n = max(step - last["step"], 1)
        acc = sum(v.item() for v in lf.nsame.values())
        out = dict(acc_same_frac=(acc - last["acc"]) / (n_ternary * n))
        for g in ("embed", "small"):
            out[f"{g}_same_frac"] = (s[f"same_{g}"] - last[g]) / max(s[f"size_{g}"] * n, 1)
            last[g] = s[f"same_{g}"]
        last.update(step=step, acc=acc)
        return out

    def record(step):
        val_loss = evaluate(model, val, args)
        s = stats(ints)
        fl = flips.update()
        row = dict(step=step, tokens=tokens, train_time_s=round(train_time, 2), val_loss=val_loss,
                   flip_rate=fl["flip_rate"], zero_frac=fl["zero_frac"], **same_fracs(step, s), **s)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {step:5d} | val {val_loss:.4f} | {train_time / 60:.1f} min | clip {s.get('n_clip', 0)} "
              f"up {s.get('n_up', 0)} down {s.get('n_down', 0)} nan {s['nan']} | flips {fl['flip_rate']:.4%} "
              f"same acc {row['acc_same_frac']:.1%} embed {row['embed_same_frac']:.1%} "
              f"small {row['small_same_frac']:.1%}", flush=True)
        return val_loss, s

    record(0)
    for step in range(1, total + 1):
        x, y = train.sample(rng, args.batch_size, args.seq_len)
        t0 = time.perf_counter()
        step_count = step_count + 1
        loss = train_step(x, y, step_count)
        if isinstance(loss, tuple):
            loss = loss[0]
        mx.eval(loss, state)
        train_time += time.perf_counter() - t0
        tokens += tokens_per_step
        if not math.isfinite(loss.item()):
            print(f"step {step}: loss is {loss.item()}, stopping")
            nonfinite = True
            break
        if step % args.eval_every == 0 and step != total:
            record(step)
    final_val, s = record(step)
    for k, ep in getattr(train_step, "exact", {}).items():  # stored: P at its width + int8 momentum
        s.setdefault("exact", {})[k] = dict(n_clip=ep.st.n_clip, n_up=ep.st.n_up, n_down=ep.st.n_down)

    adam_n = sum(v.size for k, v in tree_flatten(model.trainable_parameters()) if k in set(adam_keys))
    exact = getattr(train_step, "exact", {})
    nt_ideal = (sum(ip.ideal_bytes() for ip in ints.values()) + adam_n * 12
                + sum(ep.R.state_bits(ep.st) for ep in exact.values()) / 8)
    nt_stored = sum(ip.stored_bytes() for ip in ints.values()) + adam_n * 4 + optim.state_bytes(opt)
    nt_stored += sum(ep.st.P.size * (1 if ep.kind == "embed" else 4) + (ep.st.m.nbytes if ep.rule == "lion" else 0)
                     for ep in exact.values())
    summary = dict(
        run=args.name, embed_rule=args.embed_rule, small_rule=args.small_rule, embed_bits=args.embed_bits,
        rounding=args.rounding, acc_rounding=args.acc_rounding,
        embed_norm=args.embed_norm, n_params=n_params, n_nonternary=n_float, steps=step, tokens=tokens,
        final_val_loss=final_val, nonfinite_loss=nonfinite, train_time_h=train_time / 3600,
        peak_mem_gb=peak_memory_gb(), stability=s,
        bytes_per_nonternary_param=dict(ideal=nt_ideal / n_float, stored_in_mlx=nt_stored / n_float),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("final_val_loss", "bytes_per_nonternary_param", "stability")}))


if __name__ == "__main__":
    main()
