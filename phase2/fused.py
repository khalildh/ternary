"""Phase 2, fused: consume each BitLinear's weight gradient inside the backward pass.

phase2/train.py keeps trits as int8 and the accumulator quantized, but every step
it still materializes, for all BitLinears at once, a float copy of the trits and a
full weight-shaped gradient (mx.value_and_grad over all of them), and only then
runs the trit update. Here every BitLinear's matmul is an mx.custom_function:

    forward  float weights are made from the int8 trits on the fly (transient, per layer)
    vjp      recompute this layer's forward under mx.vjp (the exact same ops as the
             unfused path, so dx, dW and dscale are bit-identical), run the LatentFree
             update on dW right there, stash the new trit / accumulator / running RMS,
             and return dx and dscale. The trit gets a zero cotangent, which nothing
             reads, so no weight-shaped gradient leaves the layer.

The vjp's side effect is just Python: it records lazy arrays in a dict while the
backward graph is being built (inside mx.compile too, since that happens at trace
time), and the trainer writes them back into the model as compiled outputs.
mx.depends(dx, new_state) makes the backward continue to the layer below only
after this layer's update has run, so MLX's evaluation order cannot pile up every
layer's dW before consuming them: at most one layer's dW and float weights are
alive at any time.

The update math is phase2/train.py's trit_update verbatim (see `trit_update`).
With the fp32 accumulator (no stochastic rounding) fused and unfused training
agree to the bit; with quantized accumulators they differ only because the
random draws for stochastic rounding happen in a different order.
"""

import mlx.core as mx
import mlx.optimizers as mlx_optim
from mlx.utils import tree_flatten, tree_unflatten

from phase0 import optim
from phase0.model import Linear, Transformer, loss_fn, quantize_activations

FORMATS = {"fp32": None, "int8": (127, 63), "int4": (7, 3), "trit2": (4, 2), "trit1": (1, 0.5)}


ROUNDINGS = ("sr", "rtn", "floor", "rtn-ef")


def round_levels(u, rounding="sr", res=None, res_bits=0):
    """Round `u` (float32, in units of one LSB / accumulator level) to an integer, as float32.

    sr      floor(u + U), U ~ uniform[0, 1): unbiased for every u (the default; one random number)
    rtn     floor(u + 1/2): round to nearest, what truncating a balanced-ternary value gives for free;
            unbiased on average over u, but any |u - nearest| < 1/2 is lost every step
    floor   floor(u): binary two's-complement truncation (toward -inf), the biased contrast
    rtn-ef  round to nearest of u + res, with the remainder carried to the next step (error feedback);
            res_bits > 0 stores the remainder rounded to nearest in steps of 2^-res_bits (else float32)
    Returns (rounded, new residual or None)."""
    if rounding == "sr":
        return mx.floor(u + mx.random.uniform(shape=u.shape)), None
    if rounding == "rtn":
        return mx.floor(u + 0.5), None
    if rounding == "floor":
        return mx.floor(u), None
    assert rounding == "rtn-ef", rounding
    v = u + res
    r = mx.floor(v + 0.5)
    e = v - r
    if res_bits:
        e = mx.floor(e * 2.0**res_bits + 0.5) / 2.0**res_bits
    return r, e


def trit_update(t, trit, a_state, r2, g, gam, fmt, tau, beta, rounding="sr", res=None, res_bits=0, out=None):
    """phase2/train.py's trit_update (identical math, hyperparameters as arguments).

    rounding / res / res_bits: how the accumulator is rounded back to its levels (round_levels,
    docs/rounding.md); the default "sr" is the original rule. For "rtn-ef" the new residual is
    stored in out["res"]. Returns (trit, acc, r2)."""
    g = g.astype(mx.float32)
    r2 = beta * r2 + (1 - beta) * mx.mean(mx.square(g))
    g_n = g / (mx.sqrt(r2 / (1 - beta ** t)) + 1e-12)
    if fmt is None:
        a = (1 - gam) * a_state + gam * g_n
    else:
        L, T = fmt
        q = tau / T
        a = (1 - gam) * a_state.astype(mx.float32) * q + gam * g_n
    tf = trit.astype(mx.float32)
    new = mx.clip(tf - mx.where(mx.abs(a) > tau, mx.sign(a), 0), -1, 1)
    a = mx.where(new != tf, 0.0, a)  # reset where the trit moved
    if fmt is not None and rounding == "sr":  # stochastic rounding back to the quantized levels
        a = mx.clip(mx.floor(a / q + mx.random.uniform(shape=a.shape)), -L, L).astype(mx.int8)
    elif fmt is not None:
        if res is not None:
            res = mx.where(new != tf, 0.0, res)  # the residual is reset with the accumulator
        a, res = round_levels(a / q, rounding, res, res_bits)
        a = mx.clip(a, -L, L).astype(mx.int8)
        if out is not None:
            out["res"] = res
    return new.astype(mx.int8), a, r2


def _bitlinear(x, scale, w, dtype):
    """Linear.__call__ for latent_free, with `w` the trits already cast to the compute dtype
    (phase2/train.py substitutes exactly this float copy for the int8 weight)."""
    x = quantize_activations(x.astype(mx.float32))
    return x.astype(dtype) @ (w * scale).astype(dtype).T


def stochastic_int8(e):
    """Per-token (last axis) absmax int8 quantization with unbiased stochastic rounding.

    s = absmax / 127, code = floor(e / s + u) with u ~ U[0, 1), so E[code * s] = e exactly
    and codes stay in [-127, 127]. Returns (codes as float32, s with a trailing axis of 1)."""
    s = mx.maximum(mx.max(mx.abs(e), axis=-1, keepdims=True), 1e-30) / 127.0
    u = mx.random.uniform(shape=e.shape)
    return mx.clip(mx.floor(e / s + u), -127, 127), s


def stochastic_ternary(e):
    """Per-token (last axis) ternarization to {-s, 0, +s} with s = absmax, unbiased.

    Each entry becomes sign(e) * s with probability |e| / s (<= 1 because s is the absmax)
    and 0 otherwise, so E = e. (A mean-abs scale would need P = |e| / s > 1 for the large
    entries, i.e. clipping, which is biased; absmax is the unbiased choice.)
    Returns (codes in {-1, 0, +1} as float32, s with a trailing axis of 1)."""
    a = mx.abs(e)
    s = mx.maximum(mx.max(a, axis=-1, keepdims=True), 1e-30)
    u = mx.random.uniform(shape=e.shape)
    return mx.where(u < a / s, mx.sign(e), 0.0), s


ERR_QUANT = {"int8": stochastic_int8, "ternary": stochastic_ternary}


def quantize_error(e, kind):
    """Dequantized stochastic quantization of the error `e` (float32 out), or `e` if kind == "float".

    Simulated in floats. In integer hardware dW = sum_t s_t c_t (x) xq_t would pre-scale each
    token's int8 activation row by s_t (one multiply per input element per token) and then only
    add/subtract rows selected by the codes: with ternary codes the O(T*in*out) part is pure
    add/subtract/skip. Here the dequantized c * s is rounded to the compute dtype (bf16), the
    same precision the float path's error already has."""
    if kind == "float":
        return e
    c, s = ERR_QUANT[kind](e.astype(mx.float32))
    return c * s


def _bitlinear_vjp(x, scale, w, cot, dtype, err_dw="float", err_dx="float"):
    """Hand-written vjp of _bitlinear, matching what mx.vjp computes, but with dW as a single
    2-D matmul over all tokens (mx.vjp's version keeps more per-layer temporaries alive).

    err_dw / err_dx: "float" (default, exact), "int8" or "ternary" (dW only): the output
    error is stochastically quantized per token (independent draws for dx and dW) before
    the dW = err^T x and dx = err W products. dscale is computed from the same g as dW."""
    xq = quantize_activations(x.astype(mx.float32)).astype(dtype)
    w_eff = (w * scale).astype(dtype)
    if err_dx == "float":
        dx = (cot @ w_eff).astype(mx.float32).astype(x.dtype)  # through astype, STE, astype
    else:  # codes @ trits (integer sums, rounded to the compute dtype like the float path), one scale per token
        c, s = ERR_QUANT[err_dx](cot.astype(mx.float32))
        dx = ((c.astype(dtype) @ w).astype(mx.float32) * (s * scale)).astype(x.dtype)
    out_dim, in_dim = w.shape
    cot_dw = cot if err_dw == "float" else quantize_error(cot, err_dw).astype(cot.dtype)
    g = (cot_dw.reshape(-1, out_dim).T @ xq.reshape(-1, in_dim)).astype(mx.float32)  # dL/dw_eff
    dw = (g * scale).astype(w.dtype)
    dscale = mx.sum(g * w.astype(mx.float32), axis=(0, 1)).reshape(scale.shape)
    return dx, dscale, dw


def ternary_threshold(v):
    """Deterministic per-tensor ternarization: sign(v) where |v| > 0.5 * mean|v|, else 0 (codes only)."""
    a = mx.abs(v)
    return mx.where(a > 0.5 * mx.mean(a), mx.sign(v), 0.0)


def cheap_dw(x, cot, out, scale, dtype, frac=1.0, tern="none"):
    """Cheaper approximations of dW = sum_t e_t (x) xq_t for the dW-cost study (docs/dw_variants.md).

    frac < 1: a fresh random subset of round(frac * N) of the N tokens (independent per layer and
        step), scaled by 1/frac (irrelevant to the trit update, which divides g by its running RMS).
    tern: "thresh" ternarizes e and xq with ternary_threshold (pure add/subtract, no scales);
        "stoch" uses unbiased per-token stochastic ternary codes with their absmax scales for both.
    dscale is exact in every case: sum(g * w) = sum_t e_t . (xq_t w^T) = sum(cot * out) / scale,
    which needs only the forward output (O(N * out)), not dW. Returns (g as float32, dscale)."""
    out_dim, in_dim = cot.shape[-1], x.shape[-1]
    e = cot.reshape(-1, out_dim)
    xq = quantize_activations(x.astype(mx.float32)).reshape(-1, in_dim)
    if frac < 1.0:
        n = e.shape[0]
        k = max(1, round(frac * n))
        idx = mx.argsort(mx.random.uniform(shape=(n,)))[:k]
        e, xq = e[idx], xq[idx]
    if tern == "thresh":
        e, xq = ternary_threshold(e.astype(mx.float32)), ternary_threshold(xq)
    elif tern == "stoch":
        ce, se = stochastic_ternary(e.astype(mx.float32))
        cx, sx = stochastic_ternary(xq)
        e, xq = ce * se, cx * sx
    else:
        assert tern == "none", tern
    g = (e.astype(dtype).T @ xq.astype(dtype)).astype(mx.float32)
    if frac < 1.0:
        g = g / frac
    dscale = (mx.sum(cot.astype(mx.float32) * out.astype(mx.float32)) / scale.astype(mx.float32)).reshape(scale.shape)
    return g, dscale


class LatentFreeState:
    """Per-BitLinear LatentFree state (accumulator, running mean of g^2) and hyperparameters."""

    def __init__(self, model, acc="int8", gamma=None, tau=0.05, beta=0.99, rounding="sr", res_bits=0):
        self.fmt = FORMATS[acc]
        self.gamma, self.tau, self.beta = gamma, tau, beta
        assert rounding in ROUNDINGS, rounding
        self.rounding, self.res_bits = rounding, res_bits
        self.layers = model.bitlinears()  # module path -> Linear
        self.names = sorted(self.layers)
        adt = mx.float32 if self.fmt is None else mx.int8
        self.acc = {n: mx.zeros(self.layers[n].weight.shape, adt) for n in self.names}
        self.g2 = {n: mx.zeros((), mx.float32) for n in self.names}
        # rounding study (docs/rounding.md): error-feedback residual (rtn-ef only) and the running
        # count of accumulators whose rounded value did not change in an update ("rounded to zero")
        self.res = {n: mx.zeros(self.layers[n].weight.shape, mx.float32) for n in self.names} \
            if rounding == "rtn-ef" else {}
        self.nsame = {n: mx.zeros((), mx.float32) for n in self.names}
        self.pending = {}

    def update(self, name, trit, g, t, gam):
        out = {}
        new = trit_update(t, trit, self.acc[name], self.g2[name], g, gam, self.fmt, self.tau, self.beta,
                          self.rounding, self.res.get(name), self.res_bits, out)
        same = mx.sum(new[1] == self.acc[name]).astype(mx.float32) if self.fmt is not None else mx.zeros(())
        self.pending[name] = (out.get("res"), self.nsame[name] + same)
        return new

    def commit(self):
        """Store the residuals and counters produced by this step's update calls."""
        for n, (res, same) in self.pending.items():
            if res is not None:
                self.res[n] = res
            self.nsame[n] = same
        self.pending = {}

    def state(self):
        return [self.res, self.nsame]


class FusedLinear(Linear):
    """A latent-free Linear whose backward pass updates its own trits (see module docstring)."""

    def _fused(self):
        fn = self.__dict__.get("_fused_fn")
        if fn is not None:
            return fn
        dtype = self.dtype

        @mx.custom_function
        def f(x, scale, trit):
            if self._ctx.get("order", True):  # make the float weights only once x exists
                (trit,) = mx.depends([trit], [x])
            return _bitlinear(x, scale, trit.astype(dtype), dtype)

        @f.vjp
        def f_vjp(primals, cotangents, outputs):
            x, scale, trit = primals
            ctx = self._ctx
            cot = [cotangents] if isinstance(cotangents, mx.array) else list(cotangents)
            w = trit
            if ctx.get("order", True):  # not before the backward pass reaches this layer
                (w,) = mx.depends([trit], cot)
            w = w.astype(dtype)  # transient float copy, this layer only
            frac, tern, every = ctx.get("dw_frac", 1.0), ctx.get("dw_tern", "none"), ctx.get("dw_every", 1)
            cheap = frac < 1.0 or tern != "none"
            if cheap:  # dW-cost study: approximate dW, exact dx and dscale
                assert ctx.get("err_dw", "float") == "float" and ctx.get("manual", True)
                dx, _, _ = _bitlinear_vjp(x, scale, w, cot[0], dtype, "float", ctx.get("err_dx", "float"))
                g, dscale = cheap_dw(x, cot[0], outputs[0] if isinstance(outputs, list) else outputs,
                                     scale, dtype, frac, tern)
                dw = (g * scale).astype(w.dtype)
            elif ctx.get("manual", True):
                dx, dscale, dw = _bitlinear_vjp(x, scale, w, cot[0], dtype, ctx.get("err_dw", "float"),
                                                ctx.get("err_dx", "float"))
            else:
                assert ctx.get("err_dw", "float") == ctx.get("err_dx", "float") == "float"
                _, (dx, dscale, dw) = mx.vjp(lambda a, s, b: _bitlinear(a, s, b, dtype), [x, scale, w], cot)
            new = ctx["lf"].update(self._name, trit, dw, ctx["t"], ctx["gam"])
            if every > 1:  # layer i updates only on steps t with (t + i) % every == 0 (staggered)
                lf = ctx["lf"]
                on = mx.remainder(ctx["t"] + self._idx, every) == 0
                old = (trit, lf.acc[self._name], lf.g2[self._name])
                new = tuple(mx.where(on, a, b) for a, b in zip(new, old))
            ctx["new"][self._name] = new
            if ctx.get("order", True):
                dx = mx.depends(dx, [*new, dscale])  # dscale reads dW too: compute it now
            return dx, dscale, mx.zeros_like(trit)

        object.__setattr__(self, "_fused_fn", f)
        return f

    def __call__(self, x):
        return self._fused()(x, self.scale, self.weight)


def fuse(model, lf):
    """Turn every latent-free BitLinear of `model` into a FusedLinear sharing one context."""
    ctx = {"lf": lf, "new": {}}
    for i, (name, m) in enumerate(sorted(model.bitlinears().items())):
        assert m.ternary == "latent_free", name
        m.__class__ = FusedLinear
        object.__setattr__(m, "_name", name)
        object.__setattr__(m, "_idx", i)
        object.__setattr__(m, "_ctx", ctx)
    return ctx


def setup(model, acc="int8", gamma=None, tau=0.05, beta=0.99, lr=None, wd=0.1, fused=True, order=True,
          compile=True, err_dw="float", err_dx="float", dw_frac=1.0, dw_tern="none", dw_every=1,
          rounding="sr", res_bits=0):
    """Build a latent-free Phase 2 training step for `model` (already int8 trits).

    gamma, lr: schedules (callables of the step) for the trit accumulator and the AdamW float params.
    err_dw, err_dx: quantization of each BitLinear's output error for dW ("float", "int8",
    "ternary") and for dx ("float", "int8"); fused mode only (see _bitlinear_vjp).
    dw_frac, dw_tern, dw_every: cheaper-dW variants (fused only; see cheap_dw and
    docs/dw_variants.md): token subsampling, ternary e and x, and updating each layer's trits
    only every k steps (staggered). The defaults are the exact baseline.
    rounding, res_bits: how the trit accumulator is rounded to its levels (round_levels,
    docs/rounding.md); the default "sr" is the original stochastic rounding.
    Returns (train_step(x, y, t) -> loss, state list to mx.eval, LatentFreeState, AdamW).
    """
    assert dw_every == 1 or rounding != "rtn-ef", "the residual is not masked on skipped steps"
    lf = LatentFreeState(model, acc, gamma, tau, beta, rounding, res_bits)
    trit_paths = [f"{n}.weight" for n in lf.names]
    trit_set = set(trit_paths)

    def float_params():
        return tree_unflatten([(k, v) for k, v in tree_flatten(model.trainable_parameters()) if k not in trit_set])

    opt = optim.AdamW(learning_rate=lr, weight_decay=wd)
    opt.init(float_params())
    state = [model.state, opt.state, lf.acc, lf.g2, mx.random.state, *lf.state()]

    if fused:
        ctx = fuse(model, lf)
        ctx["order"] = order
        ctx["err_dw"], ctx["err_dx"] = err_dw, err_dx
        ctx["dw_frac"], ctx["dw_tern"], ctx["dw_every"] = dw_frac, dw_tern, dw_every

        def loss_f(fparams, x, y):
            model.update(fparams)
            return loss_fn(model, x, y)

        grad_fn = mx.value_and_grad(loss_f)

        def step(x, y, t):
            ctx["t"], ctx["gam"], ctx["new"] = t, gamma(t - 1), {}
            loss, gf = grad_fn(float_params(), x, y)
            gf, _ = mlx_optim.clip_grad_norm(gf, 1.0)
            model.update(opt.apply_gradients(gf, float_params()))
            new_trits = []
            for n in lf.names:  # produced during the backward pass above
                trit, lf.acc[n], lf.g2[n] = ctx["new"][n]
                new_trits.append((f"{n}.weight", trit))
            model.update(tree_unflatten(new_trits))
            lf.commit()
            return loss
    else:  # phase2/train.py's train_step
        assert err_dw == err_dx == "float", "error quantization needs the fused step"
        assert dw_frac == 1.0 and dw_tern == "none" and dw_every == 1, "dW variants need the fused step"
        cdtype = next(iter(lf.layers.values())).dtype

        def loss_with(fparams, w, x, y):
            model.update(fparams)
            model.update(w)
            return loss_fn(model, x, y)

        grad_fn = mx.value_and_grad(loss_with, argnums=(0, 1))

        def step(x, y, t):
            trits = {k: model.ternary_weights()[k] for k in trit_paths}
            w = tree_unflatten([(k, trits[k].astype(cdtype)) for k in trit_paths])  # transient floats
            loss, (gf, gw) = grad_fn(float_params(), w, x, y)
            gf, _ = mlx_optim.clip_grad_norm(gf, 1.0)
            model.update(opt.apply_gradients(gf, float_params()))
            gw = dict(tree_flatten(gw))
            gam = gamma(t - 1)
            new_trits = []
            for n, k in zip(lf.names, trit_paths):
                new, lf.acc[n], lf.g2[n] = lf.update(n, trits[k], gw[k], t, gam)
                new_trits.append((k, new))
            model.update(tree_unflatten(new_trits))  # back to int8: floats are freed
            lf.commit()
            return loss

    if compile:
        from functools import partial

        step = partial(mx.compile, inputs=state, outputs=state)(step)
    return step, state, lf, opt


def make_model(cfg, seed=0):
    """phase2/train.py's model: same init as Phase 1, trits stored as int8."""
    mx.random.seed(seed)
    model = Transformer(cfg)
    model.update(tree_unflatten([(k, w.astype(mx.int8)) for k, w in model.ternary_weights().items()]))
    mx.eval(model.parameters())
    return model
