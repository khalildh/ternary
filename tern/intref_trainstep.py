"""Float-free training of the integer ternary transformer: the exact reference (the spec).

One training step (docs/integer_trainer.md), every value an integer:

    batch      B windows of T + 1 tokens from a uint16 token file, starts from a Park-Miller LCG
    forward    intref_train.forward with the tape and the integer loss (dlogits Q24, shift 0)
    backward   ihead_bwd -> inorm_bwd(final norm) -> per layer, top down: down BitLinear,
               mlp_subln, SwiGLU, gate/up BitLinears, mlp_norm, o BitLinear, attn_subln, attention,
               RoPE, q/k/v BitLinears, attn_norm -> iembed_bwd       (tern/intref_bwd.py)
    BitLinear  dy (Q24) -> iqerr8 -> matvec_t (weights before the update) -> ierr_rescale = dx
               dy -> iqerr3 -> outer_acc -> integer trit update (intref_update.apply_update, the
               trit update's spec: 2-trit accumulator, normalizer, counter-based PRNG)
    others     integer SR rule tern/intref_params.py (normalizer without lag, global gradient-norm clipping,
               the BitLinear scales as one tensor); or the sign-SGD placeholder tern/intref_signsgd.py

The tern program examples/train_int.tern does exactly this, op by op, and must agree bit for bit
(interpreter and compiled; phase2/check_train_int.py, tests/test_train_int.py).

PRNG streams. Every random draw is lowbias32((i + key) mod 2^32), key = prng_key(seed, ctr):
    error quantizers   seed_err = run_seed + 2^32; ctr = 256 t + 2 j (iqerr3), 256 t + 2 j + 1
                       (iqerr8), j = 7 layer + site (q k v o gate up down = 0..6); needs n_layers <= 18
    embedding update   seed_err, ctr = 256 t + 255
    trit update        TrainState(rows, cols, seed) with seed = run_seed + (2 + j) 2^32: the update keys on
                       (seed, its own step counter), docs/integer_update.md
so no two quantizer calls of a run share (seed, ctr), and domains differ in the seed's high word.

Schedules (integers): s = t - 1, sched(s) in Q16 = phase0.optim.cosine's shape (linear warmup
(s + 1) / warmup, then 0.1 + 0.9 * (1 + cos(pi f)) / 2) with the cosine from a 65-entry Q16 table and
linear interpolation; gamma, eta, the embedding rate and the gain / scale steps are
floor(peak * sched / 2^16).
"""

import math
from dataclasses import dataclass, fields

import numpy as np

from . import intref as R
from . import intref_bwd as B
from . import intref_params as PR
from . import intref_signsgd as PU
from . import intref_train as RT
from . import intref_update as IU
from .intref import I64

LINEARS = ("q", "k", "v", "o", "gate", "up", "down")
GAINS = ("attn_norm", "attn_subln", "mlp_norm", "mlp_subln")
CTR_STRIDE = 256
LCG_A, LCG_M = 48271, 2147483647
COS_TABLE = [round((1 + math.cos(math.pi * j / 64)) / 2 * 65536) for j in range(65)]  # Q16, built offline
SCHED_MIN, SCHED_SPAN = 6554, 58982  # 0.1 and 0.9 in Q16


@dataclass
class HP:
    """Hyperparameters, all integers (the tern program reads them from a .npy in this order)."""
    B: int = 16                 # sequences per step
    T: int = 256                # tokens per sequence
    steps: int = 1000           # total steps (schedule length)
    warmup: int = 100
    seed: int = 1               # run seed: PRNG streams
    data_seed: int = 12345      # LCG state for the batch starts, in [1, 2^31 - 2]
    gamma: int = 197            # trit accumulator decay, Q16 (3e-3)
    eta: int = 7864             # pressure gain gamma * T / tau, Q16 (3e-3 * 2 / 0.05 = 0.12)
    lr_embed: int = 131072      # embedding: int8 steps per update, Q16 (2)
    lr_gain: int = 200          # gains: Q16 units per update (3e-3)
    lr_scale: int = 8000        # weight scales: Q24 units per update (4.8e-4)
    eval_every: int = 100       # 0: no evaluation during training
    eval_windows: int = 32      # validation windows of T tokens (a multiple of B)
    err_dw: int = 0             # weight-gradient errors: 0 int8 (iqerr8w + outer_acc8), 1 ternary (iqerr3 + outer_acc)
    params: int = 0             # non-ternary rule: 0 integer SR (tern/intref_params.py), 1 sign-SGD placeholder
    lr: int = 6442451           # integer SR step size, Q32: 1.5e-3 (phase2's AdamW peak; stable with nolag)
    wd_div: int = 10            # embedding weight decay = 1 / wd_div (lrwd = lr / wd_div): 0.1
    nolag: int = 1              # integer SR normalizer: 1 includes this step's mean square (MLX's), 0 lags one step
    clip: int = 1               # 1: global gradient-norm clipping of the non-ternary gradients (clip_grad_norm(1.0))
    scale_group: int = 1        # 1: all BitLinear scales one tensor (one normalizer) with dL/dscale; 0: per tensor, dot
    scale_min: int = 1          # floor of the SR-trained BitLinear scales, Q24 (4096 = 2.4e-4 trained worse: MLX drives L0.o to ~0)
    acc_frac: int = 0           # trit accumulators' fractional bits (docs/integer_update.md "Finer accumulators"): 0 whole levels


ERR_DW_INT8, ERR_DW_TERNARY = 0, 1
PARAMS_INT, PARAMS_SIGNSGD = 0, 1
SR_ETA, SR_B1, SR_B2 = 1 << 16, 58982, 64881  # integer SR: eta fixed; b1, b2 unused
# gradient units handed to the rule: dE (Q24 sums, max ~3e9 on smoke at init) >> 4; gains' dg (Q24, ~2e8)
# and the scales' dot (~1e6) as they are; saturated to int32
G_SHIFT_EMBED, G_SHIFT_GAIN, G_SHIFT_SCALE = 4, 0, 0
I32MAX = (1 << 31) - 1
Q19_DOTS = ("q", "k", "v", "gate", "up")  # idot(dy Q24, y Q11, 16): Q19; o, down: idot(Q24, Q16, 24): Q16
CLIP_F = 8  # the clipping norm's unit: sum-loss gradients wrt the real parameters in Q8


HP_KEYS = [f.name for f in fields(HP)]


def hp_vector(hp):
    return np.array([getattr(hp, k) for k in HP_KEYS], dtype=np.int64)


def fdiv(a, b):
    return a // b  # (tern: floor division of a >= 0 by b > 0 with the round-to-nearest `/`)


def sched(s, total, warmup):
    """Q16 schedule factor of step index s (= t - 1)."""
    if s < warmup:
        return fdiv((s + 1) * 65536, warmup)
    f = min(fdiv((s - warmup) * 65536, max(1, total - warmup)), 65536)
    i = fdiv(f, 1024)
    c = COS_TABLE[64]
    if i < 64:
        c = COS_TABLE[i] - fdiv((COS_TABLE[i] - COS_TABLE[i + 1]) * (f - i * 1024), 1024)
    return SCHED_MIN + fdiv(SCHED_SPAN * c, 65536)


def lcg(state):
    return (LCG_A * state) % LCG_M


def seed_err(hp):
    return hp.seed + (1 << 32)


def seed_tensor(hp, j):
    return hp.seed + ((2 + j) << 32)


class Data:
    """uint16 token file; windows of T + 1 tokens."""

    def __init__(self, path):
        self.tok = np.memmap(path, dtype=np.uint16, mode="r")

    def window(self, start, n):
        return np.asarray(self.tok[start:start + n], dtype=I64)


class Trainer:
    """The integer model (IntModel), one TrainState per BitLinear, the data LCG."""

    def __init__(self, m, hp, train_path, valid_path=None):
        self.M = R.IntModel({k: np.array(v) for k, v in m.items()})
        self.hp = hp
        if self.M.n_layers * 7 * 2 > CTR_STRIDE - 1:
            raise ValueError("too many layers for the counter stride")
        self.states = {}
        for i in range(self.M.n_layers):
            for jj, k in enumerate(LINEARS):
                W = self.M[f"layers.{i}.{k}.codes"]
                self.states[i, k] = IU.TrainState(*W.shape, seed_tensor(hp, 7 * i + jj), hp.acc_frac)
        # integer SR states (tern/intref_params.py): embedding (per-row normalizer), gains, scales;
        # seeds run_seed + (1000 + k) 2^32, k = 0 embedding, 1 + 4 i + g gains, 1 + 4 L final norm,
        # 2 + 4 L + 7 i + j scales
        L4 = 4 * self.M.n_layers
        sd = lambda k: hp.seed + ((1000 + k) << 32)  # noqa: E731
        self.pst = {"embed": PR.ParamState(self.M.E8.astype(I64), sd(0), "sr", e=self.M.Escale)}
        for i in range(self.M.n_layers):
            for g, k in enumerate(GAINS):
                self.pst[i, k] = PR.ParamState(self.M[f"layers.{i}.{k}"], sd(1 + 4 * i + g), "sr", f=PR.F_GAIN)
            for j, k in enumerate(LINEARS):
                self.pst[i, k] = PR.ParamState(np.array([int(self.M[f"layers.{i}.{k}.scale"])]),
                                               sd(2 + L4 + 7 * i + j), "sr", f=PR.F_SCALE)
        self.pst["norm"] = PR.ParamState(self.M["norm"], sd(1 + L4), "sr", f=PR.F_GAIN)
        # scale_group: every BitLinear scale in one tensor (7 i + j), seeded like the first scale's state
        self.pst["scales"] = PR.ParamState(np.array([int(self.M[f"layers.{i}.{k}.scale"]) for i in range(self.M.n_layers)
                                                     for k in LINEARS]), sd(2 + L4), "sr", f=PR.F_SCALE)
        self.train = Data(train_path)
        self.valid = Data(valid_path) if valid_path else None
        self.lcg = hp.data_seed
        self.t = 0
        self.max_flips, self.max_flips_t = 0, 0  # monitoring: the largest one-step flips so far, its step
        self.cap = None  # diagnostics (phase2/grad_compare.py): a dict to record gradients and updates in
        self.exact_dx = False  # diagnostics: BitLinear dx without error quantization (not the program's step)

    # ------------------------------------------------------------------ data
    def batch(self):
        hp = self.hp
        n = len(self.train.tok) - hp.T - 1
        rows = []
        for _ in range(hp.B):
            self.lcg = lcg(self.lcg)
            rows.append(self.train.window(self.lcg % n, hp.T + 1))
        w = np.stack(rows)
        return w[:, :-1], w[:, 1:]

    # ------------------------------------------------------------------ one step
    def step(self):
        """One training step. Returns dict(loss_sum (Q16), tokens, flips, sat, changed)."""
        M, hp = self.M, self.hp
        self.t += 1
        t = self.t
        sc = sched(t - 1, hp.steps, hp.warmup)
        gamma, eta = fdiv(hp.gamma * sc, 65536), fdiv(hp.eta * sc, 65536)
        tokens, targets = self.batch()
        N, D, H, Tq = hp.B * hp.T, M.D, M.n_heads, hp.T
        tape = RT.forward(M, tokens, targets, exact=True)
        fin = tape.final
        rows = lambda a: np.asarray(a, dtype=I64).reshape(N, -1)  # noqa: E731
        vec = lambda a: np.asarray(a, dtype=I64).reshape(N)  # noqa: E731
        loss_sum = int(fin["loss"].sum())
        B.sat_count()
        dh, dE = B.ihead_bwd(M.E8, M.Escale, rows(fin["h_head.q"]), vec(fin["h_head.a"]), rows(fin["dlogits"]))
        dx, dg_final = B.inorm_bwd(rows(fin["x"]), M["norm"], dh)
        dgain, dots, flips = {}, {}, 0
        se = seed_err(hp)

        def lin(i, k, dy, q8, a):
            nonlocal flips
            j = 7 * i + LINEARS.index(k)
            ctr = CTR_STRIDE * t + 2 * j
            p = f"layers.{i}.{k}"
            W = M[p + ".codes"]
            if self.exact_dx:
                dxl = B.satc(R.rshr(R.rshr(B._mm(dy, W), 8) * int(M[p + ".scale"]), 16))
            else:
                qe, m = B.iqerr8(dy, se, ctr + 1)
                dxl = B.ierr_rescale(B._mm(qe, W), m, int(M[p + ".scale"]))
            if hp.err_dw == ERR_DW_INT8:  # int8 x int8 weight gradient (outer_acc8), then the trit update
                G = B._mm(B.iqerr8w(dy, a, se, ctr).T, q8)
            else:  # ternary errors, multiplication-free (outer_acc, then the trit update)
                tau, s, _ = B.iqerr3(dy, a, se, ctr)
                V = s[:, None] * q8
                if V.size and int(np.abs(V).max()) * N >= 1 << 31:
                    raise ValueError("trit update: gradient may overflow int32")
                G = B._mm(tau.T, V)  # = outer_acc(tau, s, q8)
            if self.cap is not None:
                st = self.states[i, k]
                self.cap[i, k] = dict(dy=np.array(dy), q8=np.array(q8), a=np.array(a), G=np.array(G), W=W.copy(),
                                      acc=st.acc.copy(), dx=np.array(dxl))
            flips += IU.apply_update(W, self.states[i, k], G, eta, gamma)
            if self.cap is not None:
                st = self.states[i, k]
                self.cap[i, k].update(W_new=W.copy(), K=st.K, S=st.S, eta=eta, gamma=gamma)
            return dxl

        for i in reversed(range(M.n_layers)):
            L = tape.layers[i]
            g = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
            x_next = rows(tape.layers[i + 1]["x"] if i + 1 < M.n_layers else fin["x"])
            x_in, x_mlp = rows(L["x"]), rows(L["x_mlp"])
            # MLP block
            dots[i, "down"] = PU.idot(dx, x_next, 24) - PU.idot(dx, x_mlp, 24)
            dgg = lin(i, "down", dx, rows(L["h_down.q"]), vec(L["h_down.a"]))
            dgg, dgain[i, "mlp_subln"] = B.inorm_bwd(rows(L["g"]), g("mlp_subln"), dgg)
            gate, up = rows(L["gate"]), rows(L["up"])
            dsg, dup = B.imul_bwd(R.isilu(gate, M["silu"]), up, dgg, R.F_H, R.F_H)
            dgate = B.isilu_bwd(gate, dsg, B.DSILU)
            dots[i, "gate"] = PU.idot(dgate, gate, 16)
            dots[i, "up"] = PU.idot(dup, up, 16)
            hq, ha = rows(L["h_mlp.q"]), vec(L["h_mlp.a"])
            dh3 = B.iaddc(lin(i, "gate", dgate, hq, ha), lin(i, "up", dup, hq, ha))
            dxb, dgain[i, "mlp_norm"] = B.inorm_bwd(x_mlp, g("mlp_norm"), dh3)
            dx = B.iaddc(dx, dxb)
            # attention block
            dots[i, "o"] = PU.idot(dx, x_mlp, 24) - PU.idot(dx, x_in, 24)
            datt = lin(i, "o", dx, rows(L["h_o.q"]), vec(L["h_o.a"]))
            datt, dgain[i, "attn_subln"] = B.inorm_bwd(rows(L["att"]), g("attn_subln"), datt)
            Q, K, V = (np.asarray(L[n], dtype=I64).reshape(hp.B, Tq, D) for n in ("q", "k", "v"))
            dQ, dK, dV = B.iattn_bwd(Q, K, V, np.asarray(datt).reshape(hp.B, Tq, D), H)
            dQ, dK, dV = rows(dQ), rows(dK), rows(dV)
            dots[i, "q"] = PU.idot(dQ, rows(Q), 16)
            dots[i, "k"] = PU.idot(dK, rows(K), 16)
            dots[i, "v"] = PU.idot(dV, rows(V), 16)
            pos = np.arange(Tq)[None, :]
            dQ = rows(B.irope_bwd(dQ.reshape(hp.B, Tq, D), pos, H, M["rope"]))
            dK = rows(B.irope_bwd(dK.reshape(hp.B, Tq, D), pos, H, M["rope"]))
            hq, ha = rows(L["h_attn.q"]), vec(L["h_attn.a"])
            dh1 = B.iaddc(B.iaddc(lin(i, "q", dQ, hq, ha), lin(i, "k", dK, hq, ha)), lin(i, "v", dV, hq, ha))
            dxb, dgain[i, "attn_norm"] = B.inorm_bwd(x_in, g("attn_norm"), dh1)
            dx = B.iaddc(dx, dxb)
        dEmb = B.iembed_bwd(dE, tokens.reshape(-1), dx)
        sat = B.sat_count()
        if self.cap is not None:
            self.cap.update(tokens=tokens, targets=targets, dEmb=dEmb, dE_head=np.array(dE), dgain=dict(dgain),
                            dg_final=dg_final, dots=dict(dots), sc=sc, loss_sum=loss_sum)
        changed = self.update_params(t, sc, dEmb, dgain, dg_final, dots)
        if flips > self.max_flips:
            self.max_flips, self.max_flips_t = flips, t
        return dict(loss_sum=loss_sum, tokens=N, flips=flips, sat=sat, changed=changed)

    def update_params(self, t, sc, dEmb, dgain, dg_final, dots):
        """The non-ternary parameters: integer SR (tern/intref_params.py, docs/integer_params.md) with
        the gradients in a fixed unit (isat_shr); or the sign-SGD placeholder. Returns the
        clipped values (SR) / the changed values (sign-SGD)."""
        M, hp = self.M, self.hp
        if hp.params == PARAMS_INT:
            lr = fdiv(hp.lr * sc, 65536)
            lrwd = fdiv(lr, hp.wd_div)
            L = M.n_layers
            ge = isat_shr(dEmb, G_SHIFT_EMBED)
            gg = {(i, k): isat_shr(dgain[i, k], G_SHIFT_GAIN) for i in range(L) for k in GAINS}  # this order
            gg["norm"] = isat_shr(dg_final, G_SHIFT_GAIN)
            gs = np.array([scale_grad(dots[i, k], int(M[f"layers.{i}.{k}.scale"]), k) for i in range(L) for k in LINEARS])
            gmul = clip_gmul(hp.B * hp.T, ge, list(gg.values()), gs) if hp.clip else 1 << 16
            self.last_gmul = gmul
            kw = dict(lag=hp.nolag == 0, gmul=gmul)
            st = self.pst["embed"]
            clips = PR.update(st, ge.reshape(st.P.shape), lr, lrwd, SR_ETA, SR_B1, SR_B2, **kw)
            M.E8[...] = st.P
            M.Escale[...] = st.e
            M.m["embed.scale"] = M.Escale  # IntModel keeps an int64 copy; save that
            for i in range(L):
                for k in GAINS:
                    st = self.pst[i, k]
                    clips += PR.update(st, gg[i, k], lr, 0, SR_ETA, SR_B1, SR_B2, **kw)
                    M[f"layers.{i}.{k}"][...] = st.P
                if not hp.scale_group:
                    for k in LINEARS:
                        st = self.pst[i, k]
                        clips += PR.update(st, isat_shr(np.array([dots[i, k]]), G_SHIFT_SCALE), lr, 0, SR_ETA, SR_B1,
                                           SR_B2, **kw)
                        st.P[0] = clamp_scale(int(st.P[0]), hp.scale_min)
                        M.m[f"layers.{i}.{k}.scale"] = np.array(int(st.P[0]), dtype=I64)
            if hp.scale_group:
                st = self.pst["scales"]
                clips += PR.update(st, gs, lr, 0, SR_ETA, SR_B1, SR_B2, **kw)
                for i in range(L):
                    for j, k in enumerate(LINEARS):
                        st.P[7 * i + j] = clamp_scale(int(st.P[7 * i + j]), hp.scale_min)
                        M.m[f"layers.{i}.{k}.scale"] = np.array(int(st.P[7 * i + j]), dtype=I64)
            st = self.pst["norm"]
            clips += PR.update(st, gg["norm"], lr, 0, SR_ETA, SR_B1, SR_B2, **kw)
            M["norm"][...] = st.P
            return clips
        rate = fdiv(hp.lr_embed * sc, 65536)
        sg, ss = fdiv(hp.lr_gain * sc, 65536), fdiv(hp.lr_scale * sc, 65536)
        changed = PU.iupd_embed(M.E8, dEmb, rate, seed_err(hp), CTR_STRIDE * t + CTR_STRIDE - 1)
        for i in range(M.n_layers):
            for k in ("attn_norm", "attn_subln", "mlp_norm", "mlp_subln"):
                changed += PU.iupd_gain(M[f"layers.{i}.{k}"], dgain[i, k], sg)
            for k in LINEARS:
                p = f"layers.{i}.{k}.scale"
                new = PU.iupd_scale(int(M[p]), dots[i, k], ss)
                changed += new != int(M[p])
                M.m[p] = np.array(new, dtype=I64)
        changed += PU.iupd_gain(M["norm"], dg_final, sg)
        return changed

    # ------------------------------------------------------------------ evaluation
    def evaluate(self):
        """(sum of per-token losses Q16, tokens) over eval_windows windows from the start of valid."""
        hp = self.hp
        tot, n = 0, 0
        for b0 in range(0, hp.eval_windows, hp.B):
            w = np.stack([self.valid.window(j * hp.T, hp.T + 1) for j in range(b0, b0 + hp.B)])
            tape = RT.forward(self.M, w[:, :-1], w[:, 1:], exact=True)
            tot += int(tape.final["loss"].sum())
            n += w.shape[0] * hp.T
        return tot, n

    def scales_at_min(self):
        """(BitLinear scales at the floor (<= scale_min: the layer is switched off), all BitLinear scales)."""
        sc = [int(self.M[f"layers.{i}.{k}.scale"]) for i in range(self.M.n_layers) for k in LINEARS]
        return sum(s <= self.hp.scale_min for s in sc), len(sc)

    def eval_monitor(self):
        """The eval line's monitoring fields (examples/train_int.tern's eval_line)."""
        n, tot = self.scales_at_min()
        return f"scales_at_min={n}/{tot} max_flips={self.max_flips}@{self.max_flips_t}"

    def model_dict(self):
        """The model in the load_imodel format (np.savez-able)."""
        return {k: np.asarray(v) for k, v in self.M.m.items()}


# ------------------------------------------------------------------ glue for the integer parameter rule


def isat_shr(x, k):
    """The integer gradient handed to tern/intref_params.py: rshr(x, k) saturated to +-(2^31 - 1), in a
    FIXED unit per tensor kind (G_SHIFT_*), so the rule's running mean square sees one unit. (A
    per-call power-of-two unit, as phase2/train_intparams.py --exact uses, made the smoke run unstable.)"""
    x = np.asarray(x, dtype=I64)
    return np.clip(R.rshr(x, k), -I32MAX, I32MAX)


def scale_grad(dot, s, k):
    """dL/dscale in Q16 (sum loss) of BitLinear site k from dot = scale dL/dscale (Q19 for q k v gate up, Q16
    for o down) and the scale s (Q24): round(dot 2^(24 or 21) / s) with |dot| first saturated to 2^31 - 1,
    the result saturated to +-(2^31 - 1). Rounding: half away from zero (sign * floor((|a| + s // 2) / s))."""
    d = max(-I32MAX, min(I32MAX, int(dot)))
    a = abs(d) << (21 if k in Q19_DOTS else 24)
    g = (a + s // 2) // s
    return max(-I32MAX, min(I32MAX, g if d >= 0 else -g))


def clip_gmul(N, ge, gains, gs):
    """Global gradient-norm clipping (MLX's clip_grad_norm(g, 1.0) of the mean-loss float gradients) in
    integers: the squared norm of all non-ternary gradients in one unit (sum loss, wrt the real
    parameters, Q8: CLIP_F), from the int32 gradients handed to the rule (embedding Q20, gains Q24,
    scales Q16) with idot's exact rounded squares:
        S2 = idot(ge, ge, 24) + sum_gains idot(g, g, 32) + idot(gs, gs, 16)   (sums saturate at 2^62)
    the mean-loss norm exceeds 1 iff S2 > (N 2^8)^2; then gmul = floor(N 2^8 2^16 / isqrt(S2)) (Q16, < 2^16),
    else 2^16. The rule multiplies every gradient by gmul (param_update's gmul)."""
    S2 = 0
    for x in [PU.idot(ge, ge, 24)] + [PU.idot(g, g, 32) for g in gains] + [PU.idot(gs, gs, 16)]:
        S2 = PU.DOT_MAX if x > PU.DOT_MAX - S2 else S2 + x  # saturating at 2^62 (tern's int range)
    nt = N << CLIP_F
    if S2 <= nt * nt:
        return 1 << 16
    return fdiv(nt << 16, math.isqrt(S2))


def clamp_scale(v, smin=1):
    """BitLinear weight scales stay in [smin, 2^24 - 1] (ierr_rescale needs w < 2^24). With smin = 1 a scale
    that shrinks to the bottom switches its layer off for good (its integer output rounds to 0, so its dot
    is exactly 0); the smoke runs train better that way than with a floor (layer 0's o scale goes there,
    as MLX's float scale goes to ~0 / negative), so the floor (HP.scale_min) defaults to 1."""
    return int(min(PU.SCALE_MAX, max(smin, v)))
