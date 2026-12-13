"""The integer hybrid as a float MLX model for computing edits, and the integer side of an edit.

FloatHybrid is tern/intref_hybrid.py's forward in float32 on the real values of the int8 weights (W8 e / 2^32): the
RMSNorms, RoPE, the K / V levels (cfg.KVQ, straight-through), the codes l2-normalized and rounded to the CQ levels
(straight-through), the pair code x (x) y and the cube's sqrt(D) C xy. The int8 quantizations of the activations
(norm outputs, O) are left out: its logits track the integer model's closely (edit/README in docs/fact_editing.md:
top-1 agreement), and every result is measured on the exact integer model (edit/evaluate.py).

An edit is a float delta dC (D, F^2) per edited layer, in real units. `apply_delta` writes it into the checkpoint's
int16 master P (real = P e / 2^40) as the trainer's update does: P += round(dC 2^40 / e). The forward reads
W8 = rshr(P, 8), so the master's 8 low bits act as dither: deltas below one int8 step still move some weights.
A row whose master would leave +-32512 gets a larger scale e (the row requantized, as the trainer grows scales),
or (rescale=False) is clipped. `quantized_cube` is the clipping write inside the float model (straight-through), so
the grad method's delta is optimized through the int8 rounding and the clip it will meet.
"""

import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from ternary.paths import ROOT

I64 = np.int64
EPS = 1e-5


# the file each loaded array came from (id -> (array, path)): write_params links unchanged arrays instead of writing them
_SRC = {}


# a YaRN fine-tune's RoPE (L, T0) of the last checkpoint load() read (HD.rope_of: rope.npy; (0, 0) the plain table):
# the integer model's forwards (int_logits, int_greedy, the compiled batch: write_params copies it) and the float
# replica's tables use it
ROPE = [0, 0]


def load(ckpt):
    """(cfg, par) of an integer hybrid checkpoint RUN/step_NNNNN (RUN/cfg.npy)."""
    cfg, par = HD.load_params(str(ckpt))
    ROPE[:] = HD.rope_of(str(ckpt))
    for n, a in par.items():
        _SRC[id(a)] = (a, (Path(ckpt) / f"{n}.npy").resolve())
    return cfg, par


def real(par, n):
    return H.real_mat(par, n).astype(np.float32)


def rope_tables(T, DH, q=False):
    """cos, sin (T, DH / 2) of k's table, or q's (q=True; the same unless YaRN: ROPE)."""
    tk, tq = H.rope_tables(T, DH, ROPE[1], ROPE[0])
    tb = (tq if q else tk).astype(np.float32) / 16384.0
    return mx.array(tb[..., 0]), mx.array(tb[..., 1])


def ste(x, q):
    """q in the forward, the gradient of x."""
    return x + mx.stop_gradient(q - x)


class FloatHybrid:
    """The float replica. Parameters are frozen mx arrays; edits enter as `deltas` {layer: dC (D, F^2)}."""

    def __init__(self, cfg, par, tmax=256):
        self.cfg, self.par = cfg, par
        c = cfg
        self.D, self.F, self.NL, self.H, self.DH = c.D, c.F, c.NL, c.H, c.DH
        self.E = mx.array(real(par, "E"))
        self.L = []
        for l in range(c.NL):
            self.L.append(dict(
                ga=mx.array((par[f"{l}.ga"] / 65536.0).astype(np.float32)),
                gm=mx.array((par[f"{l}.gm"] / 65536.0).astype(np.float32)),
                qkv=mx.array(real(par, f"{l}.qkv")), o=mx.array(real(par, f"{l}.o")),
                xy=mx.array(real(par, f"{l}.xy")), C=mx.array(real(par, f"{l}.C"))))
        self.gf = mx.array((par["gf"] / 65536.0).astype(np.float32))
        self.cos, self.sin = rope_tables(tmax, self.DH)
        self.cosq, self.sinq = rope_tables(tmax, self.DH, q=True)
        self.sqd = math.sqrt(c.D)
        self.master = {}

    def set_cubes(self, par, layers):
        """Take layers' cubes from par (after an edit was written into it)."""
        self.par = par
        for l in layers:
            self.L[l]["C"] = mx.array(real(par, f"{l}.C"))
            self.master.pop(l, None)

    # ------------------------------------------------------------ edits through the int8 rounding
    def cube_master(self, l):
        """(P, e) of layer l's cube as float32 mx arrays (cached): the int16 master and the Q32 row scale."""
        if l not in self.master:
            P = self.par[f"{l}.C"].astype(np.float32)
            e = self.par[f"{l}.C.e"].astype(np.float64)
            self.master[l] = (mx.array(P), mx.array((e / 2.0**32).astype(np.float32)))
        return self.master[l]

    def quantized_cube(self, l, dC):
        """Layer l's cube after the write P += dC 2^40 / e, as the forward reads it (int8), straight-through in dC
        (apply_delta with rescale=False: a master past +-32512 is clipped, and passes no gradient)."""
        P, s = self.cube_master(l)                  # s = e / 2^32: real per int8 step
        Pn = mx.clip(P + dC * (256.0 / s[:, None]), -H.QMAX16, H.QMAX16)   # no gradient past the clip
        W8 = mx.floor((mx.round(Pn) + 128.0) / 256.0)
        return ste(Pn / 256.0, W8) * s[:, None]

    # ------------------------------------------------------------ the forward
    def norm(self, x, g):
        return x * mx.rsqrt((x * x).mean(axis=-1, keepdims=True) + EPS) * g

    def rope(self, x, T, q=False):
        B = x.shape[0]
        v = x.reshape(B, T, self.H, self.DH)
        hd = self.DH // 2
        cos, sin = (self.cosq, self.sinq) if q else (self.cos, self.sin)
        c, s = cos[:T][None, :, None, :], sin[:T][None, :, None, :]
        x1, x2 = v[..., :hd], v[..., hd:]
        return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(B, T, self.D)

    def kvq(self, z, T):
        L = self.cfg.KVQ
        B = z.shape[0]
        v = z.reshape(B, T, self.H, self.DH)
        M = mx.max(mx.abs(v), axis=-1, keepdims=True)
        if L == 1:
            S1 = mx.sum(mx.abs(v), axis=-1, keepdims=True)
            q = mx.sign(v) * (2 * self.DH * mx.abs(v) > S1) * (S1 / self.DH)
        else:
            q = mx.sign(v) * mx.floor(L * mx.abs(v) / mx.maximum(M, 1e-12) + 0.5) * (M / L)
        return ste(v, q).reshape(B, T, self.D)

    def codes(self, p):
        """l2-normalized code of each half, on the CQ levels (straight-through)."""
        CQ = self.cfg.CQ
        n = mx.sqrt(mx.sum(p * p, axis=-1, keepdims=True) + 1e-6)
        m = mx.max(mx.abs(p), axis=-1, keepdims=True)
        c8 = mx.floor(mx.abs(p) * CQ / mx.maximum(m, 1e-12) + 0.5) * mx.sign(p)
        return ste(p / n, c8 * m / (CQ * n))

    def pair(self, l, hm):
        """Layer l's pair code (B, T, F^2) of its FFN input (already normalized)."""
        B, T, _ = hm.shape
        p = hm @ self.L[l]["xy"].T
        cx, cy = self.codes(p[..., :self.F]), self.codes(p[..., self.F:])
        return (cx[..., :, None] * cy[..., None, :]).reshape(B, T, self.F * self.F)

    def forward(self, tok, deltas=None, dmask=None, quantize=True, add=None, collect=None):
        """Logits (B, T, V) of tok (B, T) ints.
        deltas: {l: dC}; dmask (B, T) float: the delta's contribution is applied only where dmask is 1 (the edit's
        key positions while optimizing; None: everywhere, as the edited checkpoint does). quantize: deltas through
        the int8 write (quantized_cube) instead of added in float. add: {l: (B, T, D)} added to layer l's output
        (the residual delta of ROME's v*). collect: {} filled with {l: (pair code, x after layer l)}."""
        deltas = deltas or {}
        tok = mx.array(tok)
        B, T = tok.shape
        x = self.E[tok]
        mask = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)
        scale = 1.0 / math.sqrt(self.DH)
        for l in range(self.NL):
            P = self.L[l]
            h = self.norm(x, P["ga"])
            qkv = h @ P["qkv"].T
            q = self.rope(qkv[..., :self.D], T, q=True)
            k = self.kvq(self.rope(qkv[..., self.D:2 * self.D], T), T)
            v = self.kvq(qkv[..., 2 * self.D:], T)
            sh = lambda z: z.reshape(B, T, self.H, self.DH).transpose(0, 2, 1, 3)  # noqa: E731
            S = (sh(q) @ sh(k).transpose(0, 1, 3, 2)) * scale + mask
            O = (mx.softmax(S, axis=-1) @ sh(v)).transpose(0, 2, 1, 3).reshape(B, T, self.D)
            xm = x + O @ P["o"].T
            xy = self.pair(l, self.norm(xm, P["gm"]))
            y = xy @ P["C"].T
            if l in deltas:
                if quantize:
                    dy = xy @ (self.quantized_cube(l, deltas[l]) - P["C"]).T
                else:
                    dy = xy @ deltas[l].T
                y = y + (dy if dmask is None else dy * dmask[..., None])
            x = xm + self.sqd * y
            if add is not None and l in add:
                x = x + add[l]
            if collect is not None:
                collect[l] = (xy, x)
        return self.norm(x, self.gf) @ self.E.T


# ------------------------------------------------------------------ the integer side

def apply_delta(par, deltas, rescale=True, headroom=1.0):
    """A copy of par with the float deltas {l: dC (D, F^2)} written into the cubes' int16 masters (see the module
    docstring). Returns (par', stats): stats per layer = rows rescaled, int8 weights changed. rescale=False clips
    the masters instead (as quantized_cube, which the grad method optimizes through). headroom < 1: a rescaled row's
    largest master is headroom * 32512 (else exactly the bound, so that the next write to the row rescales it again)."""
    out = dict(par)
    stats = {}
    for l, d in deltas.items():
        n = f"{l}.C"
        P = par[n].astype(np.float64)
        e = par[n + ".e"].astype(np.float64)
        w = P * e[:, None] / 2.0**40 + np.asarray(d, np.float64)    # the new real master
        e2 = e.copy()
        big = (np.abs(w).max(axis=1) / (e / 2.0**40) > H.QMAX16) & rescale
        e2[big] = np.ceil(np.abs(w[big]).max(axis=1) / (H.QMAX16 * headroom) * 2.0**40)
        assert (e2 < H.E_MAX).all(), "row scale out of range"
        Pn = P + np.asarray(d, np.float64) * 2.0**40 / e[:, None]
        Pn[big] = w[big] * 2.0**40 / e2[big, None]
        Pn = np.clip(np.round(Pn), -H.QMAX16, H.QMAX16).astype(I64)
        out[n], out[n + ".e"] = Pn, e2.astype(I64)
        stats[l] = dict(rescaled=int(big.sum()), w8_changed=int((H.w8(Pn) != H.w8(par[n])).sum()))
    return out, stats


def save_checkpoint(src, dst, par, layers):
    """dst: a copy of checkpoint src (every file: momenta, rule states) with layers' cubes from par; dst's parent gets
    src's run files (cfg.npy, tokenizer.json, sched.npy) so the chat harness and the trainer load it."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for f in ("cfg.npy", "tokenizer.json", "sched.npy"):
        if (src.parent / f).exists():
            shutil.copy(src.parent / f, dst.parent / f)
    from .delta import write_like                  # src's .npy headers: an unedited array stays byte-identical
    for l in layers:
        n = f"{l}.C"
        write_like(src / f"{n}.npy", dst / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))  # C order
        write_like(src / f"{n}.e.npy", dst / f"{n}.e.npy", np.ascontiguousarray(par[n + ".e"], dtype=I64))
    return dst


def int_logits(cfg, par, seqs):
    """(The numpy spec, one CPU core: the reference of int_batch's compiled backend.)
    Exact integer logits (Q16 int64, list of (T_i, V)) of token sequences, batched by length."""
    out = [None] * len(seqs)
    by = {}
    for i, s in enumerate(seqs):
        by.setdefault(len(s), []).append(i)
    for T, idx in by.items():
        for j in range(0, len(idx), 16):
            chunk = idx[j:j + 16]
            c = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, len(chunk), T, cfg.CQ, D0=cfg.D0)
            tr = H.Trainer(c, par, yarn=ROPE[0], yarn_t0=ROPE[1])
            tok = np.concatenate([np.asarray(seqs[i], I64) for i in chunk])
            lg = tr.forward(tok, np.zeros(len(tok), I64))["logits"].reshape(len(chunk), T, -1)
            for k, i in enumerate(chunk):
                out[i] = lg[k]
    return out


def int_greedy(cfg, par, prompts, n, stop=()):
    """(The numpy spec: the decoder of tern/intref_hybrid_decode.py.) Greedy continuations (lists of ids, up to n, cut at a stop id) of the prompts on the exact integer model."""
    out = [None] * len(prompts)
    by = {}
    for i, p in enumerate(prompts):
        by.setdefault(len(p), []).append(i)
    for T, idx in by.items():
        for j in range(0, len(idx), 32):
            chunk = idx[j:j + 32]
            gen = HD.generate(HD.Decoder(cfg, par, rows=len(chunk), tmax=T + n, yarn=ROPE[0], yarn_t0=ROPE[1]), [prompts[i] for i in chunk], n)
            for k, i in enumerate(chunk):
                g = list(gen[k])
                for t, tk in enumerate(g):
                    if tk in stop:
                        g = g[:t]
                        break
                out[i] = g
    return out


# ------------------------------------------------------------------ the evaluation's queries, in one batch

def backend():
    """EDIT_INT=numpy: the numpy spec (int_logits / int_greedy, one CPU core); else (compiled, the default) the compiled
    model (examples/edit_eval_hybrid.tern, TERN_DEVICE: auto by default, the GPU). The same integers."""
    b = os.environ.get("EDIT_INT", "compiled")
    if b not in ("numpy", "compiled"):
        raise ValueError(f"EDIT_INT={b}: numpy or compiled")
    return b


def int_batch(cfg, par, rows=(), greedy=()):
    """The exact integer model's answers to a batch of queries:
    rows: (seq, lo, hi) -> the next-token logits (Q16 int64, (hi - lo, V)) at positions lo..hi of seq;
    greedy: (prompt, n, stop ids) -> the greedy continuation (n tokens, cut before the first stop id).
    Returns (list of logit rows, list of continuations)."""
    rows, greedy = list(rows), list(greedy)
    if backend() == "numpy":
        lg = int_logits(cfg, par, [s for s, _, _ in rows]) if rows else []
        out_r = [l[lo:hi] for l, (_, lo, hi) in zip(lg, rows)]
        out_g = [None] * len(greedy)
        by = {}
        for i, (_, n, stop) in enumerate(greedy):
            by.setdefault((n, tuple(stop)), []).append(i)
        for (n, stop), idx in by.items():
            for i, g in zip(idx, int_greedy(cfg, par, [greedy[i][0] for i in idx], n, stop)):
                out_g[i] = g
        return out_r, out_g
    return compiled_batch(cfg, par, rows, greedy)


EVAL_PROG = ROOT / "examples" / "edit_eval_hybrid.tern"
EVAL_DEPS = [EVAL_PROG] + [ROOT / "examples" / f for f in ("hybrid_int_model.tern", "hybrid_int_decode.tern",
                                                         "hybrid_int_kernels.tern", "int_params.tern")]


def eval_binary():
    """The compiled examples/edit_eval_hybrid.tern: EDIT_EVAL_BIN, else build/edit_eval_hybrid (built when missing or
    older than its sources)."""
    b = Path(os.environ.get("EDIT_EVAL_BIN") or ROOT / "build" / "edit_eval_hybrid")
    if not b.exists() or b.stat().st_mtime < max(p.stat().st_mtime for p in EVAL_DEPS if p.exists()):
        from tern.compiler import build
        b.parent.mkdir(parents=True, exist_ok=True)
        tmp = b.with_name(f"{b.name}.{os.getpid()}.tmp")
        build(EVAL_PROG.read_text(), str(tmp), str(EVAL_PROG))
        os.replace(tmp, b)
    return b


def write_params(cfg, par, run):
    """par as the checkpoint run/step_00000 (with run/cfg.npy) the compiled model loads: arrays still the ones load()
    read are links to their files, the rest are written. Returns the checkpoint directory."""
    run = Path(run)
    d = run / "step_00000"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    np.save(run / "cfg.npy", cfg.vec())
    if ROPE[1] > 0:
        np.save(run / "rope.npy", np.array([ROPE[1], ROPE[0]], I64))      # [T0, L], as hybrid_int_train writes it
    elif (run / "rope.npy").exists():
        (run / "rope.npy").unlink()
    names = [(n, np.int16) for n, _, _ in H.mat_names(cfg)] + [(n + ".e", I64) for n, _, _ in H.mat_names(cfg)] + \
        [(n, I64) for n in H.gain_names(cfg)]
    for n, dt in names:
        a = par[n]
        src = _SRC.get(id(a))
        if src is not None and src[0] is a and src[1].exists():
            os.symlink(src[1], d / f"{n}.npy")
        else:
            np.save(d / f"{n}.npy", np.ascontiguousarray(a, dtype=dt))       # C order: tern's loader
    return d


def compiled_batch(cfg, par, rows, greedy, opts=(), cmd=None):
    """int_batch on the compiled model: par written as a checkpoint (write_params), the queries as .npy files, one run
    of examples/edit_eval_hybrid.tern (opts: its key=value options, after EDIT_EVAL_OPTS's, e.g. "tokens=512 rows=16"
    for a smaller batch on the CPU path; cmd: another command than the binary, e.g. the interpreter's)."""
    binary = cmd or [str(eval_binary())]
    opts = tuple(os.environ.get("EDIT_EVAL_OPTS", "").split()) + tuple(opts)
    tmp_root = ROOT / "build" / "edit-eval"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        td = Path(td)
        ck = write_params(cfg, par, td / "run")
        req = td / "req"
        req.mkdir()
        if rows:
            seqs = [np.asarray(s, I64) for s, _, _ in rows]
            offs = np.cumsum([0] + [len(s) for s in seqs])[:-1]
            np.save(req / "score_tok.npy", np.concatenate(seqs))
            np.save(req / "score_meta.npy", np.array([(o, len(s), lo, hi) for o, s, (_, lo, hi) in zip(offs, seqs, rows)],
                                                     I64).reshape(-1, 4))
        if greedy:
            ps = [np.asarray(p, I64) for p, _, _ in greedy]
            offs = np.cumsum([0] + [len(p) for p in ps])[:-1]
            np.save(req / "greedy_tok.npy", np.concatenate(ps))
            np.save(req / "greedy_meta.npy", np.array([(o, len(p), n) for o, p, (_, n, _) in zip(offs, ps, greedy)],
                                                      I64).reshape(-1, 3))
        env = dict(os.environ)
        from tern import target
        env.setdefault("TERN_DEVICE", "auto" if target.METAL else "cpu")    # the GPU where there is one
        r = subprocess.run([*binary, str(ck), str(req), *opts], cwd=ROOT, capture_output=True, text=True, env=env,
                           timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"{binary} failed ({r.returncode}):\n{r.stdout[-2000:]}{r.stderr[-3000:]}")
        compiled_batch.last_log = r.stdout.strip()
        out_r = []
        if rows:
            lg = np.load(req / "score_out.npy").astype(I64)
            k = 0
            for _, lo, hi in rows:
                out_r.append(lg[k:k + hi - lo])
                k += hi - lo
        out_g = []
        if greedy:
            g = np.load(req / "greedy_out.npy")
            for i, (_, n, stop) in enumerate(greedy):
                c = [int(t) for t in g[i, :n]]
                for t, tk in enumerate(c):
                    if tk in stop:
                        c = c[:t]
                        break
                out_g.append(c)
    return out_r, out_g


class IntServer:
    """The compiled model kept loaded (examples/edit_eval_hybrid.tern serve) for many small queries: the checkpoint is
    written and loaded once, then each query sends only the matrices of its par that differ from the ones the server
    holds (edited cubes, or the originals back to undo them; compared by identity, as apply_delta leaves unedited
    arrays as they were). The same integers as int_batch's score jobs; loss: the training forward's per-token losses.
    Matrices only: par's gains must be the ones it started with. One query at a time (a lock); close() ends it.
    opts, cmd: as compiled_batch's."""

    def __init__(self, cfg, par, opts=(), cmd=None):
        self.cfg = cfg
        self.mats = [n for n, _, _ in H.mat_names(cfg)]
        self.held = {n: par[n] for n in self.mats}
        tmp_root = ROOT / "build" / "edit-eval"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.dir = Path(tempfile.mkdtemp(dir=tmp_root))
        ck = write_params(cfg, par, self.dir / "run")
        env = dict(os.environ)
        from tern import target
        env.setdefault("TERN_DEVICE", "auto" if target.METAL else "cpu")
        opts = tuple(os.environ.get("EDIT_EVAL_OPTS", "").split()) + tuple(opts)
        binary = cmd or [str(eval_binary())]
        self.proc = subprocess.Popen([*binary, str(ck), "serve", *opts], cwd=ROOT, env=env, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        self.n = 0
        self.ready = self._line()
        self.last_log = self.ready

    def _line(self):
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError(f"edit_eval_hybrid serve ended (exit {self.proc.wait()})")
        return ln.strip()

    def query(self, par, rows=(), loss=None):
        """rows: (seq, lo, hi) as int_batch's; loss: (tok, tgt) (R, T) int64, T a power of two from 32 to the window.
        Returns (list of logit rows (Q16 int64), per-token losses (R, T) Q16 int64, or None)."""
        rows = list(rows)
        with self.lock:
            self.n += 1
            req = self.dir / f"req{self.n}"
            req.mkdir()
            send = [n for n in self.mats if par[n] is not self.held[n]]
            if send:
                (req / "params").mkdir()
                for n in send:
                    np.save(req / "params" / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
                    np.save(req / "params" / f"{n}.e.npy", np.ascontiguousarray(par[n + ".e"], dtype=I64))
            if rows:
                seqs = [np.asarray(s, I64) for s, _, _ in rows]
                offs = np.cumsum([0] + [len(s) for s in seqs])[:-1]
                np.save(req / "score_tok.npy", np.concatenate(seqs))
                np.save(req / "score_meta.npy", np.array([(o, len(s), lo, hi) for o, s, (_, lo, hi) in
                                                          zip(offs, seqs, rows)], I64).reshape(-1, 4))
            if loss is not None:
                np.save(req / "loss_tok.npy", np.ascontiguousarray(loss[0], dtype=I64))
                np.save(req / "loss_tgt.npy", np.ascontiguousarray(loss[1], dtype=I64))
            self.proc.stdin.write(f"{req}\n")
            self.proc.stdin.flush()
            self.last_log = self._line()
            for n in send:
                self.held[n] = par[n]
            out_r = []
            if rows:
                lg = np.load(req / "score_out.npy").astype(I64)
                k = 0
                for _, lo, hi in rows:
                    out_r.append(lg[k:k + hi - lo])
                    k += hi - lo
            out_l = np.load(req / "loss_out.npy") if loss is not None else None
            shutil.rmtree(req)
            return out_r, out_l

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def tokenizer_path(ckpt):
    for p in (Path(ckpt).parent / "tokenizer.json", Path("data/mix/tokenizer.json")):
        if p.exists():
            return p
    raise FileNotFoundError("tokenizer.json")

