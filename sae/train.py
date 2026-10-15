"""Train a sparse autoencoder (sae/model.py: topk, trit, trit2) on an activation dump (sae/acts.py), or on any rows.

    uv run python -m sae.train --acts runs/acts/mix-l6 --kind trit --m 16384 --k 32 --tokens 50000000 \\
        --out runs/sae/l6-trit-k32.npz

Writes OUT (the parameters and config: sae/model.py load), OUT.log.jsonl (a line every --log-every steps) and
OUT.metrics.json (sae/metrics.py on the held-out rows: FVU, L0, dead latents, code overlaps). Held out: --eval-acts
DIR (e.g. a dump of valid.bin), else the dump's last shard (or the last 5% of the rows of a one-shard dump).
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from . import metrics as MT
from . import model as SM
from .acts import Dump


class Rows:
    """Rows in memory (n, d) float32 with optional token ids, offsets and positions."""

    def __init__(self, x, tok=None, off=None, pos=None):
        self.x = np.asarray(x, np.float32)
        n = len(self.x)
        self.tok = np.zeros(n, np.int32) if tok is None else np.asarray(tok)
        self.off = np.arange(n, dtype=np.int64) if off is None else np.asarray(off)
        self.pos = np.zeros(n, np.int32) if pos is None else np.asarray(pos)

    def __len__(self):
        return len(self.x)

    def subset(self, sel):
        return Rows(self.x[sel], self.tok[sel], self.off[sel], self.pos[sel])

    def batches(self, batch, rng):
        if len(self.x) < batch:
            raise ValueError(f"{len(self.x)} rows, batch {batch}")
        while True:
            o = rng.permutation(len(self.x))
            for a in range(0, len(o) - batch + 1, batch):
                yield self.x[o[a:a + batch]]


class DumpRows:
    """The shards of a dump as a stream of shuffled batches: `mix` shards at a time in memory (real values), rows
    with position >= min_pos."""

    def __init__(self, dump, shards, min_pos=0, mix=2):
        self.dump, self.shards, self.min_pos, self.mix = dump, list(shards), min_pos, mix

    def load(self, i):
        keep = self.dump.pos(i) >= self.min_pos
        return Rows(self.dump.real(i)[keep], self.dump.tok(i)[keep], self.dump.off(i)[keep], self.dump.pos(i)[keep])

    def batches(self, batch, rng):
        while True:
            order = rng.permutation(self.shards)
            done = 0
            for a in range(0, len(order), self.mix):
                x = np.concatenate([self.load(i).x for i in order[a:a + self.mix]])
                o = rng.permutation(len(x))
                for b in range(0, len(o) - batch + 1, batch):
                    done += 1
                    yield x[o[b:b + batch]]
            if done == 0:
                raise ValueError(f"no batch of {batch} rows in {self.mix} shards: use a smaller --batch or larger --mix")

    def sample(self, n, rng):
        """About n rows from random shards (for the input normalization and the initial b_dec)."""
        out, got = [], 0
        for i in rng.permutation(self.shards):
            r = self.load(i).x
            out.append(r[rng.permutation(len(r))[:n - got]])
            got += len(out[-1])
            if got >= n:
                break
        return np.concatenate(out)


def lr_at(step, steps, lr, warmup=0.01, decay=0.2):
    """Linear warmup over the first 1% of the steps, constant, linear decay to 0 over the last 20%."""
    w = max(1, int(warmup * steps))
    if step < w:
        return lr * (step + 1) / w
    d = int(decay * steps)
    if d > 0 and step >= steps - d:
        return lr * (steps - step) / d
    return lr


def anneal_at(step, steps, anneal):
    """trit: alpha (the forward's weight on the levels vs the signed magnitudes) at a step: 0 -> 1 linearly over the
    first `anneal` fraction of the steps, then 1; None without annealing."""
    if anneal <= 0:
        return None
    return min(1.0, step / max(1.0, anneal * steps))


def resample(P, opt, S, cfg, x, dead, rng):
    """Re-initialize the dead latents (Bricken et al. 2023): each a residual x - x_hat of the batch (rows drawn with
    probability proportional to the squared error), as decoder row and encoder column (scaled to the alive latents'
    mean encoder norm), b_enc 0, their Adam moments zeroed, their rms (pre_norm) from the batch. Returns the count."""
    di = np.nonzero(np.array(dead))[0]
    if len(di) == 0:
        return 0
    f = SM.forward(P, cfg, x)
    e = np.array(x - f["x_hat"], np.float64)
    w = (e * e).sum(axis=1)
    rows = rng.choice(len(e), size=len(di), p=w / w.sum())
    D = e[rows]
    D = (D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    We = np.array(P["W_enc"])
    alive = np.ones(cfg.m, bool)
    alive[di] = False
    nrm = float(np.linalg.norm(We[:, alive], axis=0).mean()) if alive.any() else 1.0
    Wd = np.array(P["W_dec"])
    Wd[di] = D
    We[:, di] = D.T * nrm
    be = np.array(P["b_enc"])
    be[di] = 0.0
    P["W_dec"], P["W_enc"], P["b_enc"] = mx.array(Wd), mx.array(We), mx.array(be)
    if "rms" in P:
        raw = np.array((x - P["b_dec"]) @ P["W_enc"][:, mx.array(di)])
        r = np.array(P["rms"])
        r[di] = np.sqrt((raw.astype(np.float64) ** 2).mean(axis=0)).astype(np.float32)
        P["rms"] = mx.array(r)
    if "log_g" in P:
        lg = np.array(P["log_g"])
        lg[di] = float(np.median(lg[alive])) if alive.any() else 0.0
        P["log_g"] = mx.array(lg)
    dm = mx.array(~alive)
    for name, axis in (("W_dec", 0), ("W_enc", 1), ("b_enc", 0), ("log_g", 0)):
        if name not in opt.state:
            continue
        sel = dm[:, None] if (axis == 0 and opt.state[name]["m"].ndim == 2) else (dm[None, :] if axis == 1 else dm)
        for mom in ("m", "v"):
            opt.state[name][mom] = mx.where(sel, 0.0, opt.state[name][mom])
    S["since"] = mx.where(dm, 0, S["since"])
    return len(di)


def split_unrelated(P, opt, S, cfg, rows, dead, r_max=0.8, seed=0):
    """Split the two-sided latents whose polarities are unrelated features (sae/interp.py coherence on raw `rows`,
    signals co and res: no labels) into one-sided latents: the latent keeps its majority side (flipped so that it is
    the + side), and its minor side moves to a spare latent (dead, or among the least used on the rows) as a second
    one-sided latent with the opposite direction; without a spare the minor side is dropped. Returns (split, moved)."""
    from . import interp as IP
    p = {k: v for k, v in P.items()}
    n = len(rows)
    es = IP.EvalSet.from_arrays(rows, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool), ["x"])
    codes = IP.Codes(p, cfg, rows)
    c = IP.coherence(es, codes, p, cfg, signals=("co", "res"), n_eval=100, max_pairs=cfg.m, r_min=r_max, seed=seed)
    if "r" not in c:
        return 0, 0
    bad = c["pairs"][~c["coherent"], 0] // 2
    bad = bad[np.argsort(c["r"][~c["coherent"]])]                  # least related first
    if len(bad) == 0:
        return 0, 0
    cnt = np.bincount(codes.lat, minlength=cfg.m)
    os_ = np.array(P["one_sided"])
    spare_ok = (np.array(dead) > 0) | (cnt < 0.05 * np.median(cnt[cnt > 0]))
    spare_ok[bad] = False
    spare = np.nonzero(spare_ok)[0]
    spare = spare[np.argsort(cnt[spare])][:len(bad)]
    pos, neg = codes.count[0::2], codes.count[1::2]
    Wd, We, be = np.array(P["W_dec"]), np.array(P["W_enc"]), np.array(P["b_enc"])
    extra = {k: np.array(P[k]) for k in ("rms", "log_g") if k in P}
    flip = bad[neg[bad] > pos[bad]]
    Wd[flip] *= -1
    We[:, flip] *= -1
    be[flip] *= -1
    os_[bad] = 1
    src, dst = bad[:len(spare)], spare
    Wd[dst], We[:, dst], be[dst] = -Wd[src], -We[:, src], -be[src]
    for k, v in extra.items():
        v[dst] = v[src]
    os_[dst] = 1
    P["W_dec"], P["W_enc"], P["b_enc"], P["one_sided"] = mx.array(Wd), mx.array(We), mx.array(be), mx.array(os_)
    for k, v in extra.items():
        P[k] = mx.array(v)
    sgn = np.ones(cfg.m, np.float32)
    sgn[flip] = -1
    reset = np.zeros(cfg.m, bool)
    reset[dst] = True
    sg, rs = mx.array(sgn), mx.array(reset)
    for name, axis in (("W_dec", 0), ("W_enc", 1), ("b_enc", 0)):
        if name not in opt.state:
            continue
        st = opt.state[name]
        shp = (lambda a: a[:, None]) if (axis == 0 and st["m"].ndim == 2) else ((lambda a: a[None, :]) if axis == 1 else (lambda a: a))
        st["m"] = mx.where(shp(rs), 0.0, st["m"] * shp(sg))
        st["v"] = mx.where(shp(rs), 0.0, st["v"])
    S["since"] = mx.where(rs, 0, S["since"])
    return int(len(bad)), int(len(dst))


def train(source, d, m, k, kind="topk", steps=1000, batch=4096, lr=None, seed=0, scale="ls", aux_coef=1.0 / 32,
          k_aux=0, dead_tokens=10_000_000, log_every=100, log=None, sample=None, quiet=False, select="token",
          gain=False, pre_norm=False, matryoshka=(), anneal=0.0, b_dec="mean", resample_every=0, split_at=(),
          split_r=0.8, pair_init=False):
    """Train an SAE on source (Rows or DumpRows) for `steps` batches: (params, cfg, history). Options: sae/model.py
    Config (select, gain, pre_norm, matryoshka); anneal: trit codes from signed magnitudes to the levels over that
    fraction of the steps; b_dec: "mean" or "median" (geometric) init; resample_every: re-initialize the dead
    latents every that many steps (0: never; not in the last 20% of the steps); split_at (trit / trit2): at these
    fractions of the steps split the latents whose polarities are unrelated (relatedness < split_r) into one-sided
    latents (split_unrelated); pair_init (topk / binary): latents m/2.. start as the negations of latents ..m/2 (the
    untied counterpart of a ternary code: do the antipodal pairs survive?)."""
    rng = np.random.default_rng(seed)
    if sample is None:
        sample = source.sample(min(65536, 16 * batch), rng) if isinstance(source, DumpRows) else \
            source.x[rng.permutation(len(source))[:65536]]
    norm = math.sqrt(d / float(np.mean(np.sum(sample.astype(np.float64) ** 2, axis=1))))
    xs = sample * norm
    mean = xs.mean(axis=0)
    var = float(np.mean(np.sum((xs - mean) ** 2, axis=1)))
    cfg = SM.Config(d=d, m=m, k=k, kind=kind, scale=scale, k_aux=k_aux, aux_coef=aux_coef, norm=norm, select=select,
                    gain=gain, pre_norm=pre_norm, matryoshka=tuple(matryoshka))
    P = dict(SM.init_params(cfg, SM.geometric_median(xs).astype(np.float32) if b_dec == "median" else mean, seed))
    if pair_init:
        assert not cfg.signed, "pair_init is for the one-sided kinds"
        W = np.array(P["W_dec"])
        h = m // 2
        W[h:2 * h] = -W[:h]
        P["W_dec"], P["W_enc"] = mx.array(W), mx.array(W.T.copy())
    if split_at:
        assert cfg.signed, "split_at is for trit / trit2"
        SM.ensure_one_sided(P, cfg)
    if "rms" in P:                                 # the initial per-latent RMS pre-activation
        x0 = mx.array(xs[:min(len(xs), 4096)].astype(np.float32))
        P["rms"] = mx.sqrt((((x0 - P["b_dec"]) @ P["W_enc"] + P["b_enc"]) ** 2).mean(axis=0))
    lr = lr if lr else 2e-4 / math.sqrt(m / 2 ** 14)
    opt = optim.Adam(learning_rate=lr, eps=6.25e-10)
    opt.init(P)
    vg = mx.value_and_grad(SM.loss_fn)
    S = {"since": mx.zeros((m,), mx.int32), "fvu": mx.zeros(())}   # tokens since each latent last fired; fvu sum
    state = [P, opt.state, S]

    def step_fn(x, use_aux, alpha):
        dead = (S["since"] >= dead_tokens).astype(mx.float32)
        (loss, (fvu, mask, cut, ms)), g = vg(P, cfg, x, var, dead, use_aux, alpha)
        g = SM.project_grad(P, g)
        P.update(SM.renorm(opt.apply_gradients(g, P)))
        if "theta" in P:                           # BatchTopK's inference threshold: an EMA of the batch cut
            P["theta"] = mx.where(P["theta"] == 0, cut, 0.99 * P["theta"] + 0.01 * cut)
        if "rms" in P:
            P["rms"] = mx.sqrt(0.99 * P["rms"] ** 2 + 0.01 * ms)
        S["since"] = mx.where(mask.sum(axis=0) > 0, 0, mx.minimum(S["since"] + batch, 2 ** 30))
        S["fvu"] = S["fvu"] + fvu
        return loss

    annealed = anneal > 0 and kind != "topk"
    steps_c = {b: mx.compile(lambda x, al, b=b: step_fn(x, b, al if annealed else None), inputs=state,
                             outputs=state) for b in (False, True)}
    hist = []
    t0 = time.time()
    it = source.batches(batch, rng)
    n_acc = 0
    use_aux = False
    resampled = 0
    split_steps = {int(f * steps) for f in split_at}
    splits = []
    for step in range(steps):
        x = mx.array(next(it) * norm)
        opt.learning_rate = lr_at(step, steps, lr)
        al = anneal_at(step, steps, anneal) if annealed else 1.0
        loss = steps_c[use_aux](x, mx.array(al, mx.float32))
        mx.eval(state, loss)
        n_acc += 1
        if resample_every and (step + 1) % resample_every == 0 and step < 0.8 * steps:
            resampled += resample(P, opt, S, cfg, x, S["since"] >= dead_tokens, rng)
        if step in split_steps:
            rows = source.sample(262144, rng) if isinstance(source, DumpRows) else \
                source.x[rng.permutation(len(source))[:262144]]
            sp = split_unrelated(P, opt, S, cfg, rows, S["since"] >= dead_tokens, split_r, seed + step)
            splits.append(dict(step=step, split=sp[0], moved=sp[1]))
            if not quiet:
                print(f"step {step}: split {sp[0]} latents with unrelated polarities ({sp[1]} minor sides moved)",
                      flush=True)
        if step % 20 == 0:                         # AuxK once some latent is dead (checked every 20 steps)
            use_aux = aux_coef > 0 and bool((S["since"] >= dead_tokens).any().item())
        if (step + 1) % log_every == 0 or step + 1 == steps:
            h = dict(step=step + 1, tokens=(step + 1) * batch, fvu=S["fvu"].item() / n_acc, loss=loss.item(),
                     dead=float((S["since"] >= dead_tokens).astype(mx.float32).mean().item()),
                     lr=opt.learning_rate.item(), sec=time.time() - t0)
            if annealed:
                h["alpha"] = al
            if resample_every:
                h["resampled"] = resampled
            if splits:
                h["splits"] = splits
            S["fvu"] = mx.zeros(())
            n_acc = 0
            hist.append(h)
            if log:
                with open(log, "a") as fh:
                    fh.write(json.dumps(h) + "\n")
            if not quiet:
                print(f"step {h['step']} | fvu {h['fvu']:.4f} | dead {h['dead']:.3f} | lr {h['lr']:.2e} | "
                      f"{h['tokens'] / max(h['sec'], 1e-9):.0f} tok/s" +
                      (f" | alpha {al:.2f}" if annealed else "") +
                      (f" | resampled {resampled}" if resample_every else ""), flush=True)
    return dict(P), cfg, hist


def split_dump(dump, eval_dump, min_pos):
    """(training shards, held-out Rows)."""
    shards = list(range(dump.n_shards))
    if eval_dump is not None:
        ev = DumpRows(eval_dump, range(eval_dump.n_shards), min_pos)
        rows = [ev.load(i) for i in ev.shards]
        return shards, Rows(np.concatenate([r.x for r in rows]), np.concatenate([r.tok for r in rows]),
                            np.concatenate([r.off for r in rows]), np.concatenate([r.pos for r in rows]))
    if len(shards) > 1:
        return shards[:-1], DumpRows(dump, [], min_pos).load(shards[-1])
    r = DumpRows(dump, [], min_pos).load(0)
    n = max(1, len(r) // 20)
    return shards, r.subset(np.arange(len(r) - n, len(r)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", required=True, help="an activation dump (examples/hybrid_int_train.tern acts)")
    ap.add_argument("--eval-acts", help="held-out rows (default: the dump's last shard)")
    ap.add_argument("--kind", choices=SM.KINDS, default="topk")
    ap.add_argument("--m", type=int, default=16384, help="dictionary size")
    ap.add_argument("--k", type=int, default=32, help="nonzeros per code")
    ap.add_argument("--tokens", type=int, default=0, help="training tokens (steps = tokens / batch)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.0, help="default 2e-4 / sqrt(m / 2^14) (Gao et al.)")
    ap.add_argument("--scale", choices=("ls", "learned"), default="ls", help="trit: the per-token scale")
    ap.add_argument("--aux-coef", type=float, default=1.0 / 32)
    ap.add_argument("--k-aux", type=int, default=0, help="default d / 2")
    ap.add_argument("--dead-tokens", type=int, default=10_000_000, help="dead: no activation in this many tokens")
    ap.add_argument("--select", choices=("token", "batch"), default="token",
                    help="the k largest per row, or BatchTopK (the B k largest per batch; inference: a threshold)")
    ap.add_argument("--gain", action="store_true", help="trit: a learned per-latent gain")
    ap.add_argument("--pre-norm", action="store_true", help="trit: select on |pre| / the latent's running RMS")
    ap.add_argument("--matryoshka", default="", help="nested prefix sizes, e.g. 1024,4096 (a loss per prefix)")
    ap.add_argument("--anneal", type=float, default=0.0,
                    help="trit: signed magnitudes annealed to the levels over this fraction of the steps")
    ap.add_argument("--b-dec", choices=("mean", "median"), default="mean", help="b_dec init (geometric median)")
    ap.add_argument("--resample-every", type=int, default=0, help="re-initialize dead latents every N steps")
    ap.add_argument("--split-at", default="", help="trit: fractions of the steps at which to split latents with "
                    "unrelated polarities into one-sided latents, e.g. 0.3,0.6")
    ap.add_argument("--split-r", type=float, default=0.8, help="split below this relatedness (sae/interp.py)")
    ap.add_argument("--pair-init", action="store_true", help="topk / binary: latents m/2.. start as -(latents ..m/2)")
    ap.add_argument("--min-pos", type=int, default=0, help="train and evaluate on positions >= this")
    ap.add_argument("--mix", type=int, default=2, help="shards shuffled together")
    ap.add_argument("--eval-rows", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    dump = Dump(a.acts)
    shards, ev = split_dump(dump, Dump(a.eval_acts) if a.eval_acts else None, a.min_pos)
    ev = ev.subset(np.arange(min(len(ev), a.eval_rows)))
    steps = a.tokens // a.batch if a.tokens else a.steps
    mat = tuple(int(v) for v in a.matryoshka.split(",") if v)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = Path(str(out) + ".log.jsonl")
    log.write_text("")
    print(f"sae {a.kind}: m {a.m} k {a.k}, {steps} steps x {a.batch} rows of {dump.D} ({dump.site} layer "
          f"{dump.layer}, {dump.rows} rows in {dump.n_shards} shards; held out {len(ev)})", flush=True)
    p, cfg, hist = train(DumpRows(dump, shards, a.min_pos, a.mix), dump.D, a.m, a.k, a.kind, steps, a.batch, a.lr,
                         a.seed, a.scale, a.aux_coef, a.k_aux, a.dead_tokens, a.log_every, log, select=a.select,
                         gain=a.gain, pre_norm=a.pre_norm, matryoshka=mat, anneal=a.anneal, b_dec=a.b_dec,
                         resample_every=a.resample_every, split_at=tuple(float(v) for v in a.split_at.split(",") if v),
                         split_r=a.split_r, pair_init=a.pair_init)
    extra = dict(acts=str(a.acts), layer=dump.layer, site=dump.site, min_pos=a.min_pos, steps=steps, batch=a.batch,
                 checkpoint=dump.meta.get("checkpoint"), anneal=a.anneal, b_dec_init=a.b_dec,
                 resample_every=a.resample_every, dead_tokens=a.dead_tokens, split_at=a.split_at, split_r=a.split_r,
                 pair_init=a.pair_init, splits=[h["splits"] for h in hist if "splits" in h][-1:])
    SM.save(out, p, cfg, extra)
    met = MT.evaluate(p, cfg, ev)
    met["train_dead"] = hist[-1]["dead"] if hist else None
    Path(str(out) + ".metrics.json").write_text(json.dumps(dict(extra, kind=a.kind, m=a.m, k=a.k, **met), indent=2))
    print(MT.summary(met), flush=True)


if __name__ == "__main__":
    main()
