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


def train(source, d, m, k, kind="topk", steps=1000, batch=4096, lr=None, seed=0, scale="ls", aux_coef=1.0 / 32,
          k_aux=0, dead_tokens=10_000_000, log_every=100, log=None, sample=None, quiet=False):
    """Train an SAE on source (Rows or DumpRows) for `steps` batches: (params, cfg, history)."""
    rng = np.random.default_rng(seed)
    if sample is None:
        sample = source.sample(min(65536, 16 * batch), rng) if isinstance(source, DumpRows) else \
            source.x[rng.permutation(len(source))[:65536]]
    norm = math.sqrt(d / float(np.mean(np.sum(sample.astype(np.float64) ** 2, axis=1))))
    xs = sample * norm
    mean = xs.mean(axis=0)
    var = float(np.mean(np.sum((xs - mean) ** 2, axis=1)))
    cfg = SM.Config(d=d, m=m, k=k, kind=kind, scale=scale, k_aux=k_aux, aux_coef=aux_coef, norm=norm)
    P = dict(SM.init_params(cfg, mean, seed))
    lr = lr if lr else 2e-4 / math.sqrt(m / 2 ** 14)
    opt = optim.Adam(learning_rate=lr, eps=6.25e-10)
    opt.init(P)
    vg = mx.value_and_grad(SM.loss_fn)
    S = {"since": mx.zeros((m,), mx.int32), "fvu": mx.zeros(())}   # tokens since each latent last fired; fvu sum
    state = [P, opt.state, S]

    def step_fn(x, use_aux):
        dead = (S["since"] >= dead_tokens).astype(mx.float32)
        (loss, (fvu, mask)), g = vg(P, cfg, x, var, dead, use_aux)
        g = SM.project_grad(P, g)
        P.update(SM.renorm(opt.apply_gradients(g, P)))
        S["since"] = mx.where(mask.sum(axis=0) > 0, 0, mx.minimum(S["since"] + batch, 2 ** 30))
        S["fvu"] = S["fvu"] + fvu
        return loss

    steps_c = {b: mx.compile(lambda x, b=b: step_fn(x, b), inputs=state, outputs=state) for b in (False, True)}
    hist = []
    t0 = time.time()
    it = source.batches(batch, rng)
    n_acc = 0
    use_aux = False
    for step in range(steps):
        x = mx.array(next(it) * norm)
        opt.learning_rate = lr_at(step, steps, lr)
        loss = steps_c[use_aux](x)
        mx.eval(state, loss)
        n_acc += 1
        if step % 20 == 0:                         # AuxK once some latent is dead (checked every 20 steps)
            use_aux = aux_coef > 0 and bool((S["since"] >= dead_tokens).any().item())
        if (step + 1) % log_every == 0 or step + 1 == steps:
            h = dict(step=step + 1, tokens=(step + 1) * batch, fvu=S["fvu"].item() / n_acc, loss=loss.item(),
                     dead=float((S["since"] >= dead_tokens).astype(mx.float32).mean().item()),
                     lr=opt.learning_rate.item(), sec=time.time() - t0)
            S["fvu"] = mx.zeros(())
            n_acc = 0
            hist.append(h)
            if log:
                with open(log, "a") as fh:
                    fh.write(json.dumps(h) + "\n")
            if not quiet:
                print(f"step {h['step']} | fvu {h['fvu']:.4f} | dead {h['dead']:.3f} | lr {h['lr']:.2e} | "
                      f"{h['tokens'] / max(h['sec'], 1e-9):.0f} tok/s", flush=True)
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
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = Path(str(out) + ".log.jsonl")
    log.write_text("")
    print(f"sae {a.kind}: m {a.m} k {a.k}, {steps} steps x {a.batch} rows of {dump.D} ({dump.site} layer "
          f"{dump.layer}, {dump.rows} rows in {dump.n_shards} shards; held out {len(ev)})", flush=True)
    p, cfg, hist = train(DumpRows(dump, shards, a.min_pos, a.mix), dump.D, a.m, a.k, a.kind, steps, a.batch, a.lr,
                         a.seed, a.scale, a.aux_coef, a.k_aux, a.dead_tokens, a.log_every, log)
    extra = dict(acts=str(a.acts), layer=dump.layer, site=dump.site, min_pos=a.min_pos, steps=steps, batch=a.batch,
                 checkpoint=dump.meta.get("checkpoint"))
    SM.save(out, p, cfg, extra)
    met = MT.evaluate(p, cfg, ev)
    met["train_dead"] = hist[-1]["dead"] if hist else None
    Path(str(out) + ".metrics.json").write_text(json.dumps(dict(extra, kind=a.kind, m=a.m, k=a.k, **met), indent=2))
    print(MT.summary(met), flush=True)


if __name__ == "__main__":
    main()
