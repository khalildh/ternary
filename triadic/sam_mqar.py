"""SAM on a triadic memory: fused MQAR with a triadic cube and an MLP readout, numpy (README section 56, docs/sam.md).

Task (mqar.py --fused): N key-value pairs, each one position (key embedding + value embedding), then M queries (key
embedding + a QUERY marker); the model must output each queried key's value. Pairs are new in every sequence:
everything is in context. Embeddings are fixed random vectors; everything after them is learned.

Model, one triadic layer and an MLP readout:

    write   x_s = Wx h_s, y_s = Wy h_s (dk), v_s = Wv h_s (dh):        C = sum_s x_s (x) y_s (x) v_s
    read    qx_t = Wqx h_t, qy_t = Wqy h_t:   r_t = C x1 qx_t x2 qy_t = sum_s (x_s . qx_t)(y_s . qy_t) v_s / N
    readout a = relu(W1 r), logits = Wo a, softmax cross-entropy over the values, at the queries

Credit assignment through the cube needs no weight transport: every gradient of the read is itself a triadic read,
of the memory cube or of an "error cube" E = sum_t qx_t (x) qy_t (x) e_t written by the queries' errors e_t:

    e_qx_t = C x2 qy_t x3 e_t      e_qy_t = C x1 qx_t x3 e_t      (the memory read along its other axes)
    e_x_s  = E x2 y_s x3 v_s       e_y_s  = E x1 x_s x3 v_s       e_v_s = E x1 x_s x2 y_s

(computed below with the equivalent (M x N) similarity matrices). The projections then learn locally: drive =
error (x) input. The only weight transport left is the readout's (Wo^T, W1^T, to get e_t from the logits' error),
and that is what the rules differ in:

    bp    Wo^T, W1^T (backprop, the ReLU gate)
    fa    fixed random feedback matrices (the gate on)
    kp    feedback matrices learned by the forward weights' rule (Kolen-Pollack)
    sam   the Self-Assembling Motif (docs/sam.md): a downstream stream Ab_2 = logits' error, Ab_1 = Wb_1 Ab_2,
          Ab_0 = Wb_0 Ab_1, and cross-connections V_l (up -> down) / Vb_l (down -> up) learned by SAM's rules; the
          error delivered to r is e = Ab_0 U^T with U the third Vb, paired with V_0 like every splice

Adam on every matrix (the drives as minus gradients), with decoupled weight decay wd (AdamW): Kolen-Pollack's feedback
and SAM's V / Vb pairs get identical Adam updates (Adam is elementwise), so the decay alone closes their
mismatch, as in the paper's Lemma 1. xscale: the rate of SAM's circuit (Wb, V, Vb, U) relative to the
forward weights'.

    uv run python -m triadic.sam_mqar --rules bp,fa,kp,sam --pairs 16,32,64 --steps 3000 [--seeds 0,1,2]
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "triadic"
RULES = ("bp", "fa", "kp", "sam")


class Model:
    def __init__(self, rule, seed, D=64, dk=16, dh=32, hidden=64, keys=64, values=64, lr=3e-3, xscale=1.0, wd=0.0):
        assert rule in RULES
        rng = np.random.default_rng(seed)
        self.rule, self.lr, self.xscale, self.values, self.wd = rule, lr, xscale, values, wd
        g = lambda *s: rng.normal(0.0, 1.0 / np.sqrt(s[-1]), s)
        self.Ek, self.Ev, self.Q = rng.normal(0, 1, (keys, D)), rng.normal(0, 1, (values, D)), rng.normal(0, 1, D)
        self.P = {"Wx": g(dk, D), "Wy": g(dk, D), "Wv": g(dh, D), "Wqx": g(dk, D), "Wqy": g(dk, D),
                  "W1": g(hidden, dh), "Wo": g(values, hidden)}
        if rule in ("fa", "kp"):                      # feedback matrices in place of W1^T, Wo^T
            self.P["B1"], self.P["Bo"] = g(dh, hidden), g(hidden, values)
        if rule == "sam":                             # downstream widths equal the upstream ones
            self.P.update(Wb1=g(hidden, values), Wb0=g(dh, hidden), V0=g(dh, dh), V1=g(hidden, hidden),
                          Vb0=g(hidden, hidden), U=g(dh, dh))
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def batch(self, rng, B, N, M, keys=None, values=None):
        """keys / values: the token ids to draw from (all by default)."""
        keys = np.arange(self.Ek.shape[0]) if keys is None else keys
        values = np.arange(self.values) if values is None else values
        k = np.stack([keys[rng.permutation(len(keys))[:N]] for _ in range(B)])
        v = values[rng.integers(0, len(values), (B, N))]
        qi = np.stack([rng.permutation(N)[:M] for _ in range(B)])
        hp = self.Ek[k] + self.Ev[v]                                        # B, N, D
        hq = self.Ek[np.take_along_axis(k, qi, 1)] + self.Q                 # B, M, D
        return hp, hq, np.take_along_axis(v, qi, 1)

    def forward(self, hp, hq):
        P = self.P
        N = hp.shape[1]
        f = dict(X=hp @ P["Wx"].T, Y=hp @ P["Wy"].T, V=hp @ P["Wv"].T, QX=hq @ P["Wqx"].T, QY=hq @ P["Wqy"].T)
        f["GX"] = f["QX"] @ f["X"].transpose(0, 2, 1)                       # B, M, N: x_s . qx_t
        f["GY"] = f["QY"] @ f["Y"].transpose(0, 2, 1)
        f["S"] = f["GX"] * f["GY"] / N
        f["r"] = f["S"] @ f["V"]                                            # B, M, dh: the cube read
        f["h1"] = f["r"] @ P["W1"].T
        f["a1"] = np.maximum(f["h1"], 0.0)
        f["z"] = f["a1"] @ P["Wo"].T
        return f

    def drives(self, hp, hq, y):
        """minus the gradient (bp) or the rule's local drive for every plastic matrix; also loss and accuracy."""
        P, f = self.P, self.forward(hp, hq)
        B, M = y.shape
        N = hp.shape[1]
        z = f["z"] - f["z"].max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        onehot = np.eye(self.values)[y]
        loss = float(-np.log(np.take_along_axis(p, y[..., None], -1) + 1e-12).mean())
        acc = float((f["z"].argmax(-1) == y).mean())
        e_out = (onehot - p) / (B * M)                                      # -dL/dz
        gate = (f["h1"] > 0).astype(float)
        out = lambda a, b: np.einsum("bti,btj->ij", a, b)                   # sum over batch and positions
        d = {"Wo": out(e_out, f["a1"])}
        if self.rule == "bp":
            e_a1 = gate * (e_out @ P["Wo"])
            e_r = e_a1 @ P["W1"]
        elif self.rule in ("fa", "kp"):
            e_a1 = gate * (e_out @ P["Bo"].T)
            e_r = e_a1 @ P["B1"].T
        else:                                                               # SAM, D_d = I downstream
            ab1 = e_out @ P["Wb1"].T
            ab0 = ab1 @ P["Wb0"].T
            e_a1 = gate * (ab1 @ P["Vb0"].T)
            e_r = ab0 @ P["U"].T
            d["Wb1"] = out(f["a1"] @ P["V1"].T, e_out)
            d["Wb0"] = out(f["r"] @ P["V0"].T, ab1)
            d["V1"] = out(ab1, f["a1"])
            d["V0"] = out(ab0, f["r"])
            d["Vb0"] = out(f["a1"], ab1)
            d["U"] = out(f["r"], ab0)
        d["W1"] = out(e_a1, f["r"])
        self.e_r = e_r
        if self.rule == "kp":                                               # Kolen-Pollack: W's drive, transposed
            d["Bo"], d["B1"] = d["Wo"].T, d["W1"].T
        # through the cube: reverse reads, no weights
        eS = e_r @ f["V"].transpose(0, 2, 1) / N                            # B, M, N
        eV = f["S"].transpose(0, 2, 1) @ e_r                                # B, N, dh
        eGX, eGY = eS * f["GY"], eS * f["GX"]
        eQX, eQY = eGX @ f["X"], eGY @ f["Y"]
        eX, eY = eGX.transpose(0, 2, 1) @ f["QX"], eGY.transpose(0, 2, 1) @ f["QY"]
        d.update(Wx=out(eX, hp), Wy=out(eY, hp), Wv=out(eV, hp), Wqx=out(eQX, hq), Wqy=out(eQY, hq))
        return d, loss, acc

    def step(self, hp, hq, y):
        d, loss, acc = self.drives(hp, hq, y)
        self.t += 1
        for k, D in d.items():
            lr = self.lr * (self.xscale if k[0] in "VU" or k.startswith("Wb") else 1.0)
            g = -D
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh, vh = self.m[k] / (1 - 0.9 ** self.t), self.v[k] / (1 - 0.999 ** self.t)
            self.P[k] = self.P[k] * (1 - lr * self.wd) - lr * mh / (np.sqrt(vh) + 1e-8)
        return loss, acc


def run(job):
    """train at `pairs`; recall on fresh sequences at `pairs`, then the generalization tests: at every length in
    gen["pairs"], and (gen["holdout"] = h > 0: the last h keys and the last h values never appear in training) on
    sequences of the held-out tokens only; gen["holdout_values"] False: the keys only (the readout classifies the
    value ids, so a value it never saw as a target can't be predicted at all: holding out values tests the readout's
    vocabulary, not the memory)."""
    rule, pairs, seed, steps, kw = job[:5]
    gen = job[5] if len(job) > 5 else {}
    m = Model(rule, seed, **kw)
    rng = np.random.default_rng(1000 + seed)
    h = gen.get("holdout", 0)
    K, Vn = m.Ek.shape[0], m.values
    hv_n = h if gen.get("holdout_values", False) else 0
    tk, tv = np.arange(K - h), np.arange(Vn - hv_n)
    t0, curve = time.perf_counter(), []
    with np.errstate(all="ignore"):
        for s in range(steps):
            loss, acc = m.step(*m.batch(rng, 32, pairs, 16, tk, tv))
            if s % 250 == 249:
                curve.append((s + 1, loss, acc))
        test = np.random.default_rng(99)
        accs = [m.drives(*m.batch(test, 64, pairs, 16, tk, tv))[2] for _ in range(8)]
        out = {}
        for n in gen.get("pairs", []):
            out[f"recall_{n}"] = float(np.mean([m.drives(*m.batch(test, 64, n, 16, tk, tv))[2] for _ in range(8)]))
        if h:
            hk, hv = np.arange(K - h, K), (np.arange(Vn - hv_n, Vn) if hv_n else tv)
            out["recall_heldout"] = float(np.mean([m.drives(*m.batch(test, 64, pairs, 16, hk, hv))[2]
                                                   for _ in range(8)]))
        b = m.batch(test, 64, pairs, 16)                    # the error this rule delivers to the cube's read
        m.drives(*b)                                        # against backprop's, on one batch
        e_rule = m.e_r
        rule, m.rule = m.rule, "bp"
        m.drives(*b)
        m.rule = rule
        cos = float((e_rule * m.e_r).sum() / (np.linalg.norm(e_rule) * np.linalg.norm(m.e_r) + 1e-30))
    return dict(rule=rule, pairs=pairs, seed=seed, kw=kw, gen=gen, recall=float(np.mean(accs)), cos_r=cos,
                curve=curve, secs=time.perf_counter() - t0, **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", default="bp,fa,kp,sam")
    ap.add_argument("--pairs", default="16,32,64")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--xscale", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="sam_mqar")
    ap.add_argument("--test-pairs", default="", help="generalization: recall at these lengths too, e.g. 32,64")
    ap.add_argument("--holdout", type=int, default=0, help="generalization: keys never seen in training")
    ap.add_argument("--holdout-values", action="store_true", help="hold out as many values too (the readout can't)")
    a = ap.parse_args()
    kw = dict(lr=a.lr, xscale=a.xscale, wd=a.wd)
    gen = dict(pairs=[int(n) for n in a.test_pairs.split(",") if n], holdout=a.holdout, holdout_values=a.holdout_values)
    jobs = [(r, int(n), int(s), a.steps, kw, gen) for r in a.rules.split(",") for n in a.pairs.split(",")
            for s in a.seeds.split(",")]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run, jobs):
            print(f"{r['rule']:4s} pairs {r['pairs']:3d} seed {r['seed']}: recall {r['recall']:.3f} cos {r['cos_r']:.2f} "
                  + " ".join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith("recall_")) + f" ({r['secs']:.0f} s)",
                  flush=True)
            rows.append(r)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{a.tag}.json").write_text(json.dumps(rows, indent=1))
    print(f"\nrecall at the queries (chance {1 / 64:.3f}), mean over seeds, lr {a.lr}, xscale {a.xscale}, wd {a.wd}\n")
    pairs = sorted({r["pairs"] for r in rows})
    print("| rule | " + " | ".join(f"{n} pairs" for n in pairs) + " |")
    print("|---|" + "---:|" * len(pairs))
    extra = [k for k in rows[0] if k.startswith("recall_")]
    if extra:
        print("\ngeneralization (trained at --pairs): " + ", ".join(extra))
        for rule in dict.fromkeys(r["rule"] for r in rows):
            sel = [r for r in rows if r["rule"] == rule]
            print(f"| {rule} | " + " | ".join(f"{np.mean([r[k] for r in sel]):.3f} ± {np.std([r[k] for r in sel], ddof=1) if len(sel) > 1 else 0:.3f}"
                                         for k in extra) + " |")
        print()
    for rule in dict.fromkeys(r["rule"] for r in rows):
        cells = []
        for n in pairs:
            v = [r["recall"] for r in rows if r["rule"] == rule and r["pairs"] == n]
            cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}")
        print(f"| {rule} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
