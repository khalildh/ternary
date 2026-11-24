"""Explicit stateful forward learning: a SYNTHETIC proof-of-concept (Python/NumPy simulation).

An immutable "program" (theta: fixed key codes, fixed encoder, hyperparameters) defines
    step(theta, state, x, y) -> (logits, new_state)
where `state` holds the mutable SLOW weights. The update arithmetic is hand-written
(exact softmax-cross-entropy gradients); no autograd, no optimizer library.
This is NOT a ternary model, NOT a compiled gradient circuit, and NOT the browser repo.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import hashlib, json, time
import numpy as np

# ---------------------------------------------------------------- fixed machinery
def make_theta(seed, n_keys=310, d_in=64, hidden=256, n_values=32):
    rng = np.random.default_rng(seed)
    theta = {
        "codes": rng.choice([-1.0, 1.0], size=(n_keys, d_in)),          # entity key codes
        "enc": rng.normal(0, 1 / np.sqrt(d_in), size=(hidden, d_in)),   # fixed encoder
        "feat_scale": np.array(1.0 / np.sqrt(hidden / 2.0)),
        "n_values": np.array(n_values),
    }
    for a in theta.values():
        a.setflags(write=False)
    return theta

def theta_hash(theta):
    h = hashlib.sha256()
    for k in sorted(theta):
        h.update(k.encode()); h.update(np.ascontiguousarray(theta[k]).tobytes())
    return h.hexdigest()

def state_hash(state):
    return theta_hash(state)

# ---------------------------------------------------------------- synthetic facts
def make_facts(seed, n_keys=310, n_values=32, n_old=200, n_new=50):
    """SYNTHETIC dictionary: 'entity_i has_attribute value_j'. Values are arbitrary
    (uniform random), so held-out keys are NOT predictable: they test recall vs chance."""
    rng = np.random.default_rng(seed + 1000)
    table = rng.integers(0, n_values, size=n_keys)            # authoritative table
    perm = rng.permutation(n_keys)
    split = {"old": np.sort(perm[:n_old]), "new": np.sort(perm[n_old:n_old + n_new]),
             "heldout": np.sort(perm[n_old + n_new:])}
    return table, split

# ---------------------------------------------------------------- models (pure functions)
def init_state(kind, theta):
    V, H = int(theta["n_values"]), theta["enc"].shape[0]
    if kind == "readout":
        return {"W2": np.zeros((V, H)), "b2": np.zeros(V)}
    if kind == "mlp":  # identical function at init: W1 starts as a copy of the fixed encoder
        return {"W1": np.array(theta["enc"], copy=True), "b1": np.zeros(H),
                "W2": np.zeros((V, H)), "b2": np.zeros(V)}
    raise ValueError(kind)

def _hidden(kind, theta, state, X):
    W1 = theta["enc"] if kind == "readout" else state["W1"]
    b1 = 0.0 if kind == "readout" else state["b1"]
    z = X @ W1.T + b1
    return z, np.maximum(z, 0.0) * theta["feat_scale"]

def forward(kind, theta, state, X):
    z, h = _hidden(kind, theta, state, X)
    return h @ state["W2"].T + state["b2"], (z, h)

def softmax(L):
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)

def loss_and_grads(kind, theta, state, X, y):
    """Mean cross-entropy and its EXACT gradient, computed by hand."""
    logits, (z, h) = forward(kind, theta, state, X)
    P = softmax(logits)
    B = X.shape[0]
    loss = float(-np.log(P[np.arange(B), y] + 1e-300).mean())
    G = P.copy(); G[np.arange(B), y] -= 1.0; G /= B            # dL/dlogits = (p - e_y)/B
    grads = {"W2": G.T @ h, "b2": G.sum(0)}
    if kind == "mlp":
        dh = G @ state["W2"]                                   # back through readout
        dz = dh * theta["feat_scale"] * (z > 0)                # back through scaled ReLU
        grads["W1"] = dz.T @ X
        grads["b1"] = dz.sum(0)
    return loss, grads, logits

def step(kind, theta, state, X, y, lr):
    """The immutable update program: (state, batch) -> (logits, NEW state). Inputs untouched."""
    loss, grads, logits = loss_and_grads(kind, theta, state, X, y)
    new_state = {k: state[k] - lr * grads[k] for k in state}
    return logits, new_state, loss

def predict(kind, theta, state, keys):
    return forward(kind, theta, state, theta["codes"][keys])[0].argmax(1)

# ---------------------------------------------------------------- fast episodic memory
class FastStore:
    """Fast memory: exact key->value episodes, admitted only if they match the
    authoritative generated table (deterministic verification, no LLM grading)."""
    def __init__(self): self.mem, self.rejected = {}, 0
    def offer(self, key, value, table):
        if int(table[key]) == int(value):
            self.mem[int(key)] = int(value); return True
        self.rejected += 1; return False
    def predict(self, kind, theta, state, keys):
        p = predict(kind, theta, state, keys)
        return np.array([self.mem.get(int(k), int(pk)) for k, pk in zip(keys, p)])

def acc(pred, keys, table): return float((pred == table[keys]).mean())

# ---------------------------------------------------------------- training loops
def run_steps(kind, theta, state, keys_fn, table, n_steps, lr, rng):
    losses = []
    for _ in range(n_steps):
        keys = keys_fn(rng)
        _, state, loss = step(kind, theta, state, theta["codes"][keys], table[keys], lr)
        losses.append(loss)
    return state, losses

CFG = dict(lr=1.0, batch=32, wake_steps=2000, sleep_steps=600, seeds=[0, 1, 2, 3, 4],
           n_old=200, n_new=50, n_keys=310, n_values=32, d_in=64, hidden=256,
           corrupt_offers_per_new=1)

def run_seed(seed, cfg=CFG, outdir=None):
    theta = make_theta(seed, cfg["n_keys"], cfg["d_in"], cfg["hidden"], cfg["n_values"])
    th0 = theta_hash(theta)
    table, split = make_facts(seed, cfg["n_keys"], cfg["n_values"], cfg["n_old"], cfg["n_new"])
    old, new, ho = split["old"], split["new"], split["heldout"]
    B, lr = cfg["batch"], cfg["lr"]
    res = {"seed": seed, "chance": 1.0 / cfg["n_values"]}

    # fast store: each new fact observed once correctly + corrupted candidates (rejected)
    rng_obs = np.random.default_rng(seed + 7)
    store = FastStore()
    for k in new:
        for _ in range(cfg["corrupt_offers_per_new"]):
            bad = (table[k] + rng_obs.integers(1, cfg["n_values"])) % cfg["n_values"]
            store.offer(k, bad, table)
        store.offer(k, table[k], table)
    res["fast_store"] = {"admitted": len(store.mem), "rejected": store.rejected}

    for kind in ("readout", "mlp"):
        s0 = init_state(kind, theta)
        r = res.setdefault(kind, {})
        r["n_slow_params"] = int(sum(v.size for v in s0.values()))
        r["frozen_init"] = {"old": acc(predict(kind, theta, s0, old), old, table),
                            "new": acc(predict(kind, theta, s0, new), new, table)}
        # WAKE: learn existing (old) facts
        t = time.perf_counter()
        s_wake, wl = run_steps(kind, theta, s0, lambda g: g.choice(old, B), table,
                               cfg["wake_steps"], lr, np.random.default_rng(seed + 11))
        r["wake_time_s"] = time.perf_counter() - t
        r["wake_loss_first_last"] = [wl[0], float(np.mean(wl[-50:]))]
        pre = {"old": acc(predict(kind, theta, s_wake, old), old, table),
               "new_no_fast": acc(predict(kind, theta, s_wake, new), new, table),
               "new_with_fast": acc(store.predict(kind, theta, s_wake, new), new, table),
               "heldout": acc(predict(kind, theta, s_wake, ho), ho, table)}
        r["pre_sleep"] = pre
        mem_keys = np.array(sorted(store.mem)); mem_vals = np.array([store.mem[k] for k in mem_keys])
        assert np.array_equal(mem_vals, table[mem_keys])
        for mode in ("no_replay", "replay"):
            if mode == "replay":   # half batch fast-store episodes, half replayed old facts
                fn = lambda g: np.concatenate([g.choice(mem_keys, B // 2), g.choice(old, B - B // 2)])
            else:                  # same batch size / step count, fast-store episodes only
                fn = lambda g: g.choice(mem_keys, B)
            snap = {k: v.copy() for k, v in s_wake.items()}
            t = time.perf_counter()
            s_sl, sl = run_steps(kind, theta, s_wake, fn, table, cfg["sleep_steps"], lr,
                                 np.random.default_rng(seed + 23))
            dt = time.perf_counter() - t
            assert all(np.array_equal(snap[k], s_wake[k]) for k in snap), "input state mutated"
            # evaluate with FAST MEMORY REMOVED
            post = {"old": acc(predict(kind, theta, s_sl, old), old, table),
                    "new": acc(predict(kind, theta, s_sl, new), new, table),
                    "heldout": acc(predict(kind, theta, s_sl, ho), ho, table)}
            post["forgetting_old"] = pre["old"] - post["old"]
            post["sleep_time_s"] = dt
            post["sleep_loss_first_last"] = [sl[0], float(np.mean(sl[-50:]))]
            post["n_slow_params_changed"] = int(sum((s_sl[k] != s_wake[k]).sum() for k in s_sl))
            # checkpoint save / reload
            if outdir:
                p = os.path.join(outdir, f"ckpt_seed{seed}_{kind}_{mode}.npz")
                np.savez(p, **s_sl)
                with np.load(p) as z: s_re = {k: z[k] for k in z.files}
                allk = np.arange(cfg["n_keys"])
                lg_a = forward(kind, theta, s_sl, theta["codes"][allk])[0]
                lg_b = forward(kind, theta, s_re, theta["codes"][allk])[0]
                post["checkpoint"] = {"path": os.path.basename(p),
                                      "state_sha256": state_hash(s_re),
                                      "reload_state_identical": state_hash(s_re) == state_hash(s_sl),
                                      "reload_logits_identical": bool(np.array_equal(lg_a, lg_b))}
            r[mode] = post
    res["theta_sha256_before"] = th0
    res["theta_sha256_after"] = theta_hash(theta)
    res["theta_unchanged"] = th0 == res["theta_sha256_after"]
    return res

def grad_check(seed=123):
    """Manual gradient vs central finite differences on a tiny float64 case."""
    out = {}
    theta = make_theta(seed, n_keys=6, d_in=5, hidden=7, n_values=4)
    rng = np.random.default_rng(seed)
    keys = np.arange(6); y = rng.integers(0, 4, 6); X = theta["codes"][keys]
    for kind in ("readout", "mlp"):
        st = init_state(kind, theta)
        st = {k: v + rng.normal(0, 0.5, v.shape) if k != "W1" else v + rng.normal(0, 0.1, v.shape)
              for k, v in st.items()}
        _, g, _ = loss_and_grads(kind, theta, st, X, y)
        maxabs, maxrel, eps = 0.0, 0.0, 1e-6
        for k in st:
            for idx in np.ndindex(st[k].shape):
                sp = {kk: vv.copy() for kk, vv in st.items()}; sm = {kk: vv.copy() for kk, vv in st.items()}
                sp[k][idx] += eps; sm[k][idx] -= eps
                fd = (loss_and_grads(kind, theta, sp, X, y)[0] - loss_and_grads(kind, theta, sm, X, y)[0]) / (2 * eps)
                d = abs(fd - g[k][idx]); maxabs = max(maxabs, d)
                maxrel = max(maxrel, d / max(1e-8, abs(fd) + abs(g[k][idx])))
        out[kind] = {"max_abs_err": maxabs, "max_rel_err": maxrel,
                     "n_params_checked": int(sum(v.size for v in st.values()))}
    return out

def summarize(runs):
    S = {}
    for kind in ("readout", "mlp"):
        S[kind] = {}
        rows = {"frozen_init_old": [r[kind]["frozen_init"]["old"] for r in runs],
                "frozen_init_new": [r[kind]["frozen_init"]["new"] for r in runs],
                "pre_old": [r[kind]["pre_sleep"]["old"] for r in runs],
                "pre_new_no_fast": [r[kind]["pre_sleep"]["new_no_fast"] for r in runs],
                "pre_new_with_fast": [r[kind]["pre_sleep"]["new_with_fast"] for r in runs]}
        for m in ("no_replay", "replay"):
            for f in ("old", "new", "heldout", "forgetting_old"):
                rows[f"{m}_{f}"] = [r[kind][m][f] for r in runs]
            rows[f"{m}_sleep_time_s"] = [r[kind][m]["sleep_time_s"] for r in runs]
        for k, v in rows.items():
            S[kind][k] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    return S

def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()
    gc = grad_check()
    runs = [run_seed(s, CFG, outdir) for s in CFG["seeds"]]
    rerun = run_seed(CFG["seeds"][0], CFG, None)     # determinism check (accuracies)
    det = all(rerun[k][m][f] == runs[0][k][m][f] for k in ("readout", "mlp")
              for m in ("no_replay", "replay") for f in ("old", "new", "heldout"))
    import platform
    results = {"description": "SYNTHETIC facts; NumPy simulation of explicit stateful forward learning",
               "config": CFG, "grad_check": gc, "determinism_seed0_rerun_match": det,
               "env": {"python": platform.python_version(), "numpy": np.__version__,
                       "machine": platform.machine(), "node": platform.node(),
                       "threads_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")}},
               "summary": summarize(runs), "runs": runs,
               "total_wall_s": time.perf_counter() - t0}
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results

if __name__ == "__main__":
    import sys
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    print(json.dumps({"grad_check": r["grad_check"], "determinism": r["determinism_seed0_rerun_match"],
                      "summary": r["summary"], "total_wall_s": r["total_wall_s"],
                      "theta_unchanged_all": all(x["theta_unchanged"] for x in r["runs"])}, indent=1))
