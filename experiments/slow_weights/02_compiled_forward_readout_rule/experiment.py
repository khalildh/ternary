"""Sleep-consolidation experiment where EVERY learner update is produced by the compiled graph.
Python only: samples facts, packs inputs, invokes the graph, commits W_next, decodes argmax."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_graph import compile_graph, save_graph
from evaluator import load_graph, graph_hash
import runtime as rt

CFG = dict(V=16, H=64, D=32, lr=0.5, graph_seed=0, n_keys=80, n_old=40, n_new=12,
           wake_steps=1500, sleep_steps=600, seeds=[0, 1, 2])

def facts(seed, cfg):
    rng = np.random.default_rng(1000 + seed)
    codes = rng.choice([-1.0, 1.0], size=(cfg["n_keys"], cfg["D"]))
    table = rng.integers(0, cfg["V"], cfg["n_keys"])        # SYNTHETIC authoritative table
    perm = rng.permutation(cfg["n_keys"])
    o, n = cfg["n_old"], cfg["n_new"]
    return codes, table, np.sort(perm[:o]), np.sort(perm[o:o+n]), np.sort(perm[o+n:])

def onehot(v, V): y = np.zeros(V); y[v] = 1.0; return y

def accuracy(blocks, man, W, codes, table, keys, fast=None):
    ok = 0
    for k in keys:
        pred = fast[k] if (fast is not None and k in fast) else int(np.argmax(rt.predict(blocks, man, W, codes[k])))
        ok += pred == table[k]
    return ok / len(keys)

def train(blocks, man, W, codes, table, sampler, steps, rng):
    for _ in range(steps):
        k = sampler(rng)
        _, W = rt.call(blocks, man, W, codes[k], onehot(table[k], man["V"]))   # commit graph output
    return W

def run_seed(seed, g, g0, cfg, outdir):
    blocks, man = g; codes, table, old, new, ho = facts(seed, cfg)
    V, H = man["V"], man["H"]; W0 = np.zeros((V, H)); r = {"seed": seed}
    rng = np.random.default_rng(seed + 11)
    # fast episodic store with deterministic verification against the table
    fast, rejected = {}, 0
    for k in new:
        bad = (table[k] + 1 + rng.integers(0, V - 1)) % V
        for cand in (bad, table[k]):
            if cand == table[k]: fast[int(k)] = int(cand)
            else: rejected += 1
    r["fast_store"] = {"admitted": len(fast), "rejected": rejected}
    r["init"] = {"old": accuracy(blocks, man, W0, codes, table, old), "new": accuracy(blocks, man, W0, codes, table, new)}
    t = time.perf_counter()
    Ww = train(blocks, man, W0, codes, table, lambda q: q.choice(old), cfg["wake_steps"], np.random.default_rng(seed + 12))
    r["wake_time_s"] = time.perf_counter() - t
    r["pre_sleep"] = {"old": accuracy(blocks, man, Ww, codes, table, old),
                      "new_no_fast": accuracy(blocks, man, Ww, codes, table, new),
                      "new_with_fast": accuracy(blocks, man, Ww, codes, table, new, fast),
                      "heldout": accuracy(blocks, man, Ww, codes, table, ho)}
    fk = np.array(sorted(fast))
    modes = {"no_replay": (blocks, lambda q: q.choice(fk)),
             "replay": (blocks, lambda q: q.choice(fk) if q.random() < 0.5 else q.choice(old)),
             "zero_lr_control_replay": (g0[0], lambda q: q.choice(fk) if q.random() < 0.5 else q.choice(old))}
    for mode, (bl, samp) in modes.items():
        t = time.perf_counter()
        Ws = train(bl, man, Ww, codes, table, samp, cfg["sleep_steps"], np.random.default_rng(seed + 13))
        dt = time.perf_counter() - t
        post = {"old": accuracy(blocks, man, Ws, codes, table, old),        # fast memory removed
                "new": accuracy(blocks, man, Ws, codes, table, new),
                "heldout": accuracy(blocks, man, Ws, codes, table, ho),
                "sleep_time_s": dt, "W_entries_changed": int((Ws != Ww).sum()),
                "W_max_abs_change": float(np.abs(Ws - Ww).max())}
        post["forgetting_old"] = r["pre_sleep"]["old"] - post["old"]
        p = os.path.join(outdir, f"learnerW_seed{seed}_{mode}.npy"); np.save(p, Ws)
        Wr = np.load(p)
        post["checkpoint"] = {"file": os.path.basename(p), "reload_identical": bool(np.array_equal(Wr, Ws)),
                              "reload_acc_new": accuracy(blocks, man, Wr, codes, table, new),
                              "reload_acc_old": accuracy(blocks, man, Wr, codes, table, old)}
        r[mode] = post
    return r

def main(outdir):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter()
    gp, gp0 = os.path.join(outdir, "graph.npz"), os.path.join(outdir, "graph_lr0_control.npz")
    for path, lr in ((gp, CFG["lr"]), (gp0, 0.0)):
        b, m, spec = compile_graph(CFG["V"], CFG["H"], CFG["D"], lr, CFG["graph_seed"])
        save_graph(path, b, m)
        if lr: np.savez(os.path.join(outdir, "compile_spec_for_oracle.npz"), **spec)
    g, g0 = load_graph(gp), load_graph(gp0); h0 = graph_hash(g[0])
    runs = [run_seed(s, g, g0, CFG, outdir) for s in CFG["seeds"]]
    g_re = load_graph(gp)
    res = {"note": "SYNTHETIC facts; linear-readout learner updated only by compiled ReGLU graph",
           "config": CFG, "graph_file": gp, "graph_sha256_before": h0, "graph_sha256_after_in_memory": graph_hash(g[0]),
           "graph_sha256_reloaded": graph_hash(g_re[0]), "manifest": g[1], "runs": runs,
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(),
                   "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")},
           "total_wall_s": time.perf_counter() - t0}
    keys = ["init", "pre_sleep", "no_replay", "replay", "zero_lr_control_replay"]
    summ = {}
    for k in keys:
        for f, v in runs[0][k].items():
            if isinstance(v, (int, float)):
                vals = [r[k][f] for r in runs]
                summ[f"{k}.{f}"] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    res["summary"] = summ
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1)
    return res

if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    print(json.dumps({"summary": r["summary"], "graph_hash_constant": r["graph_sha256_before"] == r["graph_sha256_after_in_memory"] == r["graph_sha256_reloaded"],
                      "total_wall_s": r["total_wall_s"]}, indent=1))
