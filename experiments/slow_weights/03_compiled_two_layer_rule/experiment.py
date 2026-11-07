"""Repeated sleep cycles with conflicting (overwritten) SYNTHETIC facts. Every learner update is the
output of a compiled fixed graph; Python only samples facts, packs inputs, commits outputs, decodes argmax."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_graphs import compile_readout, compile_twolayer
from evaluator import load_graph, graph_hash
import runtime as rt

CFG = dict(V=16, D=32, K=32, F=96, lr_readout=0.5, lr_twolayer=0.5, enc_seed=0,
           n_old=40, n_new_per_cycle=8, n_overwrite_per_cycle=4, n_cycles=3, n_heldout=20,
           wake_steps=3000, sleep_steps=800, replay_frac=0.5, seeds=[0, 1, 2])

def make_world(seed, c):
    rng = np.random.default_rng(10_000 + seed)
    n = c["n_old"] + c["n_cycles"] * c["n_new_per_cycle"] + c["n_heldout"]
    X = rng.choice([-1.0, 1.0], (n, c["D"])) / np.sqrt(c["D"])            # unit-norm SYNTHETIC codes
    label0 = rng.integers(0, c["V"], n)
    perm = rng.permutation(n); o = c["n_old"]; m = c["n_new_per_cycle"]
    old = list(perm[:o]); new = [list(perm[o + t*m: o + (t+1)*m]) for t in range(c["n_cycles"])]
    held = list(perm[o + c["n_cycles"]*m:])
    # pre-generated conflict schedule: overwrite keys among already-learned, never twice
    cycles, learned, overwritten = [], list(old), set()
    for t in range(c["n_cycles"]):
        cand = [k for k in learned if k not in overwritten]
        ow = list(rng.choice(cand, c["n_overwrite_per_cycle"], replace=False))
        shift = rng.integers(1, c["V"], len(ow))
        cycles.append({"new": new[t], "overwrite": ow, "shift": shift}); overwritten |= set(ow)
        learned += new[t]
    return X, label0, old, cycles, held, int(rng.integers(0, 2**31))

def init_learner(kind, man, seed):
    V = man["V"]
    if kind == "readout": return {"W": np.zeros((V, man["F"]))}
    return {"W1": np.random.default_rng(500 + seed).normal(0, 1, (man["K"], man["D"])), "W2": np.zeros((V, man["K"]))}

def acc(G, L, X, keys, target):
    if len(keys) == 0: return None
    pred = rt.predict(*G, L, X[keys]).argmax(1)
    return float(np.mean(pred == np.asarray(target)[keys]))

def sleep(G, L, X, onehot_table, fast_keys, replay_keys, steps, frac, rng):
    losses = []
    for _ in range(steps):
        k = rng.choice(replay_keys) if (replay_keys and rng.random() < frac) else rng.choice(fast_keys)
        y = onehot_table[k]
        p, L = rt.call(*G, L, X[k], y)
        losses.append(0.5 * float(np.sum((p - y) ** 2)))            # metric only
    return L, losses

def run_seed(seed, graphs, c, outdir):
    X, label0, old, cycles, held, _ = make_world(seed, c)
    V = c["V"]; res = {"seed": seed}
    for kind in ("readout", "twolayer"):
        G, G0 = graphs[kind], graphs[kind + "_lr0"]
        L = init_learner(kind, G[1], seed); R = {"n_mutable_params": int(sum(a.size for a in L.values()))}
        truth = label0.copy()
        t0 = time.perf_counter()
        L, wl = sleep(G, L, X, np.eye(V)[truth], list(old), [], c["wake_steps"], 0.0, np.random.default_rng(seed + 1))
        R["wake"] = {"time_s": time.perf_counter() - t0, "loss_first100": float(np.mean(wl[:100])),
                     "loss_last100": float(np.mean(wl[-100:])), "old_acc": acc(G, L, X, old, truth),
                     "heldout_acc": acc(G, L, X, held, truth)}
        state = {m: {k: v.copy() for k, v in L.items()} for m in ("replay", "no_replay", "lr0_replay")}
        consolidated = {int(k): int(truth[k]) for k in old}           # replay buffer (current labels)
        R["cycles"] = []; prior_new, all_ow = [], []
        for t, cy in enumerate(cycles):
            prev = truth.copy()
            for k, s in zip(cy["overwrite"], cy["shift"]): truth[k] = (truth[k] + s) % V
            # fast store: offers = stale label, corrupted label, correct label; admit only verified
            fast, rejected = {}, 0
            for k in cy["new"] + cy["overwrite"]:
                offers = [int((truth[k] + 1 + (k % (V - 1))) % V), int(truth[k])]
                if k in cy["overwrite"]: offers.insert(0, int(prev[k]))
                for o in offers:
                    if o == truth[k]: fast[int(k)] = o
                    else: rejected += 1
            for k in cy["overwrite"]: consolidated[int(k)] = int(truth[k])   # buffer follows truth
            assert all(consolidated[k] == truth[k] for k in consolidated)
            fk = sorted(fast); rk = [k for k in consolidated if k not in fast]
            oh = np.eye(V)[truth]; cyc = {"cycle": t + 1, "fast_admitted": len(fast), "fast_rejected": rejected}
            all_ow += [int(k) for k in cy["overwrite"]]
            unaffected_old = [k for k in old if k not in all_ow]
            prior = [k for k in prior_new if k not in all_ow]
            for mode in ("replay", "no_replay", "lr0_replay"):
                g = G0 if mode == "lr0_replay" else G
                Lb = state[mode]; t1 = time.perf_counter()
                La, sl = sleep(g, Lb, X, oh, fk, rk if mode != "no_replay" else [], c["sleep_steps"],
                               c["replay_frac"], np.random.default_rng(seed * 100 + t))
                dt = time.perf_counter() - t1
                pre_ow = rt.predict(*G, Lb, X[cy["overwrite"]]).argmax(1)
                post_ow = rt.predict(*G, La, X[cy["overwrite"]]).argmax(1)
                cyc[mode] = {
                    "pre_sleep_newest_overwrite_acc_no_fast": float(np.mean(pre_ow == truth[cy["overwrite"]])),
                    "pre_sleep_newest_overwrite_acc_with_fast": float(np.mean([fast.get(int(k), pre_ow[i]) == truth[k] for i, k in enumerate(cy["overwrite"])])),
                    "newest_overwrite_acc": float(np.mean(post_ow == truth[cy["overwrite"]])),
                    "newest_overwrite_stale_rate": float(np.mean(post_ow == prev[cy["overwrite"]])),
                    "all_overwrites_current_acc": acc(G, La, X, all_ow, truth),
                    "this_cycle_new_acc": acc(G, La, X, cy["new"], truth),
                    "prior_new_acc": acc(G, La, X, prior, truth),
                    "unaffected_old_acc": acc(G, La, X, unaffected_old, truth),
                    "heldout_acc": acc(G, La, X, held, truth),
                    "sleep_loss_first100": float(np.mean(sl[:100])), "sleep_loss_last100": float(np.mean(sl[-100:])),
                    "sleep_time_s": dt,
                    "entries_changed": {k: int((La[k] != Lb[k]).sum()) for k in La}}
                state[mode] = La
            for k in fast: consolidated[k] = fast[k]
            prior_new += [int(k) for k in cy["new"]]
            R["cycles"].append(cyc)
        for mode, Lm in state.items():                                   # checkpoint save/reload
            p = os.path.join(outdir, f"learner_{kind}_seed{seed}_{mode}.npz"); np.savez(p, **Lm)
            with np.load(p) as z: Lr = {k: z[k] for k in z.files}
            allk = np.arange(X.shape[0])
            R.setdefault("checkpoint", {})[mode] = {
                "file": os.path.basename(p),
                "reload_predictions_identical": bool(np.array_equal(rt.predict(*G, Lm, X[allk]), rt.predict(*G, Lr, X[allk])))}
        res[kind] = R
    return res

def build_graphs(outdir, c):
    specs = {}
    paths = {"readout": os.path.join(outdir, "graph_readout.npz"), "readout_lr0": os.path.join(outdir, "graph_readout_lr0.npz"),
             "twolayer": os.path.join(outdir, "graph_twolayer.npz"), "twolayer_lr0": os.path.join(outdir, "graph_twolayer_lr0.npz")}
    gamma = 1 / np.sqrt(3 * c["K"])
    specs["readout"] = compile_readout(paths["readout"], c["V"], c["D"], c["F"], c["lr_readout"], c["enc_seed"])
    compile_readout(paths["readout_lr0"], c["V"], c["D"], c["F"], 0.0, c["enc_seed"])
    specs["twolayer"] = compile_twolayer(paths["twolayer"], c["V"], c["D"], c["K"], c["lr_twolayer"], gamma)
    compile_twolayer(paths["twolayer_lr0"], c["V"], c["D"], c["K"], 0.0, gamma)
    np.savez(os.path.join(outdir, "oracle_spec.npz"), E=specs["readout"]["E"], s_f=specs["readout"]["s_f"], gamma=gamma)
    return paths

def main(outdir, c=CFG):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter()
    paths = build_graphs(outdir, c)
    graphs = {k: load_graph(p) for k, p in paths.items()}
    h0 = {k: graph_hash(g[0]) for k, g in graphs.items()}
    runs = [run_seed(s, graphs, c, outdir) for s in c["seeds"]]
    h1 = {k: graph_hash(g[0]) for k, g in graphs.items()}
    h2 = {k: graph_hash(load_graph(p)[0]) for k, p in paths.items()}
    res = {"note": "SYNTHETIC facts; learners updated only by compiled residual-ReGLU graphs", "config": c,
           "graph_files": {k: os.path.basename(p) for k, p in paths.items()}, "graph_sha256": h0,
           "graph_hash_constant": h0 == h1 == h2,
           "graph_manifests": {k: g[1] for k, g in graphs.items()},
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(),
                   "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")},
           "runs": runs, "total_wall_s": time.perf_counter() - t0}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1)
    return res

if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    print("total_wall_s", round(r["total_wall_s"], 2), "graph_hash_constant", r["graph_hash_constant"])
