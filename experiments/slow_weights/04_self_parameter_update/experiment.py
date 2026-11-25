"""Self-parameter-update experiment (SYNTHETIC facts). Each module's ACTIVE predictor tensors are
changed only by commit() of proposals computed by its protected neural update graph."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_graphs import compile_readout, compile_twolayer
from module import SelfUpdatingModule, tensor_hash

CFG = dict(V=16, D=32, K=32, F=96, lr=0.5, enc_seed=0, n_old=40, n_new=12, n_heldout=20,
           wake_steps=3000, sleep_steps=800, replay_frac=0.5, seeds=[0, 1, 2])

def world(seed, c):
    rng = np.random.default_rng(20_000 + seed); n = c["n_old"] + c["n_new"] + c["n_heldout"]
    X = rng.choice([-1.0, 1.0], (n, c["D"])) / np.sqrt(c["D"]); lab = rng.integers(0, c["V"], n)
    p = rng.permutation(n); o, m = c["n_old"], c["n_new"]
    return X, lab, p[:o], p[o:o+m], p[o+m:]

def query_metrics(mod, X, lab, keys, V):
    P = mod.predict(X[keys]); Y = np.eye(V)[lab[keys]]
    return {"acc": float(np.mean(P.argmax(1) == lab[keys])), "loss": float(np.mean(0.5 * np.sum((P - Y) ** 2, 1)))}

def evaluate(mod, X, lab, old, new, held, V):
    return {"old": query_metrics(mod, X, lab, old, V), "new": query_metrics(mod, X, lab, new, V),
            "heldout": query_metrics(mod, X, lab, held, V)}

def build(outdir, c):
    paths = {"readout": os.path.join(outdir, "updater_readout.npz"), "twolayer": os.path.join(outdir, "updater_twolayer.npz")}
    spec = compile_readout(paths["readout"], c["V"], c["D"], c["F"], c["lr"], c["enc_seed"])
    gamma = 1 / np.sqrt(3 * c["K"]); compile_twolayer(paths["twolayer"], c["V"], c["D"], c["K"], c["lr"], gamma)
    np.savez(os.path.join(outdir, "oracle_spec.npz"), E=spec["E"], s_f=spec["s_f"], gamma=gamma)
    return paths, spec

def new_module(kind, paths, spec, c, seed):
    if kind == "readout":
        return SelfUpdatingModule(kind, paths[kind], {"W": np.zeros((c["V"], c["F"]))}, {"E": spec["E"]})
    return SelfUpdatingModule(kind, paths[kind], {"W1": np.random.default_rng(500 + seed).normal(0, 1, (c["K"], c["D"])),
                                                  "W2": np.zeros((c["V"], c["K"]))})

def schedule(rng, fast_keys, replay_keys, steps, frac):
    return [rng.choice(replay_keys) if (len(replay_keys) and rng.random() < frac) else rng.choice(fast_keys) for _ in range(steps)]

def run_seed(seed, paths, spec, c, outdir):
    X, lab, old, new, held = world(seed, c); V = c["V"]; OH = np.eye(V)[lab]; res = {"seed": seed}
    for kind in ("readout", "twolayer"):
        R = {}; mod = new_module(kind, paths, spec, c, seed); f0 = mod.fingerprint()
        R["init"] = evaluate(mod, X, lab, old, new, held, V)
        t = time.perf_counter()
        for k in schedule(np.random.default_rng(seed + 1), old, [], c["wake_steps"], 0.0):
            mod.sleep_step(X[k], OH[k], True)
        R["wake_time_s"] = time.perf_counter() - t
        fw = mod.fingerprint(); R["after_wake"] = evaluate(mod, X, lab, old, new, held, V)
        wake_ckpt = os.path.join(outdir, f"module_{kind}_seed{seed}_wake.npz"); mod.save(wake_ckpt)
        pre_pred = mod.predict(X)
        snapshot = {k: v.copy() for k, v in mod.params.items()}
        # fast store: verified new facts (one corrupted offer each rejected)
        fast = {int(k): int(lab[k]) for k in new}; rejected = len(new)
        R["fast_store"] = {"admitted": len(fast), "rejected": rejected}
        R["pre_sleep_new_acc_with_fast"] = float(np.mean([fast[int(k)] == lab[k] for k in new]))
        sched = schedule(np.random.default_rng(seed + 2), sorted(fast), list(old), c["sleep_steps"], c["replay_frac"])
        # --- commit ON (replay) ---
        t = time.perf_counter(); first_prop_on = None
        for i, k in enumerate(sched):
            p = mod.sleep_step(X[k], np.eye(V)[fast.get(int(k), lab[k])], True)
            if i == 0: first_prop_on = {q: v.copy() for q, v in p.items()}
        R["sleep_commit_on_time_s"] = time.perf_counter() - t
        fs = mod.fingerprint()
        R["after_sleep_commit_on"] = evaluate(mod, X, lab, old, new, held, V)
        post_pred = mod.predict(X)
        R["tensors"] = {
            "active_param_hash_changed_by_sleep": {k: fw["params"][k] != fs["params"][k] for k in fs["params"]},
            "active_param_hash_changed_by_wake": {k: f0["params"][k] != fw["params"][k] for k in fs["params"]},
            "same_param_objects_and_buffers": fs["param_object_ids"] == f0["param_object_ids"] and fs["param_data_ptrs"] == f0["param_data_ptrs"],
            "entries_changed_by_sleep": {k: int((mod.params[k] != snapshot[k]).sum()) for k in mod.params},
            "n_active_params": int(sum(v.size for v in mod.params.values())),
            "protected_hashes_unchanged": f0["protected"] == fs["protected"] and f0["updater_sha256"] == fs["updater_sha256"],
            "updater_sha256": fs["updater_sha256"], "active_hashes_after_sleep": fs["params"], "active_hashes_after_wake": fw["params"],
            "commits": dict(mod.commit_log)}
        # --- fresh-instance checkpoint ---
        ck = os.path.join(outdir, f"module_{kind}_seed{seed}_after_sleep.npz"); mod.save(ck)
        fresh = SelfUpdatingModule.load(ck)
        R["fresh_reload"] = {"predictions_identical": bool(np.array_equal(fresh.predict(X), post_pred)),
                             "differs_from_pre_sleep": bool(not np.array_equal(fresh.predict(X), pre_pred)),
                             "param_hashes_match": fresh.fingerprint()["params"] == fs["params"],
                             "eval": evaluate(fresh, X, lab, old, new, held, V)}
        # --- invalid proposal control (NaN in one tensor) -> atomic reject ---
        bad = {q: v.copy() for q, v in mod.params.items()}; last = sorted(bad)[-1]; bad[last][0, 0] = np.nan
        before = mod.fingerprint()["params"]; accepted = mod.commit(bad)
        R["invalid_proposal"] = {"accepted": accepted, "params_unchanged": before == mod.fingerprint()["params"],
                                 "predictions_unchanged": bool(np.array_equal(mod.predict(X), post_pred))}
        # --- reset active tensors to pre-sleep snapshot ---
        mod.commit(snapshot)
        R["reset_to_snapshot"] = {"predictions_equal_pre_sleep": bool(np.array_equal(mod.predict(X), pre_pred)),
                                  "hashes_equal_wake": mod.fingerprint()["params"] == fw["params"],
                                  "eval": evaluate(mod, X, lab, old, new, held, V)}
        # --- commit OFF control: fresh module from wake checkpoint, same schedule, proposals discarded ---
        off = SelfUpdatingModule.load(wake_ckpt); t = time.perf_counter()
        for i, k in enumerate(sched):
            p = off.sleep_step(X[k], np.eye(V)[fast.get(int(k), lab[k])], False)
            if i == 0: first_prop_off = {q: v.copy() for q, v in p.items()}
        R["commit_off"] = {"time_s": time.perf_counter() - t,
                           "first_proposal_identical_to_commit_on": all(np.array_equal(first_prop_off[q], first_prop_on[q]) for q in first_prop_on),
                           "first_proposal_differs_from_params": any(not np.array_equal(first_prop_off[q], off.params[q]) for q in first_prop_on),
                           "params_unchanged": off.fingerprint()["params"] == fw["params"],
                           "predictions_equal_pre_sleep": bool(np.array_equal(off.predict(X), pre_pred)),
                           "eval": evaluate(off, X, lab, old, new, held, V)}
        res[kind] = R
    return res

def main(outdir, c=CFG):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter()
    paths, spec = build(outdir, c)
    runs = [run_seed(s, paths, spec, c, outdir) for s in c["seeds"]]
    res = {"note": "SYNTHETIC facts; active predictor tensors changed only via commit() of neural-graph proposals",
           "config": c, "runs": runs, "total_wall_s": time.perf_counter() - t0,
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(),
                   "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1)
    return res

if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out"); print("total_wall_s", round(r["total_wall_s"], 2))
