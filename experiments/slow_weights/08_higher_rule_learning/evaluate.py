"""OFFICIAL EVALUATION (Mac, NumPy/SciPy only, single thread). Rule arms run the SERIALIZED circuit (generic ReGLU
evaluator) with copy-only commits of w and B; level-2 parameters (phi / beta / fixed B) come from box outer training
(trained/seed*.json) and are compiled into PROTECTED block constants: frozen at test. Baselines in baselines.py are
plain NumPy optimizers (not neural circuits). Equal 200 labelled examples per test task for every arm."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
import tasks as tk
from compile_higher import compile_rule, circuit_macs
from circuit import Circuit
from baselines import NLMS, Adam, SGD, FLOPS_PER_UPDATE, ols
EVAL = dict(n_eval=30, n_tune=20, conds=["matched", "ood_rotation", "ood_spectrum"], labels=[20, 40, 60, 80, 100, 120, 140, 160, 180, 200], report=[50, 100, 200],
            grids={"SGD": [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], "NLMS": [0.05, 0.1, 0.2, 0.5, 1.0], "Adam": [0.003, 0.01, 0.03, 0.1, 0.3]}, max_passes=100, diverge=6.0)
LAB = sorted(set(EVAL["labels"] + EVAL["report"]))
def lm(w, t): v = float(np.log10(np.mean((t["Xe"] @ w - t["Ye"]) ** 2))); return v if np.isfinite(v) else EVAL["diverge"]
def seq200(t): return [(p[0], p[1]) for k in range(tk.T) for p in ((t["X"][k], t["Y"][k]), (t["Xv"][k], t["Yv"][k]))]
def run_online(c, t, commit=True, trace=None):
    """1 train + 1 validation label per step (labels consumed = 2*step). Learner sees only train labels; B rule uses validation."""
    w = np.zeros(tk.D); out = {}
    for k in range(tk.T):
        prop, _ = c.forward(w, t["X"][k], t["Y"][k:k+1], t["Xv"][k], t["Yv"][k:k+1]); w = prop["w"]
        if commit: c.commit(prop["theta"])
        if trace is not None: trace.append(c.theta.copy())
        if 2 * (k + 1) in LAB: out[2 * (k + 1)] = lm(w, t)
    return out
def run_train200(c, t):
    w = np.zeros(tk.D); out = {}; z, z1 = np.zeros(tk.D), np.zeros(1)
    for n, (x, y) in enumerate(seq200(t)):
        w = c.forward(w, x, np.array([y]), z, z1)[0]["w"]
        if n + 1 in LAB: out[n + 1] = lm(w, t)
    return out
def run_opt(mk, t, passes=1):
    s = seq200(t)
    if passes == 1:
        o = mk(tk.D); out = {}
        for n, (x, y) in enumerate(s):
            o.step(x, y)
            if n + 1 in LAB: out[n + 1] = lm(o.w, t)
        return out
    out = {}
    for L in EVAL["report"]:                      # k passes over ONLY the first L labels (labels consumed = L)
        o = mk(tk.D)
        for p in range(passes):
            for x, y in s[:L]: o.step(x, y)
        out[L] = lm(o.w, t)
    return out
def run_ols(t):
    s = seq200(t); X = np.array([a for a, _ in s]); Y = np.array([b for _, b in s]); return {L: lm(ols(X[:L], Y[:L]), t) for L in LAB}

def seed_eval(seed, art, outdir):
    c = art["cfg"]; d = tk.D; B0 = c["b0"] * np.eye(d); geoms = [(np.array(g["R"]), np.array(g["spec"])) for g in art["train_geometries"]]
    L, H, F = art["learned"], art["hand"], art["fixedP"]; paths = {}
    def comp(name, rule, dmax, Binit):
        p = os.path.join(outdir, f"circuit_{name}_seed{seed}.npz"); compile_rule(p, d, rule, dmax, c["bmax"], c["eps"], Binit); paths[name] = p
    comp("learned", {"kind": "learned", "phi": L["phi"]}, L["dmax"], B0)
    comp("learned_random_init", {"kind": "learned", "phi": L["phi0"]}, L["dmax"], B0)
    comp("hand_outer_trained", {"kind": "hand", "beta": float(np.exp(H["phi"]["log_beta"]))}, H["dmax"], B0)
    comp("hand_stage07", {"kind": "hand", "beta": 0.3}, 0.002, B0)
    comp("B0_fixed", {"kind": "none"}, 0.0, B0)
    comp("fixedP_learned", {"kind": "none"}, 0.0, np.array(F["phi"]["B"]))
    S = {"seed": seed, "rules": {"hand_beta_trained": float(np.exp(H["phi"]["log_beta"])), "dmax": {"learned": L["dmax"], "hand": H["dmax"]}}}
    circs = {k: Circuit(p) for k, p in paths.items()}
    S["compute"] = {"circuit_macs_per_call": {k: circuit_macs(v) for k, v in circs.items()}, "fixed_hash": {k: v.fixed_hash() for k, v in circs.items()}}
    # ---- tuning of ordinary baselines: training-geometry tasks only (never eval tasks)
    tune_tasks = [tk.make_task(*geoms[k % len(geoms)], 970_000_000 + seed * 100 + k) for k in range(EVAL["n_tune"])]
    mk = {"SGD": SGD, "NLMS": NLMS, "Adam": Adam}; best = {}; tun = {}
    for nm, grid in EVAL["grids"].items():
        sc = {g: float(np.mean([np.mean([run_opt(lambda dd, g=g: mk[nm](dd, g), t)[l] for l in EVAL["report"]]) for t in tune_tasks])) for g in grid}
        tun[nm] = sc; best[nm] = min(sc, key=sc.get)
    S["tuning"] = {"scores": tun, "best": best}
    macs_rule = S["compute"]["circuit_macs_per_call"]["learned"] * tk.T; passes = int(min(EVAL["max_passes"], max(1, round(macs_rule / (FLOPS_PER_UPDATE["NLMS"] * 200)))))
    S["compute"]["nlms_multipass_passes"] = passes; S["compute"]["learned_rule_macs_per_task"] = macs_rule
    S["compute"]["nlms_multipass_flops_per_task"] = passes * 200 * FLOPS_PER_UPDATE["NLMS"]; S["compute"]["ols_flops_per_task_approx"] = 200 * d * d + d ** 3
    # ---- evaluation
    S["eval"] = {}; walls = {}; probes = {}
    for cond in EVAL["conds"]:
        egs = tk.eval_geometries(seed, geoms, cond, EVAL["n_eval"]); tasks = [tk.make_task(R, s, 5_000_000 + seed * 10_000 + 1000 * EVAL["conds"].index(cond) + k) for k, (R, s) in enumerate(egs)]
        res = {}
        def timed(name, fn):
            t0 = time.perf_counter(); r = [fn(t) for t in tasks]; walls.setdefault(name, []).append((time.perf_counter() - t0) / len(tasks)); res[name] = r
        for nm in ("learned", "learned_random_init", "hand_outer_trained", "hand_stage07"):
            def f(t, nm=nm): c_ = Circuit(paths[nm]); return run_online(c_, t)
            timed(nm, f)
        timed("learned_no_B_write", lambda t: run_online(Circuit(paths["learned"]), t, commit=False))
        timed("B0_fixed", lambda t: run_online(Circuit(paths["B0_fixed"]), t, commit=False))
        timed("fixedP_learned_100steps", lambda t: run_online(Circuit(paths["fixedP_learned"]), t, commit=False))
        timed("fixedP_learned_200train", lambda t: run_train200(Circuit(paths["fixedP_learned"]), t))
        for nm in ("SGD", "NLMS", "Adam"): timed(f"{nm}_tuned", lambda t, nm=nm: run_opt(lambda dd: mk[nm](dd, best[nm]), t))
        timed(f"NLMS_tuned_{passes}pass_compute_ref", lambda t: run_opt(lambda dd: NLMS(dd, best["NLMS"]), t, passes))
        timed("OLS_200_reference", run_ols)
        # reset control: rerun task 0 after the circuit has adapted on tasks 0..2, with B reset to B0 by copy
        cr = Circuit(paths["learned"]); first = run_online(cr, tasks[0]); run_online(cr, tasks[1]); run_online(cr, tasks[2]); changed = not np.array_equal(cr.theta, Circuit(paths["learned"]).theta)
        cr.commit(cr.flat(B0)); again = run_online(cr, tasks[0])
        E = {}
        for nm, r in res.items():
            E[nm] = {"curve_mean": {str(l): float(np.mean([x[l] for x in r])) for l in LAB if l in r[0]}, "report": {str(l): {"mean": float(np.mean([x[l] for x in r])), "median": float(np.median([x[l] for x in r]))} for l in EVAL["report"]},
                     "auc_mean": float(np.mean([np.mean([x[l] for l in EVAL["report"]]) for x in r])), "diverged": int(sum(x[200] >= EVAL["diverge"] for x in r))}
        auc = lambda nm: np.array([np.mean([x[l] for l in EVAL["report"]]) for x in res[nm]])
        E["paired_auc_learned_beats"] = {b: float(np.mean(auc("learned") < auc(b))) for b in res if b != "learned"}
        E["no_write_equals_B0_fixed_bitwise"] = [x for x in res["learned_no_B_write"]] == [x for x in res["B0_fixed"]]
        E["reset_control"] = {"B_changed_before_reset": bool(changed), "rerun_identical": first == again}
        S["eval"][cond] = E
        # B-level diagnostics on 5 tasks: trajectory of B, P eigenvalues, learned D vs hypergradient direction
        tr = []; c_ = Circuit(paths["learned"]); run_online(c_, tasks[0], trace=tr); P_end = c_.P_matrix(); ch = Circuit(paths["hand_outer_trained"]); trh = []; run_online(ch, tasks[0], trace=trh)
        probes[cond] = {"B_learned_traj_norm_change": [float(np.linalg.norm(b - B0.ravel())) for b in tr[9::10]], "B_hand_traj_norm_change": [float(np.linalg.norm(b - B0.ravel())) for b in trh[9::10]],
                        "P_end_eigs": np.linalg.eigvalsh(P_end).tolist(), "P_end_min_eig_ge_eps": bool(np.linalg.eigvalsh(P_end).min() >= c["eps"] - 1e-12)}
    S["walls_s_per_task"] = {k: float(np.mean(v)) for k, v in walls.items()}; S["B_diagnostics_task0"] = probes
    # rule-output comparison on identical inputs: trained vs random-init vs hand (causal level-2 change)
    rng = np.random.default_rng(seed + 123); diffs = []; cosh = []
    cl, c0, chd = Circuit(paths["learned"]), Circuit(paths["learned_random_init"]), Circuit(paths["hand_outer_trained"])
    for _ in range(50):
        Bm = B0 + rng.normal(0, 0.05, (d, d)); w, x, xv = rng.normal(size=d) * 0.5, rng.normal(size=d), rng.normal(size=d); y, yv = rng.normal(size=1), rng.normal(size=1)
        outs = []
        for cc in (cl, c0, chd): cc.commit(cc.flat(Bm)); outs.append(cc.forward(w, x, y, xv, yv)[0]["theta"] - cc.flat(Bm))
        diffs.append(float(np.abs(outs[0] - outs[1]).max())); cosh.append(float(outs[0] @ outs[2] / (np.linalg.norm(outs[0]) * np.linalg.norm(outs[2]) + 1e-300)))
    S["rule_output_probe"] = {"max_abs_dB_trained_minus_random_init": float(np.max(diffs)), "median_cos_dB_trained_vs_hand": float(np.median(cosh)),
                              "fixed_hash_trained_ne_random": S["compute"]["fixed_hash"]["learned"] != S["compute"]["fixed_hash"]["learned_random_init"]}
    # checkpoint: adapted circuit saved and reloaded
    ck = Circuit(paths["learned"]); run_online(ck, tk.make_task(*geoms[0], 990_000_000 + seed)); sp_ = os.path.join(outdir, f"ckpt_learned_adapted_seed{seed}.npz"); ck.save(paths["learned"], sp_); fr = Circuit(sp_)
    args = (np.ones(d) * 0.1, np.ones(d), np.ones(1), np.ones(d), np.zeros(1))
    S["checkpoint"] = {"theta_identical": bool(np.array_equal(fr.theta, ck.theta)), "forward_identical": bool(np.array_equal(fr.forward(*args)[0]["theta"], ck.forward(*args)[0]["theta"])),
                       "fixed_hash_equal": fr.fixed_hash() == ck.fixed_hash(), "B_differs_from_B0": bool(not np.array_equal(fr.theta, B0.ravel()))}
    S["exposure"] = {k: {kk: art[k][kk] for kk in ("labels_seen", "heldout_points_seen", "learner_steps_unrolled", "train_wall_s", "skipped_nonfinite")} for k in ("learned", "hand", "fixedP")}
    S["exposure"]["baseline_tuning_labels"] = {nm: len(g) * EVAL["n_tune"] * 200 for nm, g in EVAL["grids"].items()}
    S["train_curves"] = {k: art[k]["curve"] for k in ("learned", "hand", "fixedP")}
    return S

def main(outdir="out", trained="trained"):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter(); runs = []
    for seed in range(5):
        runs.append(seed_eval(seed, json.load(open(os.path.join(trained, f"seed{seed}.json"))), outdir)); print("seed", seed, round(time.perf_counter() - t0, 1), "s", flush=True)
    json.dump({"note": "SYNTHETIC. Levels: w (learner), B (active circuit weights), phi (protected, outer-trained offline, frozen at test).", "eval_cfg": EVAL, "runs": runs,
               "total_wall_s": time.perf_counter() - t0, "env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}},
              open(os.path.join(outdir, "results.json"), "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:])
