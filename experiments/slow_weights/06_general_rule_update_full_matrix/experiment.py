"""General update-map experiment (SYNTHETIC rotated anisotropic regression task families).
All learner and update-map arithmetic happens in compiled circuits; the runtime samples data,
calls forward(), copies proposals into w (learner) and P (the circuit's own active weights)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_general import compile_general
from circuit import Circuit

CFG = dict(d=6, spec_lo=0.1, spec_hi=2.5, noise=0.05, a0=0.05, beta=None, dmax=None, pmax=2.0,
           T=100, n_meta_tasks=60, n_tune_tasks=20, n_eval_tasks=30, n_test=200, n_val=200,
           ckpts=[10, 25, 50, 100], tune_step=50, rate_grid=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
           oracle_c_grid=[0.02, 0.05, 0.1, 0.2, 0.3], seeds=[0, 1, 2, 3, 4], diverge_mse=1e6)
SELECTED = dict(beta=0.3, dmax=0.002)          # selected by pilot.py on pilot seeds 900,901 (see pilot.json)

def rot(rng, d): q, r = np.linalg.qr(rng.normal(size=(d, d))); return q * np.sign(np.diag(r))
def family(R, spec): return {"R": R, "spec": spec, "Sigma": R @ np.diag(spec) @ R.T}
def draw(rng, fam, n, w, c):
    X = (rng.normal(size=(n, c["d"])) * np.sqrt(fam["spec"])) @ fam["R"].T
    return X, X @ w + c["noise"] * rng.normal(size=n)
def lmse(w, XY): X, Y = XY; return float(np.log10(np.mean((X @ w - Y) ** 2)))

def episode(circ, fam, seed, c, commit, data2x=False, eval_set="test"):
    """One task: w=0, T steps. Returns log10 MSE at checkpoints on the task's test (or val) set."""
    rng = np.random.default_rng(seed); w_star = rng.normal(size=c["d"])
    ev = draw(np.random.default_rng(seed + 7), fam, c["n_test"] if eval_set == "test" else c["n_val"], w_star, c)
    X, Y = draw(rng, fam, c["T"], w_star, c); Xv, Yv = draw(rng, fam, c["T"], w_star, c)
    w = np.zeros(c["d"]); out = {}; diverged = False
    for t in range(c["T"]):
        if data2x:   # data-matched baseline: the validation example is used as a 2nd TRAINING example
            for xx, yy in ((X[t], Y[t]), (Xv[t], Yv[t])):
                w = circ.forward(w, xx, yy[None], np.zeros(c["d"]), np.zeros(1))[0]["w"]
        else:
            prop, _ = circ.forward(w, X[t], Y[t:t+1], Xv[t], Yv[t:t+1]); w = prop["w"]
            if commit: circ.commit_P(prop["P"])
        if not np.isfinite(w).all() or np.abs(w).max() > 1e6: diverged = True; break
        if t + 1 in c["ckpts"]: out[t + 1] = lmse(w, ev)
    if diverged:
        for k in c["ckpts"]: out.setdefault(k, float(np.log10(c["diverge_mse"])))
    return out, diverged

def agg(rows, c):
    res = {}
    for k in c["ckpts"]:
        v = np.array([r[0][k] for r in rows])
        res[str(k)] = {"mean_log10": float(v.mean()), "median_log10": float(np.median(v)), "p90_log10": float(np.percentile(v, 90))}
    res["diverged"] = int(sum(r[1] for r in rows)); return res

def build(outdir, c, sel):
    d, P0 = c["d"], c["a0"] * np.eye(c["d"]); p = {}
    for st in ("full", "diag"):
        p[st] = os.path.join(outdir, f"circuit_{st}.npz"); compile_general(p[st], d, st, sel["beta"], sel["dmax"], c["pmax"], P0)
    return p

def meta_train(path, fam, seed, c, commit=True):
    circ = Circuit(path); h0, f0 = circ.active_hash(), circ.fixed_hash(); curve = []; div = 0
    for e in range(c["n_meta_tasks"]):
        o, dv = episode(circ, fam, seed * 1000 + e, c, commit, eval_set="val"); curve.append(o[c["tune_step"]]); div += dv
    return circ, {"meta_train_val_log10mse_at_50_first10": float(np.mean(curve[:10])), "last10": float(np.mean(curve[-10:])),
                  "diverged_episodes": div, "active_hash_changed": circ.active_hash() != h0, "fixed_hash_unchanged": circ.fixed_hash() == f0,
                  "accepted_commits": circ.commits["accepted"], "tied_ok": circ.tied_views_ok()}

def set_P(circ, M): circ.commit_P(circ.flat_from_matrix(M)); return circ

def run_seed(seed, paths, c, outdir):
    rng = np.random.default_rng(50_000 + seed); d = c["d"]
    base = np.geomspace(c["spec_lo"], c["spec_hi"], d)
    R = rot(rng, d); spec = rng.permutation(base); R_ood = rot(rng, d); spec_ood = rng.permutation(base)
    fams = {"matched": family(R, spec), "ood_rotation": family(R_ood, spec), "ood_spectrum": family(R, spec_ood)}
    S = {"seed": seed}
    t0 = time.perf_counter()
    full, S["meta_full"] = meta_train(paths["full"], fams["matched"], seed * 10 + 1, c)
    diag, S["meta_diag"] = meta_train(paths["diag"], fams["matched"], seed * 10 + 1, c)
    _, S["no_write_meta_control"] = meta_train(paths["full"], fams["matched"], seed * 10 + 1, c, commit=False)
    S["meta_time_s"] = time.perf_counter() - t0
    Pf, Pd = full.P_matrix(), diag.P_matrix()
    ck = os.path.join(outdir, f"learned_full_seed{seed}.npz"); full.save(paths["full"], ck)
    ckd = os.path.join(outdir, f"learned_diag_seed{seed}.npz"); diag.save(paths["diag"], ckd)
    # ---- tuning on TRAIN-split tasks of the matched family (validation sets), never on eval tasks
    tune = lambda mk: float(np.mean([episode(mk(), fams["matched"], seed * 1000 + 500 + k, c, False, eval_set="val")[0][c["tune_step"]] for k in range(c["n_tune_tasks"])]))
    scores = {r: tune(lambda r=r: set_P(Circuit(paths["diag"]), r * np.eye(d))) for r in c["rate_grid"]}
    r_best = min(scores, key=scores.get)
    scores2 = {r: float(np.mean([episode(set_P(Circuit(paths["diag"]), r * np.eye(d)), fams["matched"], seed * 1000 + 500 + k, c, False, True, "val")[0][c["tune_step"]] for k in range(c["n_tune_tasks"])])) for r in c["rate_grid"]}
    r_best2 = min(scores2, key=scores2.get)
    Sinv = np.linalg.inv(fams["matched"]["Sigma"])
    oscores = {cc: tune(lambda cc=cc: set_P(Circuit(paths["full"]), cc * Sinv)) for cc in c["oracle_c_grid"]}
    c_best = min(oscores, key=oscores.get)
    S["tuning"] = {"scalar_scores": scores, "scalar_best": r_best, "scalar_data2x_scores": scores2, "scalar_data2x_best": r_best2,
                   "oracle_c_scores": oscores, "oracle_c_best": c_best}
    # ---- update-map diagnostics
    off = Pf - np.diag(np.diag(Pf)); cos = lambda A, B: float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B)))
    S["P_diagnostics"] = {"P_full": Pf.tolist(), "P_diag": np.diag(Pd).tolist(),
                          "offdiag_to_diag_fro_ratio": float(np.linalg.norm(off) / np.linalg.norm(np.diag(np.diag(Pf)))),
                          "asymmetry": float(np.linalg.norm(Pf - Pf.T) / np.linalg.norm(Pf)),
                          "min_eig_sym_part": float(np.linalg.eigvalsh((Pf + Pf.T) / 2).min()),
                          "cos_Pfull_SigmaInv": cos(Pf, Sinv), "cos_Pdiag_SigmaInv": cos(Pd, Sinv),
                          "cos_offdiag_vs_SigmaInv_offdiag": cos(off, Sinv - np.diag(np.diag(Sinv))),
                          "cos_P0_SigmaInv": cos(np.eye(d), Sinv), "entries_at_clip_bound": int((np.abs(Pf) >= c["pmax"] - 1e-12).sum())}
    # probe: identical gradient through learned vs initial map
    pr = Circuit(ck); w, x = np.zeros(d), np.eye(d)[0]; y = np.array([-1.0])   # g = (0 - (-1)) e0 = e0
    dw_learned = pr.forward(w, x, y, np.zeros(d), np.zeros(1))[0]["w"] - w
    dw_P0 = set_P(Circuit(paths["full"]), c["a0"] * np.eye(d)).forward(w, x, y, np.zeros(d), np.zeros(1))[0]["w"] - w
    S["probe_g_e0"] = {"dw_learned": dw_learned.tolist(), "equals_minus_P_col0": bool(np.allclose(dw_learned, -Pf[:, 0], atol=1e-15, rtol=0)),
                       "cross_coordinate_norm_learned": float(np.linalg.norm(dw_learned[1:])), "cross_coordinate_norm_P0": float(np.linalg.norm(dw_P0[1:]))}
    # ---- checkpoint / reset controls
    fresh = Circuit(ck)
    S["checkpoint"] = {"P_identical": bool(np.array_equal(fresh.P, full.P)), "fixed_hash_equals_compiled": fresh.fixed_hash() == Circuit(paths["full"]).fixed_hash(),
                       "compiled_file_still_P0": bool(np.array_equal(Circuit(paths["full"]).P_matrix(), c["a0"] * np.eye(d)))}
    # ---- held-out evaluation (eval tasks never used for tuning or pilot)
    arms = {
        "P0_initial": lambda: (set_P(Circuit(paths["full"]), c["a0"] * np.eye(d)), False, False),
        "scalar_best_tuned": lambda: (set_P(Circuit(paths["diag"]), r_best * np.eye(d)), False, False),
        "scalar_best_data2x": lambda: (set_P(Circuit(paths["diag"]), r_best2 * np.eye(d)), False, True),
        "diag_meta_frozen": lambda: (Circuit(ckd), False, False),
        "full_meta_frozen": lambda: (Circuit(ck), False, False),
        "full_meta_offdiag_ablated": lambda: (set_P(Circuit(paths["full"]), np.diag(np.diag(Pf))), False, False),
        "full_meta_online": lambda: (Circuit(ck), True, False),
        "full_P0_online_no_metatrain": lambda: (set_P(Circuit(paths["full"]), c["a0"] * np.eye(d)), True, False),
        "reset_learned_to_P0": lambda: (set_P(Circuit(ck), c["a0"] * np.eye(d)), False, False),
    }
    S["eval"] = {}; per_task = {}
    t1 = time.perf_counter()
    for cond, fam in fams.items():
        Sinv_t = np.linalg.inv(fam["Sigma"])
        arms_c = dict(arms, oracle_privileged=lambda Sinv_t=Sinv_t: (set_P(Circuit(paths["full"]), c_best * Sinv_t), False, False))
        S["eval"][cond] = {}; per_task[cond] = {}
        for name, mk in arms_c.items():
            rows = []
            for k in range(c["n_eval_tasks"]):
                circ, commit, d2 = mk()                      # fresh instance per task (online arms restart from their start map)
                rows.append(episode(circ, fam, seed * 1000 + 800 + k + 100 * list(fams).index(cond), c, commit, d2))
            S["eval"][cond][name] = agg(rows, c); per_task[cond][name] = [r[0][c["tune_step"]] for r in rows]
        pt = per_task[cond]
        S["eval"][cond]["paired_at_50"] = {
            "full_frozen_beats_scalar_best_frac": float(np.mean(np.array(pt["full_meta_frozen"]) < np.array(pt["scalar_best_tuned"]))),
            "full_frozen_beats_diag_frozen_frac": float(np.mean(np.array(pt["full_meta_frozen"]) < np.array(pt["diag_meta_frozen"]))),
            "full_frozen_beats_offdiag_ablated_frac": float(np.mean(np.array(pt["full_meta_frozen"]) < np.array(pt["full_meta_offdiag_ablated"]))),
            "full_online_beats_full_frozen_frac": float(np.mean(np.array(pt["full_meta_online"]) < np.array(pt["full_meta_frozen"]))),
            "reset_identical_to_P0": pt["reset_learned_to_P0"] == pt["P0_initial"]}
    S["eval_time_s"] = time.perf_counter() - t1
    return S

def main(outdir, c=CFG, sel=SELECTED):
    os.makedirs(outdir, exist_ok=True); c = dict(c, **sel); t0 = time.perf_counter(); paths = build(outdir, c, sel)
    runs = []
    for s in c["seeds"]:
        runs.append(run_seed(s, paths, c, outdir)); print("seed", s, "done", round(time.perf_counter() - t0, 1), "s", flush=True)
    res = {"note": "SYNTHETIC task families; P = circuit's own active update-map weights", "config": c, "runs": runs,
           "manifest_full": Circuit(paths["full"]).man, "total_wall_s": time.perf_counter() - t0,
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1); return res

if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out"); print("total_wall_s", round(r["total_wall_s"], 2))
