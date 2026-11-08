"""SPD self-rule experiment (SYNTHETIC rotated anisotropic regression). Circuit arms: all learner and
update-map arithmetic inside compiled circuits, runtime copy-only commits. Baseline optimizers in baselines.py.
EQUAL TEST BUDGET: every arm sees the same 200 labeled examples per held-out task."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_general import compile_general
from compile_spd import compile_spd
from circuit import Circuit
from baselines import NLMS, Adam

CFG = dict(d=6, spec_lo=0.1, spec_hi=2.5, noise=0.05, a0=0.05, T=100, n_meta_tasks=60, n_tune_tasks=20, n_eval_tasks=30,
           n_test=200, n_val=200, label_ckpts=[50, 100, 200], tune_labels=100, seeds=[0, 1, 2, 3, 4], diverge_log10=6.0,
           spd=dict(beta=None, dmax=None, bmax=1.0, eps=0.01, b0=0.2),          # P0 = b0^2 I + eps I = 0.05 I
           general=dict(beta=0.3, dmax=0.002, pmax=2.0),                         # previous pilot selection, reused unchanged
           rate_grid=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5], nlms_grid=[0.05, 0.1, 0.2, 0.5, 1.0], adam_grid=[0.003, 0.01, 0.03, 0.1, 0.3],
           oracle_c_grid=[0.02, 0.05, 0.1, 0.2, 0.3])
SELECTED_SPD = dict(beta=0.3, dmax=0.005)     # default only; __main__ reads the selection from pilot_out/pilot.json

def rot(rng, d): q, r = np.linalg.qr(rng.normal(size=(d, d))); return q * np.sign(np.diag(r))
def family(R, spec): return {"R": R, "spec": spec, "Sigma": R @ np.diag(spec) @ R.T}
def draw(rng, fam, n, w, c):
    X = (rng.normal(size=(n, c["d"])) * np.sqrt(fam["spec"])) @ fam["R"].T; return X, X @ w + c["noise"] * rng.normal(size=n)
def lmse(w, XY): X, Y = XY; return float(np.log10(np.mean((X @ w - Y) ** 2)))

def task_data(fam, seed, c, eval_set):
    rng = np.random.default_rng(seed); w_star = rng.normal(size=c["d"])
    ev = draw(np.random.default_rng(seed + 7), fam, c["n_test"] if eval_set == "test" else c["n_val"], w_star, c)
    X, Y = draw(rng, fam, c["T"], w_star, c); Xv, Yv = draw(rng, fam, c["T"], w_star, c)
    return X, Y, Xv, Yv, ev

def run_task(arm, fam, seed, c, eval_set="test"):
    """arm: ('circuit_frozen', circ) | ('circuit_meta', circ) | ('opt', make_fn). Returns log10 MSE at label checkpoints."""
    X, Y, Xv, Yv, ev = task_data(fam, seed, c, eval_set); d = c["d"]; out = {}; w = np.zeros(d); kind, obj = arm; div = False
    if kind == "circuit_meta":          # 1 train + 1 validation label per step: learner trains on train labels only
        for t in range(c["T"]):
            prop, _ = obj.forward(w, X[t], Y[t:t+1], Xv[t], Yv[t:t+1]); w = prop["w"]; obj.commit(prop["theta"])
            if not np.isfinite(w).all() or np.abs(w).max() > 1e6: div = True; break
            if 2 * (t + 1) in c["label_ckpts"]: out[2 * (t + 1)] = lmse(w, ev)
    else:                               # all 200 labels used as training examples, in a fixed interleaved order
        seq = [(X[t], Y[t]) for t in range(c["T"])]; seqv = [(Xv[t], Yv[t]) for t in range(c["T"])]
        order = [p for t in range(c["T"]) for p in (seq[t], seqv[t])]; opt = obj(d) if kind == "opt" else None
        z, z1 = np.zeros(d), np.zeros(1)
        for n_, (xx, yy) in enumerate(order):
            if kind == "opt": opt.step(xx, yy); w = opt.w
            else: w = obj.forward(w, xx, np.array([yy]), z, z1)[0]["w"]
            if not np.isfinite(w).all() or np.abs(w).max() > 1e6: div = True; break
            if n_ + 1 in c["label_ckpts"]: out[n_ + 1] = lmse(w, ev)
    for k in c["label_ckpts"]: out.setdefault(k, c["diverge_log10"])
    return out, div

def meta_train(path, fam, seed, c, commit=True):
    circ = Circuit(path); h0, f0 = circ.active_hash(), circ.fixed_hash(); vals = []; div = 0
    for e in range(c["n_meta_tasks"]):
        X, Y, Xv, Yv, ev = task_data(fam, seed * 1000 + e, c, "val"); w = np.zeros(c["d"])
        for t in range(c["T"]):
            prop, _ = circ.forward(w, X[t], Y[t:t+1], Xv[t], Yv[t:t+1]); w = prop["w"]
            if commit: circ.commit(prop["theta"])
            if not np.isfinite(w).all() or np.abs(w).max() > 1e6: div += 1; break
        vals.append(lmse(w, ev) if np.isfinite(w).all() else c["diverge_log10"])
    return circ, {"val_log10mse_end_first10": float(np.mean(vals[:10])), "last10": float(np.mean(vals[-10:])), "diverged_episodes": div,
                  "active_hash_changed": circ.active_hash() != h0, "fixed_hash_unchanged": circ.fixed_hash() == f0,
                  "accepted_commits": circ.commits["accepted"], "tied_ok": circ.tied_views_ok()}

def build(outdir, c, sel):
    d = c["d"]; P0 = c["a0"] * np.eye(d); g = c["general"]; s = dict(c["spd"], **sel); p = {}
    p["spd"] = os.path.join(outdir, "circuit_spd.npz"); compile_spd(p["spd"], d, s["beta"], s["dmax"], s["bmax"], s["eps"], s["b0"] * np.eye(d))
    p["full"] = os.path.join(outdir, "circuit_general_full.npz"); compile_general(p["full"], d, "full", g["beta"], g["dmax"], g["pmax"], P0)
    p["full_hm"] = os.path.join(outdir, "circuit_general_full_spdhyper.npz"); compile_general(p["full_hm"], d, "full", s["beta"], s["dmax"], g["pmax"], P0)
    p["diag"] = os.path.join(outdir, "circuit_diag.npz"); compile_general(p["diag"], d, "diag", g["beta"], g["dmax"], g["pmax"], P0)
    return p

def withP(path, M): c_ = Circuit(path); c_.commit(c_.flat(M)); return c_

def run_seed(seed, paths, c, outdir):
    rng = np.random.default_rng(50_000 + seed); d = c["d"]; base = np.geomspace(c["spec_lo"], c["spec_hi"], d)
    R = rot(rng, d); spec = rng.permutation(base); R_ood = rot(rng, d); spec_ood = rng.permutation(base)
    fams = {"matched": family(R, spec), "ood_rotation": family(R_ood, spec), "ood_spectrum": family(R, spec_ood)}
    S = {"seed": seed}; t0 = time.perf_counter(); mt = fams["matched"]; ms = seed * 10 + 1
    spd, S["meta_spd"] = meta_train(paths["spd"], mt, ms, c)
    gen, S["meta_general"] = meta_train(paths["full"], mt, ms, c)
    dia, S["meta_diag"] = meta_train(paths["diag"], mt, ms, c)
    ghm, S["meta_general_spdhyper"] = meta_train(paths["full_hm"], mt, ms, c)
    _, S["no_write_spd_control"] = meta_train(paths["spd"], mt, ms, c, commit=False)
    S["meta_time_s"] = time.perf_counter() - t0
    cks = {k: os.path.join(outdir, f"learned_{k}_seed{seed}.npz") for k in ("spd", "general", "diag", "general_spdhyper")}
    spd.save(paths["spd"], cks["spd"]); gen.save(paths["full"], cks["general"]); dia.save(paths["diag"], cks["diag"]); ghm.save(paths["full_hm"], cks["general_spdhyper"])
    Pspd, Pgen = spd.P_matrix(), gen.P_matrix()
    # ---- tuning: train-split tasks of the matched family, validation sets, at tune_labels (never held-out tasks)
    t1 = time.perf_counter()
    def tune(mk_arm): return float(np.mean([run_task(mk_arm(), mt, seed * 1000 + 500 + k, c, "val")[0][c["tune_labels"]] for k in range(c["n_tune_tasks"])]))
    sc = {r: tune(lambda r=r: ("circuit_frozen", withP(paths["diag"], r * np.eye(d)))) for r in c["rate_grid"]}
    nl = {m: tune(lambda m=m: ("opt", lambda dd, m=m: NLMS(dd, m))) for m in c["nlms_grid"]}
    ad = {l: tune(lambda l=l: ("opt", lambda dd, l=l: Adam(dd, l))) for l in c["adam_grid"]}
    Sinv = np.linalg.inv(mt["Sigma"]); oc = {q: tune(lambda q=q: ("circuit_frozen", withP(paths["full"], q * Sinv))) for q in c["oracle_c_grid"]}
    rb, nb, ab, cb = min(sc, key=sc.get), min(nl, key=nl.get), min(ad, key=ad.get), min(oc, key=oc.get)
    strongest = min([("scalar_sgd_tuned", sc[rb]), ("nlms_tuned", nl[nb]), ("adam_tuned", ad[ab])], key=lambda q: q[1])[0]
    S["tuning"] = {"scalar": sc, "nlms": nl, "adam": ad, "oracle_c": oc, "best": {"scalar": rb, "nlms": nb, "adam": ab, "oracle_c": cb},
                   "strongest_ordinary_baseline_by_train_tuning": strongest, "time_s": time.perf_counter() - t1}
    # ---- diagnostics of the learned SPD map
    ev = np.linalg.eigvalsh(Pspd); off = Pspd - np.diag(np.diag(Pspd)); cos = lambda A, B: float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B)))
    S["spd_diagnostics"] = {"P": Pspd.tolist(), "B": spd.theta_matrix().tolist(), "eig_min": float(ev.min()), "eig_max": float(ev.max()),
                            "eig_min_ge_eps": bool(ev.min() >= c["spd"]["eps"] - 1e-12), "symmetric_err": float(np.abs(Pspd - Pspd.T).max()),
                            "cond": float(ev.max() / ev.min()), "offdiag_to_diag_fro": float(np.linalg.norm(off) / np.linalg.norm(np.diag(np.diag(Pspd)))),
                            "cos_P_SigmaInv": cos(Pspd, Sinv), "cos_offdiag_SigmaInv_offdiag": cos(off, Sinv - np.diag(np.diag(Sinv))),
                            "B_entries_at_bmax": int((np.abs(spd.theta) >= c["spd"]["bmax"] - 1e-12).sum()),
                            "general_P_min_eig_sym": float(np.linalg.eigvalsh((Pgen + Pgen.T) / 2).min()),
                            "general_spdhyper_P_min_eig_sym": float(np.linalg.eigvalsh((ghm.P_matrix() + ghm.P_matrix().T) / 2).min()),
                            "general_P_asym_fro": float(np.linalg.norm(Pgen - Pgen.T))}
    pr = Circuit(cks["spd"]); w0 = np.zeros(d)
    dw = pr.forward(w0, np.eye(d)[0], np.array([-1.0]), np.zeros(d), np.zeros(1))[0]["w"]
    dw0 = Circuit(paths["spd"]).forward(w0, np.eye(d)[0], np.array([-1.0]), np.zeros(d), np.zeros(1))[0]["w"]
    S["probe_g_e0"] = {"equals_minus_P_col0": bool(np.allclose(dw, -Pspd[:, 0], atol=1e-14, rtol=0)), "dw_changed_vs_B0": bool(not np.array_equal(dw, dw0)),
                       "cross_coordinate_norm_learned": float(np.linalg.norm(dw[1:])), "cross_coordinate_norm_B0": float(np.linalg.norm(dw0[1:]))}
    fr = Circuit(cks["spd"])
    S["checkpoint"] = {"theta_identical": bool(np.array_equal(fr.theta, spd.theta)), "fixed_hash_equals_compiled": fr.fixed_hash() == Circuit(paths["spd"]).fixed_hash(),
                       "compiled_file_still_B0": bool(np.array_equal(Circuit(paths["spd"]).theta_matrix(), c["spd"]["b0"] * np.eye(d))), "tied_blocks": fr.n_tied_blocks()}
    # ---- held-out evaluation, equal 200-label budget
    def reset_spd(): x_ = Circuit(cks["spd"]); x_.commit(x_.flat(c["spd"]["b0"] * np.eye(d))); return x_
    arms = {"P0_initial": lambda: ("circuit_frozen", withP(paths["diag"], c["a0"] * np.eye(d))),
            "scalar_sgd_tuned": lambda: ("circuit_frozen", withP(paths["diag"], rb * np.eye(d))),
            "nlms_tuned": lambda: ("opt", lambda dd: NLMS(dd, nb)), "adam_tuned": lambda: ("opt", lambda dd: Adam(dd, ab)),
            "diag_meta_frozen": lambda: ("circuit_frozen", Circuit(cks["diag"])),
            "general_meta_frozen": lambda: ("circuit_frozen", Circuit(cks["general"])),
            "general_meta_frozen_spdhyper": lambda: ("circuit_frozen", Circuit(cks["general_spdhyper"])),
            "spd_meta_frozen": lambda: ("circuit_frozen", Circuit(cks["spd"])),
            "spd_offdiag_ablated_frozen": lambda: ("circuit_frozen", withP(paths["full"], np.diag(np.diag(Pspd)))),
            "spd_meta_online": lambda: ("circuit_meta", Circuit(cks["spd"])),
            "spd_B0_online_no_metatrain": lambda: ("circuit_meta", Circuit(paths["spd"])),
            "spd_B0_frozen": lambda: ("circuit_frozen", Circuit(paths["spd"])),
            "spd_reset_to_B0_frozen": lambda: ("circuit_frozen", reset_spd())}
    S["eval"] = {}; t2 = time.perf_counter()
    for ci, (cond, fam) in enumerate(fams.items()):
        Sinv_t = np.linalg.inv(fam["Sigma"])
        arms_c = dict(arms, oracle_privileged=lambda Sinv_t=Sinv_t: ("circuit_frozen", withP(paths["full"], cb * Sinv_t)))
        per = {}; S["eval"][cond] = {}
        for name, mk in arms_c.items():
            rows = [run_task(mk(), fam, seed * 1000 + 800 + 100 * ci + k, c) for k in range(c["n_eval_tasks"])]
            per[name] = rows
            S["eval"][cond][name] = {str(L): {"mean": float(np.mean([r[0][L] for r in rows])), "median": float(np.median([r[0][L] for r in rows])),
                                              "p90": float(np.percentile([r[0][L] for r in rows], 90))} for L in c["label_ckpts"]}
            S["eval"][cond][name]["diverged"] = int(sum(r[1] for r in rows))
        v = lambda a, L=200: np.array([r[0][L] for r in per[a]])
        S["eval"][cond]["paired"] = {f"spd_frozen_beats_{b}_frac@{L}": float(np.mean(v("spd_meta_frozen", L) < v(b, L)))
                                     for b in ("scalar_sgd_tuned", strongest, "general_meta_frozen", "general_meta_frozen_spdhyper", "diag_meta_frozen", "spd_offdiag_ablated_frozen", "spd_meta_online") for L in (100, 200)}
        S["eval"][cond]["reset_equals_B0_bitwise"] = [r[0] for r in per["spd_reset_to_B0_frozen"]] == [r[0] for r in per["spd_B0_frozen"]]
    S["eval_time_s"] = time.perf_counter() - t2
    return S

def main(outdir, c=CFG, sel=SELECTED_SPD):
    os.makedirs(outdir, exist_ok=True); c = json.loads(json.dumps(c)); c["spd"].update(sel); t0 = time.perf_counter(); paths = build(outdir, c, sel); runs = []
    for s in c["seeds"]:
        runs.append(run_seed(s, paths, c, outdir)); print("seed", s, "done", round(time.perf_counter() - t0, 1), "s", flush=True)
    res = {"note": "SYNTHETIC; theta = circuit's own active update weights (B for SPD)", "config": c, "runs": runs, "total_wall_s": time.perf_counter() - t0,
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1); return res

if __name__ == "__main__":
    pj = sys.argv[2] if len(sys.argv) > 2 else "pilot_out/pilot.json"; sel = json.load(open(pj))["selected"]
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out", sel={"beta": sel["beta"], "dmax": sel["dmax"]}); print("total_wall_s", round(r["total_wall_s"], 2))
