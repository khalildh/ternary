"""OFFICIAL EVALUATION (Mac, NumPy/SciPy only, single thread). Every circuit arm runs the SERIALIZED circuit through the generic
ReGLU evaluator; commits are validate + np.copyto of the circuit's own output. The only NumPy optimizer that touches phi is the
explicitly EXTERNAL arm 'external_adam_phi' (control). SGD/NLMS/Adam on w are plain NumPy baselines. Eval tasks never tuned on."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
import tasks as tk
from compile_rst import compile_rst, circuit_macs
from circuit_rst import Circuit
from baselines import NLMS, Adam, SGD, FLOPS_PER_UPDATE, ols
EVAL = dict(n_eval=30, n_tune=20, n_streams=4, stream_len=10, conds=["matched", "ood_rotation", "ood_spectrum"], report=[50, 100, 200], diverge=6.0,
            grids={"SGD": [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], "NLMS": [0.05, 0.1, 0.2, 0.5, 1.0], "Adam": [0.003, 0.01, 0.03, 0.1, 0.3], "ext_adam_phi": [1e-4, 3e-4, 1e-3, 3e-3]}, max_passes=100)
LAB = [20, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200]; Z = np.zeros(tk.D); Z1 = np.zeros(1)
def lm(w, t):
    v = float(np.log10(np.mean((t["Xe"] @ w - t["Ye"]) ** 2))) if np.all(np.isfinite(w)) else np.inf
    return min(v, EVAL["diverge"]) if np.isfinite(v) else EVAL["diverge"]
class ExtAdam:
    """EXTERNAL NumPy optimizer writing phi from the circuit's hypergradient read (ordinary online meta-learning control)."""
    def __init__(self, n, lr, pmax): self.lr, self.pmax, self.m, self.v, self.t = lr, pmax, np.zeros(n), np.zeros(n), 0
    def __call__(self, phi, g):
        self.t += 1; self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        return np.clip(phi - self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8), -self.pmax, self.pmax)
def run_online(c, t, commit=True, ext=None, stats=None):
    """1 train + 1 validation label per step (labels consumed = 2*step). w update sees only the train label."""
    w = np.zeros(tk.D); out = {}
    for k in range(tk.T):
        pr, rd = c.forward(w, t["X"][k], t["Y"][k:k+1], t["Xv"][k], t["Yv"][k:k+1]); w = pr["w"]
        if ext is not None: c.commit(ext(c.theta.copy(), rd["H"]))
        elif commit: c.commit(pr["theta"])
        if stats is not None: stats.append(rd["dphi"])
        if 2 * (k + 1) in LAB: out[2 * (k + 1)] = lm(w, t)
    return out
def seq200(t): return [(p[0], p[1]) for k in range(tk.T) for p in ((t["X"][k], t["Y"][k]), (t["Xv"][k], t["Yv"][k]))]
def run_train200(c, t):
    """frozen circuit fed all 200 labels as TRAIN examples (validation input zero => no phi signal; phi not committed)."""
    w = np.zeros(tk.D); out = {}
    for n, (x, y) in enumerate(seq200(t)):
        w = c.forward(w, x, np.array([y]), Z, Z1)[0]["w"]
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
    for L in EVAL["report"]:
        o = mk(tk.D)
        for _ in range(passes):
            for x, y in s[:L]: o.step(x, y)
        out[L] = lm(o.w, t)
    return out
def run_ols(t):
    s = seq200(t); X = np.array([a for a, _ in s]); Y = np.array([b for _, b in s]); return {L: lm(ols(X[:L], Y[:L]), t) for L in EVAL["report"]}
auc1 = lambda r: float(np.mean([r[l] for l in EVAL["report"]]))

def seed_eval(seed, art, outdir):
    cfg = art["cfg"]; dmax = art["selected"]["rec"]["dmax"]; pmax = cfg["pmax"]; d = tk.D
    geoms = [(np.array(g["R"]), np.array(g["spec"])) for g in art["train_geometries"]]
    PH = {"pre": np.array(art["rec"]["phi0"]), "frz": np.array(art["frz"]["phi0"]), "init": np.array(art["rec"]["phi_init"]), "rand": np.array(art["random_phi"])}
    paths = {}
    for nm, ph in PH.items():
        for mode in ("rec", "none"):
            p = os.path.join(outdir, f"circuit_{mode}_{nm}_seed{seed}.npz"); compile_rst(p, d, mode, ph, dmax, pmax); paths[f"{mode}_{nm}"] = p
    p = os.path.join(outdir, f"circuit_fixed_self_pre_seed{seed}.npz"); compile_rst(p, d, "fixed_self", PH["pre"], dmax, pmax); paths["fixed_self_pre"] = p
    C = lambda k: Circuit(paths[k])
    S = {"seed": seed, "dmax": dmax, "pmax": pmax, "phi0": {k: v.tolist() for k, v in PH.items()}}
    S["compute"] = {"macs_per_call": {k: circuit_macs(C(k)) for k in paths}, "fixed_hash": {k: C(k).fixed_hash() for k in paths}}
    tune = [tk.make_task(*geoms[k % len(geoms)], 970_000_000 + seed * 100 + k) for k in range(EVAL["n_tune"])]
    mk = {"SGD": SGD, "NLMS": NLMS, "Adam": Adam}; best, tun = {}, {}
    for nm in ("SGD", "NLMS", "Adam"):
        sc = {g: float(np.mean([auc1(run_opt(lambda dd, g=g: mk[nm](dd, g), t)) for t in tune])) for g in EVAL["grids"][nm]}; tun[nm] = sc; best[nm] = min(sc, key=sc.get)
    sc = {g: float(np.mean([auc1(run_online(C("none_pre"), t, ext=ExtAdam(len(PH["pre"]), g, pmax))) for t in tune])) for g in EVAL["grids"]["ext_adam_phi"]}; tun["ext_adam_phi"] = sc; best["ext_adam_phi"] = min(sc, key=sc.get)
    S["tuning"] = {"scores": tun, "best": best}
    macs = S["compute"]["macs_per_call"]["rec_pre"] * tk.T; passes = int(min(EVAL["max_passes"], max(1, round(macs / (FLOPS_PER_UPDATE["NLMS"] * 200)))))
    S["compute"].update({"rec_macs_per_task": macs, "nlms_multipass_passes": passes, "nlms_multipass_flops_per_task": passes * 200 * FLOPS_PER_UPDATE["NLMS"], "ols_flops_per_task_approx": 200 * d * d + d ** 3})
    S["eval"], walls, S["self_update_stats"] = {}, {}, {}
    for ci, cond in enumerate(EVAL["conds"]):
        egs = tk.eval_geometries(seed, geoms, cond, EVAL["n_eval"]); tasks = [tk.make_task(R, s, 5_000_000 + seed * 10_000 + 1000 * ci + k) for k, (R, s) in enumerate(egs)]
        res = {}; dstats = []
        def timed(name, fn):
            t0 = time.perf_counter(); r = [fn(t) for t in tasks]; walls.setdefault(name, []).append((time.perf_counter() - t0) / len(tasks)); res[name] = r
        timed("rec_pretrained", lambda t: run_online(C("rec_pre"), t, stats=dstats))
        timed("rec_pretrained_discard", lambda t: run_online(C("rec_pre"), t, commit=False))
        timed("frozen_pretrained", lambda t: run_online(C("none_pre"), t, commit=False))
        timed("frozen_pretrained_200train", lambda t: run_train200(C("none_pre"), t))
        timed("fixed_self_updater_pretrained", lambda t: run_online(C("fixed_self_pre"), t))
        timed("external_adam_phi_pretrained", lambda t: run_online(C("none_pre"), t, ext=ExtAdam(len(PH["pre"]), best["ext_adam_phi"], pmax)))
        timed("frzlearned_frozen", lambda t: run_online(C("none_frz"), t, commit=False))
        timed("frzlearned_frozen_200train", lambda t: run_train200(C("none_frz"), t))
        timed("frzlearned_rec", lambda t: run_online(C("rec_frz"), t))
        for nm in ("init", "rand"):
            timed(f"{nm}U_rec", lambda t, nm=nm: run_online(C(f"rec_{nm}"), t)); timed(f"{nm}U_frozen", lambda t, nm=nm: run_online(C(f"none_{nm}"), t, commit=False))
        for nm in ("SGD", "NLMS", "Adam"): timed(f"{nm}_tuned", lambda t, nm=nm: run_opt(lambda dd: mk[nm](dd, best[nm]), t))
        timed(f"NLMS_tuned_{passes}pass_compute_ref", lambda t: run_opt(lambda dd: NLMS(dd, best["NLMS"]), t, passes))
        timed("OLS_200_reference", run_ols)
        E = {}
        for nm, r in res.items():
            E[nm] = {"curve_mean": {str(l): float(np.mean([x[l] for x in r])) for l in LAB if l in r[0]}, "report_mean": {str(l): float(np.mean([x[l] for x in r])) for l in EVAL["report"]},
                     "auc_mean": float(np.mean([auc1(x) for x in r])), "diverged": int(sum(x[200] >= EVAL["diverge"] for x in r))}
        A_ = {nm: np.array([auc1(x) for x in r]) for nm, r in res.items()}
        E["paired_rec_pretrained_beats"] = {b: float(np.mean(A_["rec_pretrained"] < A_[b])) for b in res if b != "rec_pretrained"}
        E["paired_diff_rec_minus"] = {b: float(np.mean(A_["rec_pretrained"] - A_[b])) for b in ("frozen_pretrained", "frozen_pretrained_200train", "fixed_self_updater_pretrained", "external_adam_phi_pretrained", "frzlearned_frozen", "frzlearned_frozen_200train")}
        E["discard_equals_frozen_bitwise"] = res["rec_pretrained_discard"] == res["frozen_pretrained"]
        dd = np.array(dstats); S["self_update_stats"][cond] = {"mean_abs_dphi_proposal": float(np.abs(dd).mean()), "frac_entries_clipped": float(np.mean(np.abs(dd) > dmax)),
                                                               "frac_steps_any_nonzero": float(np.mean(np.abs(dd).max(1) > 0))}
        # lifelong streams: phi carried across tasks (w reset each task); recursion depth up to stream_len*T generations
        st = {"rec_carry": [], "external_adam_carry": [], "frozen": [], "rec_reset": [], "phi_drift_rec_carry": [], "phi_drift_ext_carry": []}
        for si in range(EVAL["n_streams"]):
            sg = tk.eval_geometries(seed + 50 + si, geoms, cond, EVAL["stream_len"]); stasks = [tk.make_task(R, s, 6_000_000 + seed * 10_000 + 1000 * ci + 10 * si + j) for j, (R, s) in enumerate(sg)]
            cr, ce, ex = C("rec_pre"), C("none_pre"), ExtAdam(len(PH["pre"]), best["ext_adam_phi"], pmax); a = {k: [] for k in ("rec_carry", "external_adam_carry", "frozen", "rec_reset")}
            for t in stasks:
                a["rec_carry"].append(auc1(run_online(cr, t))); a["external_adam_carry"].append(auc1(run_online(ce, t, ext=ex)))
                a["frozen"].append(auc1(run_online(C("none_pre"), t, commit=False))); a["rec_reset"].append(auc1(run_online(C("rec_pre"), t)))
            for k in a: st[k].append(a[k])
            st["phi_drift_rec_carry"].append(float(np.abs(cr.theta - PH["pre"]).max())); st["phi_drift_ext_carry"].append(float(np.abs(ce.theta - PH["pre"]).max()))
        st["generations_rec_carry_per_stream"] = cr.commits["accepted"]
        st["by_position_mean"] = {k: np.mean(st[k], 0).tolist() for k in ("rec_carry", "external_adam_carry", "frozen", "rec_reset")}
        st["last5_mean"] = {k: float(np.mean(np.array(st[k])[:, 5:])) for k in ("rec_carry", "external_adam_carry", "frozen", "rec_reset")}
        st["diverged_tasks"] = {k: int(np.sum(np.array(st[k]) >= EVAL["diverge"] - 1e-9)) for k in ("rec_carry", "external_adam_carry", "frozen", "rec_reset")}
        E["streams"] = st; S["eval"][cond] = E
    S["walls_s_per_task"] = {k: float(np.mean(v)) for k, v in walls.items()}
    S["causal"] = causal(seed, geoms, paths, PH, dmax, pmax, outdir)
    S["exposure"] = {k: {kk: art[k][kk] for kk in ("labels_seen", "heldout_points_seen", "learner_steps_unrolled", "train_wall_s", "skipped_nonfinite")} for k in ("rec", "frz")}
    S["exposure"]["tuning_labels"] = {nm: len(g) * EVAL["n_tune"] * 200 for nm, g in EVAL["grids"].items()}
    S["train_curves"] = {k: art[k]["curve"] for k in ("rec", "frz")}
    return S

def causal(seed, geoms, paths, PH, dmax, pmax, outdir):
    t = tk.make_task(*geoms[0], 990_000_000 + seed); c = Circuit(paths["rec_pre"]); w = np.zeros(tk.D); gens = []
    for n in range(1, 6):
        phi_prev = c.theta.copy(); args = (w, t["X"][n - 1], t["Y"][n - 1:n], t["Xv"][n - 1], t["Yv"][n - 1:n])
        pr, rd = c.forward(*args)
        cf = Circuit(paths["fixed_self_pre"]); cf.commit(np.concatenate([phi_prev, PH["pre"]])); pcf, rcf = cf.forward(*args)   # same state, self-update weights = phi0
        gens.append({"gen": n, "phi_change_norm": float(np.abs(pr["theta"] - phi_prev).max()), "dw_equal_vs_cf": bool(np.array_equal(pr["w"], pcf["w"])),
                     "H_equal_vs_cf": bool(np.array_equal(rd["H"], rcf["H"])), "max_abs_phi_next_minus_cf": float(np.abs(pr["theta"] - pcf["theta"][:len(phi_prev)]).max()),
                     "max_abs_dphi_minus_cf": float(np.abs(rd["dphi"] - rcf["dphi"]).max()), "phi_prev_minus_phi0": float(np.abs(phi_prev - PH["pre"]).max())})
        c.commit(pr["theta"]); w = pr["w"]
    c2 = Circuit(paths["rec_pre"]); run_online(c2, t); phiT = c2.theta.copy()
    rng = np.random.default_rng(seed + 321); same = []
    for _ in range(20):
        a = (rng.normal(size=tk.D) * 0.5, rng.normal(size=tk.D), rng.normal(size=1), rng.normal(size=tk.D), rng.normal(size=1))
        c0 = Circuit(paths["rec_pre"]); o0 = c0.forward(*a); c1 = Circuit(paths["rec_pre"]); c1.commit(phiT); o1 = c1.forward(*a)
        same.append((float(np.abs(o0[1]["dw"] - o1[1]["dw"]).max()), float(np.abs(o0[1]["dphi"] - o1[1]["dphi"]).max())))
    first = run_online(Circuit(paths["rec_pre"]), t); cr = Circuit(paths["rec_pre"]); run_online(cr, t); changed = not np.array_equal(cr.theta, PH["pre"]); cr.commit(PH["pre"].copy()); again = run_online(cr, t)
    ck = Circuit(paths["rec_pre"]); run_online(ck, t); sp_ = os.path.join(outdir, f"ckpt_rec_adapted_seed{seed}.npz"); ck.save(paths["rec_pre"], sp_); fr = Circuit(sp_)
    a = (np.ones(tk.D) * 0.1, np.ones(tk.D), np.ones(1), np.ones(tk.D), np.zeros(1))
    return {"generations": gens, "phi_T_minus_phi0_max": float(np.abs(phiT - PH["pre"]).max()),
            "same_input_diff_update_max_abs": {"dw": max(s[0] for s in same), "dphi": max(s[1] for s in same), "dw_min": min(s[0] for s in same), "dphi_min": min(s[1] for s in same)},
            "reset": {"phi_changed_before_reset": bool(changed), "rerun_identical": first == again},
            "checkpoint": {"theta_identical": bool(np.array_equal(fr.theta, ck.theta)), "forward_identical": bool(np.array_equal(fr.forward(*a)[0]["theta"], ck.forward(*a)[0]["theta"])),
                           "fixed_hash_equal": fr.fixed_hash() == ck.fixed_hash(), "phi_differs_from_phi0": bool(not np.array_equal(fr.theta, PH["pre"]))}}

def main(outdir="out", trained="trained"):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter(); runs = []
    for seed in range(5):
        runs.append(seed_eval(seed, json.load(open(os.path.join(trained, f"seed{seed}.json"))), outdir)); print("seed", seed, round(time.perf_counter() - t0, 1), "s", flush=True)
    json.dump({"note": "SYNTHETIC. Levels: w (learner, stream state), phi (ACTIVE circuit array, rewritten by the circuit's own U_phi output in rec arms).",
               "eval_cfg": EVAL, "runs": runs, "total_wall_s": time.perf_counter() - t0,
               "env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}},
              open(os.path.join(outdir, "results.json"), "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:])
