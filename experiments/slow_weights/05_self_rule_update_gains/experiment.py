"""Learning-rule self-modification experiment (SYNTHETIC anisotropic linear regression).
All arithmetic for w' and A' is inside the composite neural circuit; runtime only samples data,
calls forward(), and commits proposals by copy (w: learner state; A: the circuit's own rule weights)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
from compile_rule import compile_rule
from circuit import RuleCircuit

CFG = dict(d=8, beta=0.1, dmax=0.001, amin=0.0, amax=1.0, a0=0.05, noise=0.01, scale_lo=0.3, scale_hi=1.5,
           T_phase=1500, T_transfer=200, n_test=500, fixed_rate_grid=[0.02, 0.05, 0.1, 0.2],
           checkpoints=[0, 50, 100, 250, 500, 1000, 1500], seeds=[0, 1, 2])

def task(rng, scales, c):
    return {"w_star": rng.normal(0, 1, c["d"]), "scales": scales}

def sample(rng, t, n, c):
    X = rng.normal(0, 1, (n, c["d"])) * t["scales"]; return X, X @ t["w_star"] + c["noise"] * rng.normal(0, 1, n)

def test_mse(w, T): X, Y = T; return float(np.mean((X @ w - Y) ** 2))

def train(circ, w, t, steps, seed, c, commit_A, test, ckpts):
    rs = np.random.default_rng(seed); Xtr, Ytr = sample(rs, t, steps, c); Xv, Yv = sample(rs, t, steps, c)
    curve = {0: test_mse(w, test)}; diverged = False
    for i in range(steps):
        prop, _ = circ.forward(w, Xtr[i], Ytr[i:i+1], Xv[i], Yv[i:i+1])
        if not np.isfinite(prop["w"]).all(): diverged = True; break
        w = prop["w"]                                    # learner commit (copy)
        if commit_A: circ.commit_A(prop["A"])           # rule commit (copy into circuit's own weights)
        if i + 1 in ckpts: curve[i + 1] = test_mse(w, test)
    return w, curve, diverged

def corr_log(A, scales):
    a = np.log(np.maximum(A, 1e-12)); b = -2 * np.log(scales)
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 else None

def probe(circ, d):
    r = np.random.default_rng(123); w, x, xv = r.normal(size=d), r.normal(size=d), r.normal(size=d)
    y, yv = r.normal(size=1), r.normal(size=1)
    prop, _ = circ.forward(w, x, y, xv, yv); return prop["w"] - w, (w @ x - y) * x

def run_seed(seed, paths, c, outdir):
    rng = np.random.default_rng(30_000 + seed); d = c["d"]
    base = np.geomspace(c["scale_lo"], c["scale_hi"], d)
    S1 = rng.permutation(base); S2 = rng.permutation(base)
    t1, t2, t3 = task(rng, S1, c), task(rng, S2, c), task(rng, S2, c)
    tests = [sample(np.random.default_rng(seed + 900 + k), t, c["n_test"], c) for k, t in enumerate((t1, t2, t3))]
    R = {"seed": seed, "scales_phase1": S1.tolist(), "scales_phase2": S2.tolist()}
    arms = {"meta": (paths["meta"], True, c["a0"]), "no_writeback": (paths["meta"], False, c["a0"]),
            "beta0_control": (paths["beta0"], True, c["a0"])}
    for r_ in c["fixed_rate_grid"]: arms[f"fixed_rate_{r_}"] = (paths["beta0"], True, r_)
    circs = {}
    for name, (p, commitA, a_init) in arms.items():
        circ = RuleCircuit(p); circ.commit_A(np.full(d, float(a_init))); circs[name] = circ
        fixed0, act0 = circ.fixed_hash(), circ.active_hash()
        dw_probe0, g_probe = probe(circ, d); A_start = circ.A.copy()
        out = {"fixed_hash": fixed0, "active_hash_start": act0}
        t = time.perf_counter()
        w, cur1, dv1 = train(circ, np.zeros(d), t1, c["T_phase"], seed * 10 + 1, c, commitA, tests[0], c["checkpoints"])
        A1 = circ.A.copy()
        w, cur2, dv2 = train(circ, np.zeros(d), t2, c["T_phase"], seed * 10 + 2, c, commitA, tests[1], c["checkpoints"])
        A2 = circ.A.copy(); out["time_s"] = time.perf_counter() - t
        dw_probe1, g_probe1 = probe(circ, d)
        out.update({"phase1_test_mse": cur1, "phase2_test_mse": cur2, "diverged": dv1 or dv2,
                    "A_end_phase1": A1.tolist(), "A_end_phase2": A2.tolist(),
                    "corr_logA_vs_log_inv_curvature_phase1": corr_log(A1, S1), "corr_logA_vs_log_inv_curvature_phase2": corr_log(A2, S2),
                    "active_hash_end": circ.active_hash(), "fixed_hash_end": circ.fixed_hash(),
                    "fixed_hash_unchanged": circ.fixed_hash() == fixed0, "active_hash_changed": circ.active_hash() != act0,
                    "tied_views_ok": circ.tied_views_ok(), "commits": dict(circ.commits),
                    "probe": {"same_gradient": bool(np.array_equal(g_probe, g_probe1)),
                              "dw_changed": bool(not np.array_equal(dw_probe0, dw_probe1)),
                              "dw_before_equals_minus_Astart_g": bool(np.allclose(dw_probe0, -A_start * g_probe, atol=1e-14, rtol=0)),
                              "dw_after_equals_minus_Aend_g": bool(np.allclose(dw_probe1, -A2 * g_probe, atol=1e-14, rtol=0)),
                              "max_abs_dw_change": float(np.abs(dw_probe1 - dw_probe0).max())}})
        R[name] = out
    R["no_writeback_equals_beta0_bitwise"] = R["no_writeback"]["phase2_test_mse"] == R["beta0_control"]["phase2_test_mse"] and \
                                             R["no_writeback"]["phase1_test_mse"] == R["beta0_control"]["phase1_test_mse"]
    # transfer: fresh task with phase-2 curvatures, learned rule FROZEN (no A commits) vs a0 vs grid
    m = circs["meta"]; ck = os.path.join(outdir, f"circuit_meta_seed{seed}_learned_rule.npz"); m.save(paths["meta"], ck)
    fresh = RuleCircuit(ck)
    pa, pb = probe(m, d), probe(fresh, d)
    R["checkpoint"] = {"file": os.path.basename(ck), "A_identical": bool(np.array_equal(fresh.A, m.A)),
                       "fixed_hash_equals_original": fresh.fixed_hash() == RuleCircuit(paths["meta"]).fixed_hash(),
                       "fresh_probe_outputs_identical": bool(np.array_equal(pa[0], pb[0])),
                       "original_file_still_has_a0": bool(np.all(RuleCircuit(paths["meta"]).A == c["a0"]))}
    T = {}
    for name, circ in (("learned_rule_frozen", fresh), ("a0_rule", RuleCircuit(paths["beta0"]))):
        if name == "a0_rule": circ.commit_A(np.full(d, c["a0"]))
        _, cur, dv = train(circ, np.zeros(d), t3, c["T_transfer"], seed * 10 + 3, c, False, tests[2], [50, 100, 200])
        T[name] = {"test_mse": cur, "diverged": dv}
    for r_ in c["fixed_rate_grid"]:
        circ = RuleCircuit(paths["beta0"]); circ.commit_A(np.full(d, float(r_)))
        _, cur, dv = train(circ, np.zeros(d), t3, c["T_transfer"], seed * 10 + 3, c, False, tests[2], [50, 100, 200])
        T[f"fixed_rate_{r_}"] = {"test_mse": cur, "diverged": dv}
    # reset gains -> identical behaviour to a0 rule on the transfer task
    rc = RuleCircuit(ck); rc.commit_A(np.full(d, c["a0"]))
    _, cur, _ = train(rc, np.zeros(d), t3, c["T_transfer"], seed * 10 + 3, c, False, tests[2], [50, 100, 200])
    T["reset_learned_rule_to_a0"] = {"test_mse": cur, "identical_to_a0_rule": cur == T["a0_rule"]["test_mse"]}
    # invalid write rejected
    h = fresh.active_hash(); bad = fresh.A.copy(); bad[0] = np.nan
    T["invalid_write"] = {"accepted": fresh.commit_A(bad), "active_hash_unchanged": fresh.active_hash() == h}
    R["transfer"] = T
    return R

def build(outdir, c):
    paths = {"meta": os.path.join(outdir, "circuit_meta.npz"), "beta0": os.path.join(outdir, "circuit_beta0.npz")}
    compile_rule(paths["meta"], c["d"], c["beta"], c["amin"], c["amax"], c["a0"], c["dmax"])
    compile_rule(paths["beta0"], c["d"], 0.0, c["amin"], c["amax"], c["a0"], c["dmax"])
    return paths

def main(outdir, c=CFG):
    os.makedirs(outdir, exist_ok=True); t0 = time.perf_counter(); paths = build(outdir, c)
    runs = [run_seed(s, paths, c, outdir) for s in c["seeds"]]
    res = {"note": "SYNTHETIC regression; learning-rule gains A are the circuit's own tied weights", "config": c,
           "manifest": RuleCircuit(paths["meta"]).man, "runs": runs, "total_wall_s": time.perf_counter() - t0,
           "env": {"python": platform.python_version(), "numpy": np.__version__, "node": platform.node(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1); return res

if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else "out"); print("total_wall_s", round(r["total_wall_s"], 2))
