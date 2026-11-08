"""OFFICIAL EVALUATION (Mac, NumPy/SciPy only, single thread). Learned-updater arms run the SERIALIZED U-circuit and reduce
circuit via deploy.py (external softmax CE gradients, layout copies, copy-only commits). The only NumPy optimizer that touches
phi is the labelled EXTERNAL control 'external_adam_phi'. Baselines tuned on the PILOT split only; test splits never tuned on."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import json, sys, time, platform, numpy as np
import lm, deploy as Dp
from compile_lm import compile_U, compile_reduce, circuit_macs
from circuit_lm import Circuit
from baselines_lm import SGDm, Adamm, Count, FLOPS_PER_CHUNK_GRAD
EVAL = dict(n_epi=6, stream_len=10, conds=["austen_test", "doyle_test"], curve_steps=[10, 25, 50], n_pilot=8, n_pilot_ext=3,
            grids={"SGD": [0.3, 1.0, 2.0, 3.0, 5.0, 10.0], "Adam": [0.01, 0.03, 0.1, 0.3, 1.0], "Count": [0.25, 0.5, 1.0, 2.0, 4.0], "ext_adam_phi": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]}, max_passes=50)
cat = lambda a, b: tuple(np.concatenate([x, y]) for x, y in zip(a, b))
class ExtAdam:
    """EXTERNAL NumPy optimizer writing phi from the circuit's hypergradient H (ordinary online meta-learning CONTROL)."""
    def __init__(self, n, lr, pmax): self.lr, self.pmax, self.m, self.v, self.t = lr, pmax, np.zeros(n), np.zeros(n), 0
    def __call__(self, phi, g):
        self.t += 1; self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        return np.clip(phi - self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8), -self.pmax, self.pmax)
def run_learned(cU, cR, e, mode, cS=None, ext=None, use64=False, stats=None):
    W = np.zeros(lm.NW); causal = []; curve = {}
    for t, (tr, va) in enumerate(e["steps"]):
        if use64:
            causal += [lm.ce_acc(W, tr)[0], lm.ce_acc(W, va)[0]]; W = Dp.w_update(cU, W, lm.grad(W, cat(tr, va)))
        else:
            causal.append(lm.ce_acc(W, tr)[0]); W, info = Dp.step(cU, cR, W, tr, va, mode=mode, cS=cS, ext=ext); causal.append(lm.ce_acc(W, va)[0])
            if stats is not None and "dphi" in info: stats.append(info["dphi"])
        if t + 1 in EVAL["curve_steps"]: curve[t + 1] = lm.ce_acc(W, e["held"])
    return {"causal_ce": float(np.mean(causal)), "held_ce": curve[lm.T][0], "held_acc": curve[lm.T][1], "curve": {k: v[0] for k, v in curve.items()}}
def run_base(mk, e):
    o = mk(); causal = []; curve = {}
    for t, (tr, va) in enumerate(e["steps"]):
        for c in (tr, va):
            causal.append(o.ce_acc(c)[0] if hasattr(o, "ce_acc") else lm.ce_acc(o.W, c)[0]); o.update(c)
        if t + 1 in EVAL["curve_steps"]: curve[t + 1] = o.ce_acc(e["held"]) if hasattr(o, "ce_acc") else lm.ce_acc(o.W, e["held"])
    return {"causal_ce": float(np.mean(causal)), "held_ce": curve[lm.T][0], "held_acc": curve[lm.T][1], "curve": {k: v[0] for k, v in curve.items()}}
def run_multipass(lr, e, passes):
    """compute reference (NOT causal): SGD, `passes` passes over all 3200 episode tokens; held-out score only."""
    o = SGDm(lr)
    for _ in range(passes):
        for tr, va in e["steps"]: o.update(tr); o.update(va)
    ce, acc = lm.ce_acc(o.W, e["held"]); return {"causal_ce": float("nan"), "held_ce": ce, "held_acc": acc, "curve": {}}

def seed_eval(seed, art, D, outdir):
    dmax = art["selected"]["rec"]["dmax"]; PH = {"pre": np.array(art["rec"]["phi0"]), "frz": np.array(art["frz"]["phi0"]), "init": np.array(art["rec"]["phi_init"])}
    paths = {}
    for nm, ph in PH.items(): p = os.path.join(outdir, f"U_{nm}_seed{seed}.npz"); compile_U(p, ph, dmax); paths[nm] = p
    rp = os.path.join(outdir, "reduce.npz")
    if not os.path.exists(rp): compile_reduce(rp, lm.NW)
    cR = Circuit(rp); C = lambda k: Circuit(paths[k])
    S = {"seed": seed, "dmax": dmax, "phi0": {k: v.tolist() for k, v in PH.items()}}
    S["compute"] = {"U_macs_per_column": circuit_macs(C("pre")), "reduce_macs": circuit_macs(cR), "fixed_hash": {k: C(k).fixed_hash() for k in paths}, "reduce_hash": cR.fixed_hash()}
    S["compute"]["rec_circuit_macs_per_step"] = S["compute"]["U_macs_per_column"] * (2 * lm.NW + 20) + S["compute"]["reduce_macs"]
    S["compute"]["frozen_circuit_macs_per_step"] = S["compute"]["U_macs_per_column"] * lm.NW
    S["compute"]["external_grad_flops_per_step"] = {"rec": 2 * FLOPS_PER_CHUNK_GRAD, "frozen": FLOPS_PER_CHUNK_GRAD, "SGD": 2 * FLOPS_PER_CHUNK_GRAD}
    passes = int(min(EVAL["max_passes"], max(1, round(S["compute"]["rec_circuit_macs_per_step"] / (2 * FLOPS_PER_CHUNK_GRAD))))); S["compute"]["sgd_multipass_passes"] = passes
    p = D["austen_pilot"]; ps, ph_ = lm.layout_split(len(p), 8); peps = [lm.episode(p, s, ph_) for s in ps[:EVAL["n_pilot"]]]
    mk = {"SGD": lambda g: (lambda: SGDm(g)), "Adam": lambda g: (lambda: Adamm(g)), "Count": lambda g: (lambda: Count(g))}; best, tun = {}, {}
    for nm in mk:
        sc = {g: float(np.mean([run_base(mk[nm](g), e)["causal_ce"] for e in peps])) for g in EVAL["grids"][nm]}; tun[nm] = sc; best[nm] = min(sc, key=sc.get)
    sc = {g: float(np.mean([run_learned(C("pre"), cR, e, "ext", ext=ExtAdam(20, g, 5.0))["causal_ce"] for e in peps[:EVAL["n_pilot_ext"]]])) for g in EVAL["grids"]["ext_adam_phi"]}
    tun["ext_adam_phi"] = sc; best["ext_adam_phi"] = min(sc, key=sc.get); S["tuning"] = {"scores": tun, "best": best}
    S["eval"], walls, S["self_update_stats"] = {}, {}, {}
    for cond in EVAL["conds"]:
        tok = D[cond]; starts, held = lm.layout_split(len(tok), 0); eps = [lm.episode(tok, s, held) for s in starts[seed * EVAL["n_epi"]:(seed + 1) * EVAL["n_epi"]]]
        res = {}; st = []
        def timed(name, fn):
            t0 = time.perf_counter(); r = [fn(e) for e in eps]; walls.setdefault(name, []).append((time.perf_counter() - t0) / len(eps)); res[name] = r
        timed("rec_pretrained", lambda e: run_learned(C("pre"), cR, e, "rec", stats=st))
        timed("rec_pretrained_discard", lambda e: run_learned(C("pre"), cR, e, "discard"))
        timed("frozen_pretrained", lambda e: run_learned(C("pre"), cR, e, "frozen"))
        timed("frozen_pretrained_64train", lambda e: run_learned(C("pre"), cR, e, "frozen", use64=True))
        timed("feedback_cut_pretrained", lambda e: run_learned(C("pre"), cR, e, "rec", cS=C("pre")))
        timed("external_adam_phi_pretrained", lambda e: run_learned(C("pre"), cR, e, "ext", ext=ExtAdam(20, best["ext_adam_phi"], 5.0)))
        timed("frzpretrained_frozen", lambda e: run_learned(C("frz"), cR, e, "frozen"))
        timed("frzpretrained_frozen_64train", lambda e: run_learned(C("frz"), cR, e, "frozen", use64=True))
        timed("frzpretrained_rec", lambda e: run_learned(C("frz"), cR, e, "rec"))
        timed("initU_rec", lambda e: run_learned(C("init"), cR, e, "rec")); timed("initU_frozen", lambda e: run_learned(C("init"), cR, e, "frozen"))
        for nm in mk: timed(f"{nm}_tuned", lambda e, nm=nm: run_base(mk[nm](best[nm]), e))
        timed(f"SGD_{passes}pass_heldout_compute_ref", lambda e: run_multipass(best["SGD"], e, passes))
        E = {"uniform": {"causal_ce": lm.LN_V, "held_ce": lm.LN_V}}
        for nm, r in res.items():
            E[nm] = {k: float(np.mean([x[k] for x in r])) for k in ("causal_ce", "held_ce", "held_acc")}
            E[nm]["held_curve"] = {str(s): float(np.mean([x["curve"][s] for x in r])) for s in EVAL["curve_steps"] if s in r[0]["curve"]}
            E[nm]["per_episode_causal"] = [x["causal_ce"] for x in r]; E[nm]["per_episode_held"] = [x["held_ce"] for x in r]
        E["discard_equals_frozen_bitwise"] = [x for x in res["rec_pretrained_discard"]] == [x for x in res["frozen_pretrained"]]
        dd = np.array(st); S["self_update_stats"][cond] = {"mean_abs_dphi": float(np.abs(dd).mean()), "frac_clipped": float(np.mean(np.abs(dd) > dmax))}
        # persistent streams: phi carried across 10 consecutive episodes (W reset each episode) -> 500 self-update generations
        sidx = [(seed * EVAL["n_epi"] + 3 + j) % len(starts) for j in range(EVAL["stream_len"])]; seps = [lm.episode(tok, starts[i], held) for i in sidx]
        cr, ce_, ex = C("pre"), C("pre"), ExtAdam(20, best["ext_adam_phi"], 5.0); sr = {k: [] for k in ("rec_carry", "external_adam_carry", "frozen", "rec_reset")}
        for e in seps:
            for k, fn in (("rec_carry", lambda: run_learned(cr, cR, e, "rec")), ("external_adam_carry", lambda: run_learned(ce_, cR, e, "ext", ext=ex)),
                          ("frozen", lambda: run_learned(C("pre"), cR, e, "frozen")), ("rec_reset", lambda: run_learned(C("pre"), cR, e, "rec"))):
                r = fn(); sr[k].append([r["causal_ce"], r["held_ce"]])
        E["stream"] = {"episodes_idx": sidx, "causal_by_position": {k: [v[0] for v in sr[k]] for k in sr}, "held_by_position": {k: [v[1] for v in sr[k]] for k in sr},
                       "phi_drift_rec_carry": float(np.abs(cr.theta - PH["pre"]).max()), "phi_drift_ext_carry": float(np.abs(ce_.theta - PH["pre"]).max()), "generations_rec_carry": cr.commits["accepted"]}
        S["eval"][cond] = E
    S["walls_s_per_episode"] = {k: float(np.mean(v)) for k, v in walls.items()}
    S["causal"] = causal_tests(seed, D, paths, PH, cR, outdir)
    S["exposure"] = {k: {kk: art[k][kk] for kk in ("episode_tokens_seen", "heldout_tokens_seen", "learner_steps_unrolled", "train_wall_s", "skipped_nonfinite")} for k in ("rec", "frz")}
    S["exposure"]["pilot_tuning_tokens"] = {nm: len(g) * (EVAL["n_pilot"] if nm != "ext_adam_phi" else EVAL["n_pilot_ext"]) * lm.EPI_LEN for nm, g in EVAL["grids"].items()}
    S["train_curves"] = {k: art[k]["curve"] for k in ("rec", "frz")}
    return S

def causal_tests(seed, D, paths, PH, cR, outdir):
    tok = D["austen_test"]; starts, held = lm.layout_split(len(tok), 0); e = lm.episode(tok, starts[(seed * 6 + 5) % len(starts)], held)
    c = Circuit(paths["pre"]); c0 = Circuit(paths["pre"]); W = np.zeros(lm.NW); gens = []
    for n in range(6):
        tr, va = e["steps"][n]; prev = c.theta.copy(); clone = Circuit(paths["pre"]); clone.commit(prev)
        Wcf, icf = Dp.step(clone, cR, W, tr, va, mode="discard", cS=c0)          # same state; self-update weights = phi0
        Wn, info = Dp.step(c, cR, W, tr, va, mode="rec")
        gens.append({"gen": n + 1, "W_equal_vs_cf": bool(np.array_equal(Wn, Wcf)), "H_equal_vs_cf": bool(np.array_equal(info["H"], icf["H"])),
                     "max_abs_dphi_minus_cf": float(np.abs(info["dphi"] - icf["dphi"]).max()), "max_abs_phi_next_minus_cf": float(np.abs(c.theta - icf["phi_next"]).max()),
                     "phi_prev_minus_phi0": float(np.abs(prev - PH["pre"]).max()), "next_call_reads_committed": bool(np.array_equal(c.blocks[1]["Vm"].data, c.theta))})
        W = Wn
    cT = Circuit(paths["pre"]); run_learned(cT, cR, e, "rec"); phiT = cT.theta.copy(); rng = np.random.default_rng(seed + 77)
    G, Wr, Gv = rng.normal(0, 0.02, lm.NW), rng.normal(0, 0.5, lm.NW), rng.normal(0, 0.02, lm.NW); H = rng.normal(0, 0.02, 20)
    a, b = Circuit(paths["pre"]), Circuit(paths["pre"]); b.commit(phiT)
    same = {"dW_max_abs_diff": float(np.abs(Dp.w_update(a, Wr, G) - Dp.w_update(b, Wr, G)).max()), "H_max_abs_diff": float(np.abs(Dp.hyper(a, cR, Wr, G, Gv) - Dp.hyper(b, cR, Wr, G, Gv)).max()),
            "dphi_max_abs_diff": float(np.abs(Dp.self_update(a, PH["pre"], H)[1] - Dp.self_update(b, PH["pre"], H)[1]).max())}
    first = run_learned(Circuit(paths["pre"]), cR, e, "rec"); cr = Circuit(paths["pre"]); run_learned(cr, cR, e, "rec"); changed = not np.array_equal(cr.theta, PH["pre"])
    cr.commit(PH["pre"].copy()); again = run_learned(cr, cR, e, "rec")
    ck = Circuit(paths["pre"]); run_learned(ck, cR, e, "rec"); sp_ = os.path.join(outdir, f"ckpt_U_rec_adapted_seed{seed}.npz"); ck.save(paths["pre"], sp_); fr = Circuit(sp_)
    return {"generations": gens, "phi_T_minus_phi0_max": float(np.abs(phiT - PH["pre"]).max()), "same_input_phi0_vs_phiT": same,
            "reset": {"phi_changed_before_reset": bool(changed), "rerun_identical": first == again},
            "checkpoint": {"theta_identical": bool(np.array_equal(fr.theta, ck.theta)), "fixed_hash_equal": fr.fixed_hash() == ck.fixed_hash(),
                           "forward_identical": bool(np.array_equal(Dp.w_update(fr, Wr, G), Dp.w_update(ck, Wr, G))), "phi_differs_from_phi0": bool(not np.array_equal(fr.theta, PH["pre"]))}}

def main(outdir="out", trained="trained"):
    os.makedirs(outdir, exist_ok=True); D = lm.load(); t0 = time.perf_counter(); runs = []
    for seed in range(5):
        runs.append(seed_eval(seed, json.load(open(os.path.join(trained, f"seed{seed}.json"))), D, outdir)); print("seed", seed, round(time.perf_counter() - t0, 1), "s", flush=True)
    json.dump({"note": "SYNTHETIC-SCALE next-character LM on public-domain text. Levels: W (learner), phi (ACTIVE U-circuit array, rewritten by the circuit's own output in rec arms).",
               "eval_cfg": EVAL, "runs": runs, "total_wall_s": time.perf_counter() - t0,
               "env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "threads": os.environ.get("VECLIB_MAXIMUM_THREADS")}},
              open(os.path.join(outdir, "results.json"), "w"), indent=1)
if __name__ == "__main__": main(*sys.argv[1:])
