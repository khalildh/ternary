"""Selective delegation. Stage A: ONE shared checkpoint per seed trained on identical saved traces (mixed direct +
delegated + child contexts) -> equal tool competence for all arms. Stage B (per arm, from the same Stage-A ckpt):
one round of offline best-of-4 self-imitation on 2000 fixed TRAINING requests, reward = exact success - 0.02*units
(units = all parent+child encodes + all decisions). selective: candidates = greedy natural, greedy ask-masked (direct),
2 sampled natural. noask: greedy direct + 3 sampled direct, ask masked in training and inference. Chosen trees saved."""
import sys
from core import *
LAM = 0.02
POOL = json.load(open("splits/stageA_traces.json"))
def rows_for(m, eps, allow_ask, keep=0):
    rows, trees = [], []
    for ep in eps:
        bud = Budget(60); log = []; v, st = run_ctx(m, public(ep), bud, allow_ask, 0, log)
        rows.append(dict(ok=st == "ok" and v == ep["answer"], st=st, units=bud.units, tools=bud.tools, asks=bud.asks, reason=bud.reason, S=ep["S"]))
        if len(trees) < keep: trees.append(dict(req=ep["req"], nums=ep["nums"], answer=ep["answer"], ok=rows[-1]["ok"], units=bud.units, tree=log))
    return rows, trees
def agg(rows):
    n = len(rows); f = lambda k: round(sum(r[k] for r in rows) / max(n, 1), 3)
    return dict(n=n, success=f("ok"), units=f("units"), tools=f("tools"), reason=f("reason"), ask_rate=round(sum(r["asks"] > 0 for r in rows) / max(n, 1), 3),
                exhausted=round(sum(r["st"] == "budget" for r in rows) / max(n, 1), 3), exec_err=round(sum(r["st"] == "exec_err" for r in rows) / max(n, 1), 3),
                success_at_budget={G: round(sum(r["ok"] and r["units"] <= G for r in rows) / max(n, 1), 3) for G in (4, 6, 8, 10, 12, 16)})
def full_eval(m, ask_arm, tag):
    res, trees = {}, {}
    for k, v in TEST.items():
        nat, tr = rows_for(m, v, ask_arm, keep=40); dirr, _ = rows_for(m, v, False)
        res[k] = dict(natural=agg(nat), direct_counterfactual=agg(dirr))
        asked = [(a, d) for a, d in zip(nat, dirr) if a["asks"] > 0]
        res[k]["payoff_when_asked"] = dict(n=len(asked), natural_success=round(sum(a["ok"] for a, _ in asked) / max(len(asked), 1), 3),
            direct_success_same_items=round(sum(d["ok"] for _, d in asked) / max(len(asked), 1), 3),
            natural_units=round(sum(a["units"] for a, _ in asked) / max(len(asked), 1), 2), direct_units=round(sum(d["units"] for _, d in asked) / max(len(asked), 1), 2))
        for strat in (True, False):  # ask rate conditioned on whether the same model's direct rollout succeeds (post-hoc difficulty)
            sub = [a for a, d in zip(nat, dirr) if d["ok"] == strat]
            res[k][f"ask_rate_when_direct_{'succeeds' if strat else 'fails'}"] = [len(sub), round(sum(a["asks"] > 0 for a in sub) / max(len(sub), 1), 3)]
        trees[k] = [dict(t, direct_ok=d["ok"]) for t, d in zip(tr, dirr[:40])]
    json.dump(res, open(f"res_{tag}.json", "w"), indent=1); json.dump(trees, open(f"trees_{tag}.json", "w"), indent=1)
def competence(m):
    d, _ = rows_for(m, VAL, False); s1 = [r for r in d if r["S"] == 1]
    return dict(val_direct_success=agg(d)["success"], val_S1_direct_success=agg(s1)["success"],
                val_direct_by_S={S: agg([r for r in d if r["S"] == S])["success"] for S in (1, 2, 3, 4)})

if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2]); torch.manual_seed(seed); rng = random.Random(seed); t0 = time.time()
    if mode == "stageA":
        steps = int(sys.argv[3]); m = Ctl(); opt = torch.optim.AdamW(m.parameters(), 1e-3); best = (-1, None, 0)
        for it in range(1, steps + 1):
            m.train(); loss = train_loss(m, rng.sample(POOL, 64), True); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if it % 500 == 0:
                v = agg(rows_for(m, VAL, True)[0])["success"]
                if v > best[0]: best = (v, copy.deepcopy(m.state_dict()), it)
                print(f"stageA s{seed} {it} loss {loss.item():.3f} val_natural {v} {time.time()-t0:.0f}s", flush=True)
        m.load_state_dict(best[1]); torch.save(best[1], f"stageA_s{seed}.pt"); tt = round(time.time() - t0)
        comp = competence(m); json.dump(dict(selected_step=best[2], val_natural=best[0], train_s=tt, **comp), open(f"competence_stageA_s{seed}.json", "w"), indent=1)
        print("competence", comp, flush=True); full_eval(m, True, f"stageA_mixed_s{seed}"); print("DONE", time.time() - t0, flush=True)
    else:
        arm = mode; ask_arm = arm == "selective"; m = Ctl(); m.load_state_dict(torch.load(f"stageA_s{seed}.pt"))
        g = torch.Generator().manual_seed(1000 + seed); chosen, stats = [], dict(none_ok=0, chose_ask=0, chose_direct=0, n=0)
        for idx in range(2000):  # fixed training requests, identical for both arms
            ep = TR_P[idx]; cands = []
            specs = ([(True, False), (False, False), (True, True), (True, True)] if ask_arm else [(False, False), (False, True), (False, True), (False, True)])
            for allow, smp in specs:
                bud = Budget(60); rec = []; v, st = run_ctx(m, public(ep), bud, allow, 0, None, smp, rec, g)
                ok = st == "ok" and v == ep["answer"]; cands.append((ok - LAM * bud.units, ok, bud.asks, rec))
            okc = [c for c in cands if c[1]]; stats["n"] += 1
            if not okc: stats["none_ok"] += 1; continue
            b = max(okc, key=lambda c: c[0]); stats["chose_ask" if b[2] else "chose_direct"] += 1
            chosen += [(ctx, decs, idx) for ctx, decs in b[3]]
        json.dump([dict(ctx=c, decisions=d, train_idx=i) for c, d, i in chosen], open(f"chosen_trees_{arm}_s{seed}.json", "w"))
        gen_s = round(time.time() - t0); print(arm, seed, "candidate stats", stats, "chosen contexts", len(chosen), gen_s, "s", flush=True)
        pool = [(c, d) for c, d, _ in chosen]; opt = torch.optim.AdamW(m.parameters(), 5e-4)
        best = (agg(rows_for(m, VAL, ask_arm)[0])["success"], copy.deepcopy(m.state_dict()), 0)
        for it in range(1, 601):
            m.train(); loss = train_loss(m, rng.sample(pool, 64), ask_arm); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if it % 200 == 0:
                v = agg(rows_for(m, VAL, ask_arm)[0])["success"]
                if v > best[0]: best = (v, copy.deepcopy(m.state_dict()), it)
                print(f"{arm} s{seed} ft {it} loss {loss.item():.3f} val {v} {time.time()-t0:.0f}s", flush=True)
        m.load_state_dict(best[1]); torch.save(best[1], f"ft_{arm}_s{seed}.pt"); tt = round(time.time() - t0)
        json.dump(dict(stats=stats, gen_s=gen_s, selected_ft_step=best[2], val=best[0], total_s=tt, **competence(m)), open(f"ftinfo_{arm}_s{seed}.json", "w"), indent=1)
        full_eval(m, ask_arm, f"{arm}_s{seed}"); print("DONE", time.time() - t0, flush=True)
