import sys; sys.argv = ["x"]
from lds import *
m = Ctl(); assert m.act.out_features == 4 and ACTS == ["reason_more", "call", "ask", "result"]
# 1. every history token that can ever be emitted exists in vocab (fixes previous r3 bug)
for k in range(K):
    for x in REFS:
        for y in REFS: hist_tokens([dict(act="call", slot=k, x=x, y=y)] * MAXEXT)
for s in range(LR_): hist_tokens([dict(act="ask", s=s, e=LR_ - 1, inref="r6")] * MAXEXT)
# 2. rollout refuses gold fields; public view has no boundaries
ep = TEST["S4_seen"][0]
try: run_ctx(m, ep, Budget(60), True); raise SystemExit("FAIL: gold accepted")
except AssertionError: pass
pv = public(ep); assert "spans" not in pv and "stages" not in pv and "answer" not in pv
# 3. children debit the shared global budget: force an ask by biasing the action head
with torch.no_grad(): m.act.bias[:] = torch.tensor([-50., -50., 50., -50.])
bud = Budget(60); log = []; v, st = run_ctx(m, pv, bud, True, 0, log)
assert bud.asks >= 1 and bud.encodes >= 2, (bud.asks, bud.encodes)
assert bud.units == bud.encodes + bud.decisions
print("child encodes counted in parent budget:", bud.encodes, "units", bud.units, "status", st)
bud2 = Budget(3); v2, st2 = run_ctx(m, pv, bud2, True); assert st2 == "budget" and bud2.units == 3
print("OK all unit tests")
