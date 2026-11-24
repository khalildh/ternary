import sys; sys.argv = ["x"]
from sd import *
m = Ctl(); assert m.act.out_features == 4 and ACTS == ["reason_more", "call", "ask", "result"]
for k in range(K):
    for x in REFS: hist_tokens([dict(act="call", slot=k, x=x, y=x)] * MAXEXT)
for s_ in range(LR_): hist_tokens([dict(act="ask", s=s_, e=LR_ - 1, inref="r6")] * MAXEXT)
ep = TEST["S4_seen"][0]
try: run_ctx(m, ep, Budget(60), True); raise SystemExit("FAIL")
except AssertionError: pass
with torch.no_grad(): m.act.bias[:] = torch.tensor([-50., -50., 50., -50.])
bud = Budget(60); rec = []; v, st = run_ctx(m, public(ep), bud, True, 0, None, True, rec, torch.Generator().manual_seed(0))
assert bud.encodes >= 2 and bud.units == bud.encodes + bud.decisions
bud2 = Budget(3); _, st2 = run_ctx(m, public(ep), bud2, True); assert st2 == "budget" and bud2.units == 3
print("OK unit tests; child encodes", bud.encodes, "units", bud.units)
