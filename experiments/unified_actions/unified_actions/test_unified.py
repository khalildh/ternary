"""Unit checks: reason_more/call/ask/result are logits of ONE Linear head + ONE softmax; reason_more changes
only the workspace h (no history/value change); no separate halt parameters exist."""
import sys; sys.argv = ["x"]
exec(open("train.py").read().split("if __name__")[0])
m = Ctl(len(VOC))
assert ACTS == ["reason_more", "call", "ask", "result"] and m.act.out_features == 4
assert not any("halt" in n for n, _ in m.named_parameters()), "no separate halt gate"
ep = VAL[1]; c, cm = m.context(torch.tensor([ctx_ids(ep)])); h = m.h0[None]
hist = torch.tensor([hist_tokens([])]); h1 = m.step(h, hist, c, cm); lg = m.heads(h1, c)["act"]
p = masked_lp(lg, torch.tensor([True])).exp(); assert lg.shape == (1, 4) and abs(p.sum().item() - 1) < 1e-5
h2 = m.step(h1, hist, c, cm)  # what a reason_more decision does: same history/context, new workspace
assert not torch.allclose(h1, h2) and torch.equal(hist, torch.tensor([hist_tokens([])]))
print("OK: single 4-way categorical head", ACTS, "softmax p =", [round(x, 3) for x in p[0].tolist()], "; reason_more updates h only")
