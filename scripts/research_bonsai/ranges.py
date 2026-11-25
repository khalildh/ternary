"""Max |value| of Bonsai-1.7B at every site the integer hybrid clamps, on the first 16 eval windows (float forward).

    uv run python scripts/research_bonsai/ranges.py   (docs/bonsai_comparison.md "Fitting the integer forward")
"""
import math, sys
import mlx.core as mx, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import bonsai as B
B.smol.setup_memory(6.0, 1.0)
cfg = B.load_config(); W = B.load_weights(); v = B.VARIANTS["float"]; Q = B.prepare(W, v, cfg)
ev = B.build_eval(16)
D, H, KV, dh, eps = cfg["hidden_size"], 16, 8, 128, cfg["rms_norm_eps"]
tabs = B.yarn_tables(400, cfg)
M = {}
def up(k, z): M[k] = max(M.get(k, 0.0), float(mx.max(mx.abs(z)).item()))
for c, t, _ in ev:
    ids = mx.array([c + t]); T = ids.shape[1]; cos, sin = tabs[0][:T], tabs[1][:T]
    x = B.embed(Q, ids, "f"); up("x0 (embedding)", x)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        h = mx.fast.rms_norm(x, Q[p + "ln1"], eps); up("norm out (y = x^ g)", h)
        q = B.lin(h, Q[p + "q_proj"]); k = B.lin(h, Q[p + "k_proj"]); vv = B.lin(h, Q[p + "v_proj"])
        up("q raw", q); up("k raw", k); up("v", vv)
        qn = mx.fast.rms_norm(q.reshape(1, T, H, dh), Q[p + "qn"], eps).transpose(0, 2, 1, 3)
        kn = mx.fast.rms_norm(k.reshape(1, T, KV, dh), Q[p + "kn"], eps).transpose(0, 2, 1, 3)
        qr, kr = B.rope(qn, cos, sin), B.rope(kn, cos, sin); up("q after norm+rope", qr); up("k after norm+rope", kr)
        o = mx.fast.scaled_dot_product_attention(qr, kr, vv.reshape(1, T, KV, dh).transpose(0, 2, 1, 3), scale=1 / math.sqrt(dh), mask="causal")
        o = o.transpose(0, 2, 1, 3).reshape(1, T, D); up("attn out O", o)
        x = x + B.lin(o, Q[p + "o_proj"]); up("residual", x)
        h = mx.fast.rms_norm(x, Q[p + "ln2"], eps); up("norm out (y = x^ g)", h)
        g = B.lin(h, Q[p + "gate_proj"]); u = B.lin(h, Q[p + "up_proj"]); up("gate", g); up("up", u)
        m = mx.sigmoid(g) * g * u; up("swiglu h", m)
        x = x + B.lin(m, Q[p + "down_proj"]); up("residual", x)
        mx.eval(x)
    up("final norm out", mx.fast.rms_norm(x, Q["lnf"], eps))
gains = {}
for k_, w in W.items():
    if w.ndim == 1:
        kind = k_.split(".")[-2]
        gains[kind] = max(gains.get(kind, 0), float(mx.max(mx.abs(w.astype(mx.float32))).item()))
rowmax = 0.0
for k_, w in W.items():
    if w.ndim == 2:
        rowmax = max(rowmax, float(mx.max(mx.abs(w.astype(mx.float32))).item()))
print("ACTIVATIONS (max |real value|):")
for k_, val in M.items(): print(f"  {k_:22s} {val:12.2f}")
print("GAINS:", {k_: round(g_, 2) for k_, g_ in gains.items()})
print(f"largest weight (row max over all matrices incl. E): {rowmax:.4f}")
