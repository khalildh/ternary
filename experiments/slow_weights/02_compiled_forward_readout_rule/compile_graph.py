"""COMPILE TIME ONLY. Builds an immutable residual ReGLU network whose fixed weights encode:
  block 0  x = relu(scale * E c)                  (fixed random feature encoder)
  block 1  p = W x                                (learner prediction; signed products via ReGLU)
  block 2  W <- W - lr * (p - y) x^T              (squared-error SGD rule for a linear readout)
Primitive per block:  s <- s + U @ ( relu(G s + bg) * (Vm s + bv) )      (ReGLU + residual)
Signed product a*b = relu(a)*b - relu(-a)*b is exact in real arithmetic (no bounded domain needed).
Dynamic learner W lives in the residual stream (activations); G, Vm, U, biases are constants."""
import json, hashlib, numpy as np

def layout(V, H, D):
    sizes = [("W", V * H), ("c", D), ("y", V), ("x", H), ("p", V)]
    off, L = 0, {}
    for k, n in sizes:
        L[k] = [off, off + n]; off += n
    L["dim"] = off
    return L

def compile_graph(V=16, H=64, D=32, lr=0.5, seed=0):
    rng = np.random.default_rng(seed)
    L = layout(V, H, D); n = L["dim"]
    sl = lambda k: L[k][0]
    E = rng.normal(0, 1 / np.sqrt(D), size=(H, D))
    scale = 1.0 / np.sqrt(H / 2.0)
    blocks = []
    # block 0: encoder -> x slot
    G = np.zeros((H, n)); G[:, sl("c"):sl("c") + D] = scale * E
    Vm = np.zeros((H, n)); bv = np.ones(H)
    U = np.zeros((n, H)); U[sl("x") + np.arange(H), np.arange(H)] = 1.0
    blocks.append(dict(G=G, bg=np.zeros(H), Vm=Vm, bv=bv, U=U))
    # block 1: p_i = sum_j W_ij x_j  (2 hidden units per product: + and - gate)
    m = 2 * V * H
    G = np.zeros((m, n)); Vm = np.zeros((m, n)); U = np.zeros((n, m))
    for i in range(V):
        for j in range(H):
            for s_, sign in enumerate((1.0, -1.0)):
                r = 2 * (i * H + j) + s_
                G[r, sl("W") + i * H + j] = sign
                Vm[r, sl("x") + j] = 1.0
                U[sl("p") + i, r] = sign
    blocks.append(dict(G=G, bg=np.zeros(m), Vm=Vm, bv=np.zeros(m), U=U))
    # block 2: W_ij += -lr (p_i - y_i) x_j
    G = np.zeros((m, n)); Vm = np.zeros((m, n)); U = np.zeros((n, m))
    for i in range(V):
        for j in range(H):
            for s_, sign in enumerate((1.0, -1.0)):
                r = 2 * (i * H + j) + s_
                G[r, sl("p") + i] = sign * lr
                G[r, sl("y") + i] = -sign * lr
                Vm[r, sl("x") + j] = 1.0
                U[sl("W") + i * H + j, r] = -sign
    blocks.append(dict(G=G, bg=np.zeros(m), Vm=Vm, bv=np.zeros(m), U=U))
    manifest = {"primitive": "residual ReGLU: s <- s + U @ (relu(G s + bg) * (Vm s + bv))",
                "layout": L, "V": V, "H": H, "D": D, "lr": lr, "feat_scale": scale, "seed": seed,
                "n_blocks": len(blocks), "hidden_widths": [b["G"].shape[0] for b in blocks]}
    spec = {"E": E, "scale": scale}   # compile-time spec, used ONLY by the validation oracle
    return blocks, manifest, spec

def save_graph(path, blocks, manifest):
    arrs = {f"b{k}_{name}": a for k, b in enumerate(blocks) for name, a in b.items()}
    arrs["manifest_json"] = np.frombuffer(json.dumps(manifest, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrs)
