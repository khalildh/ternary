"""COMPILE TIME ONLY. SPD self-rule circuit.  Update map P = B B^T + eps I (SPD for every B, eigs >= eps).
ACTIVE weights: B (d x d), stored once, = Vm.data of FOUR tied blocks:
  read_B   : B -> stream (Br)                 (circuit reads its own weights)
  Bt_g     : v = B^T g                        (uses B as weights)
  Bt_xv    : z = B^T xv                       (uses B as weights, for the meta-gradient)
  B_v      : w -= B v                         (uses B as weights)
Learner: p = w.x, g = (p-y)x,  w' = w - B B^T g - eps g.
Fixed meta rule: Lv = 0.5 (w'.xv - yv)^2,  dLv/dB_ij = -(w'.xv - yv)(xv_i v_j + g_i z_j)
  B' = clip(B + clip(-beta dLv/dB, +-dmax), +-bmax)."""
import json, numpy as np, scipy.sparse as sp
from compile_general import B as Block, tied

def layout(d):
    n = d * d
    spec = [("w", d), ("x", d), ("y", 1), ("xv", d), ("yv", 1), ("one", 1), ("Br", n), ("p", 1), ("g", d), ("v", d), ("z", d),
            ("pv", 1), ("q", d), ("r", d), ("m", n), ("u", n), ("t", n), ("Bn", n)]
    L, o = {}, 0
    for k, c in spec: L[k] = [o, o + c]; o += c
    L["dim"] = o; return L

def compile_spd(path, d, beta, dmax, bmax, eps, B0):
    E = [(i, j) for i in range(d) for j in range(d)]; n = len(E); L = layout(d); N = L["dim"]; I = lambda k, j=0: L[k][0] + j
    blocks = []
    b = Block("one", N); b.row({}, 1.0, {}, 1.0, {I("one"): 1.0}); blocks.append(b)
    blocks.append(tied("read_B [ACTIVE B]", n, N, [I("one")] * n, [I("Br", k) for k in range(n)], +1.0))
    b = Block("p=w.x", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("x", j): 1.0}, {I("p"): 1.0})
    blocks.append(b)
    b = Block("g=(p-y)x", N)
    for j in range(d): b.product({I("p"): 1.0, I("y"): -1.0}, {I("x", j): 1.0}, {I("g", j): 1.0})
    blocks.append(b)
    blocks.append(tied("v=B^T g [ACTIVE B]", n, N, [I("g", i) for (i, j) in E], [I("v", j) for (i, j) in E], +1.0))
    blocks.append(tied("z=B^T xv [ACTIVE B]", n, N, [I("xv", i) for (i, j) in E], [I("z", j) for (i, j) in E], +1.0))
    blocks.append(tied("w-=B v [ACTIVE B]", n, N, [I("v", j) for (i, j) in E], [I("w", i) for (i, j) in E], -1.0))
    b = Block("w-=eps g", N)
    for i in range(d): b.row({}, 1.0, {I("g", i): eps}, 0.0, {I("w", i): -1.0})
    blocks.append(b)
    b = Block("pv=w'.xv", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("xv", j): 1.0}, {I("pv"): 1.0})
    blocks.append(b)
    b = Block("q=ev*xv, r=ev*g", N)
    for i in range(d):
        b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("xv", i): 1.0}, {I("q", i): 1.0})
        b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("g", i): 1.0}, {I("r", i): 1.0})
    blocks.append(b)
    b = Block("m_ij=beta(q_i v_j + r_i z_j)", N)
    for k, (i, j) in enumerate(E):
        b.product({I("q", i): beta}, {I("v", j): 1.0}, {I("m", k): 1.0})
        b.product({I("r", i): beta}, {I("z", j): 1.0}, {I("m", k): 1.0})
    blocks.append(b)
    b = Block("u=Br+clip(m,+-dmax)", N)
    for k in range(n):
        b.row({}, 1.0, {I("Br", k): 1.0}, 0.0, {I("u", k): 1.0})
        b.row({I("m", k): 1.0}, dmax, {}, 1.0, {I("u", k): 1.0})
        b.row({I("m", k): 1.0}, -dmax, {}, 1.0, {I("u", k): -1.0})
        b.row({}, 1.0, {}, -dmax, {I("u", k): 1.0})
    blocks.append(b)
    b = Block("t=relu(u+bmax)", N)
    for k in range(n): b.row({I("u", k): 1.0}, bmax, {}, 1.0, {I("t", k): 1.0})
    blocks.append(b)
    b = Block("Bn=t-bmax-relu(t-2bmax)", N)
    for k in range(n):
        b.row({}, 1.0, {I("t", k): 1.0}, -bmax, {I("Bn", k): 1.0})
        b.row({I("t", k): 1.0}, -2 * bmax, {}, 1.0, {I("Bn", k): -1.0})
    blocks.append(b)
    arrs, man = {}, {"kind": "spd", "d": d, "entries": E, "beta": beta, "dmax": dmax, "bmax": bmax, "eps": eps,
                     "layout": L, "blocks": [], "out_slot": "Bn"}
    for bi, blk in enumerate(blocks):
        if isinstance(blk, dict):
            for k in ("G", "U"):
                A = blk[k]; arrs.update({f"b{bi}_{k}_data": A.data, f"b{bi}_{k}_indices": A.indices, f"b{bi}_{k}_indptr": A.indptr, f"b{bi}_{k}_shape": np.array(A.shape)})
            arrs.update({f"b{bi}_Vm_indices": blk["Vm_indices"], f"b{bi}_Vm_indptr": blk["Vm_indptr"], f"b{bi}_Vm_shape": blk["Vm_shape"], f"b{bi}_bg": blk["bg"], f"b{bi}_bv": blk["bv"]})
            man["blocks"].append({"name": blk["name"], "tied_active_P": True, "width": n})
        else:
            M = blk.build()
            for k in ("G", "Vm", "U"):
                A = M[k]; arrs.update({f"b{bi}_{k}_data": A.data, f"b{bi}_{k}_indices": A.indices, f"b{bi}_{k}_indptr": A.indptr, f"b{bi}_{k}_shape": np.array(A.shape)})
            arrs.update({f"b{bi}_bg": M["bg"], f"b{bi}_bv": M["bv"]})
            man["blocks"].append({"name": blk.name, "tied_active_P": False, "width": len(blk.rows)})
    arrs["active_P"] = np.asarray(B0, float).ravel().copy()
    arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8)
    np.savez_compressed(path, **arrs)
