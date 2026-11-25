"""COMPILE TIME ONLY. Serializes the deployed three-level update circuit (residual ReGLU blocks).
Level 1 ACTIVE weights: B (d x d) = Vm.data of 4 tied blocks (read_B, v=B^T g, z=B^T xv, w-=B v); P = B B^T + eps I.
Level 2 (PROTECTED, read-only, hashed): the higher rule that proposes Delta B:
  kind 'hand'   : D_ij = beta (f1_ij + f2_ij)                       (stage-07 hypergradient)
  kind 'learned': D_ij = sum_h u_h relu(Wg_h.f_ij + bg_h) (Wv_h.f_ij + bv_h) + c,  f_ij = [f1, f2, B_ij, [i==j]]
                  -> exactly one ReGLU block with 36*H rows; phi values are block constants (outer-trained offline).
  then B' = clip(B + clip(D, +-dmax), +-bmax) by ReLU rows.  Features f1=ev xv_i v_j, f2=ev g_i z_j are products in-circuit."""
import json, numpy as np
from compile_general import B as Block, tied

def layout(d):
    n = d * d
    spec = [("w", d), ("x", d), ("y", 1), ("xv", d), ("yv", 1), ("one", 1), ("Br", n), ("p", 1), ("g", d), ("v", d), ("z", d),
            ("pv", 1), ("q", d), ("r", d), ("f1", n), ("f2", n), ("D", n), ("u", n), ("t", n), ("Bn", n)]
    L, o = {}, 0
    for k, c in spec: L[k] = [o, o + c]; o += c
    L["dim"] = o; return L

def compile_rule(path, d, rule, dmax, bmax, eps, B0):
    E = [(i, j) for i in range(d) for j in range(d)]; n = len(E); L = layout(d); N = L["dim"]; I = lambda k, j=0: L[k][0] + j
    bl = []
    b = Block("one", N); b.row({}, 1.0, {}, 1.0, {I("one"): 1.0}); bl.append(b)
    bl.append(tied("read_B [ACTIVE B]", n, N, [I("one")] * n, [I("Br", k) for k in range(n)], +1.0))
    b = Block("p=w.x", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("x", j): 1.0}, {I("p"): 1.0})
    bl.append(b)
    b = Block("g=(p-y)x", N)
    for j in range(d): b.product({I("p"): 1.0, I("y"): -1.0}, {I("x", j): 1.0}, {I("g", j): 1.0})
    bl.append(b)
    bl.append(tied("v=B^T g [ACTIVE B]", n, N, [I("g", i) for (i, j) in E], [I("v", j) for (i, j) in E], +1.0))
    bl.append(tied("z=B^T xv [ACTIVE B]", n, N, [I("xv", i) for (i, j) in E], [I("z", j) for (i, j) in E], +1.0))
    bl.append(tied("w-=B v [ACTIVE B]", n, N, [I("v", j) for (i, j) in E], [I("w", i) for (i, j) in E], -1.0))
    b = Block("w-=eps g", N)
    for i in range(d): b.row({}, 1.0, {I("g", i): eps}, 0.0, {I("w", i): -1.0})
    bl.append(b)
    b = Block("pv=w'.xv", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("xv", j): 1.0}, {I("pv"): 1.0})
    bl.append(b)
    b = Block("q=ev*xv, r=ev*g", N)
    for i in range(d):
        b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("xv", i): 1.0}, {I("q", i): 1.0})
        b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("g", i): 1.0}, {I("r", i): 1.0})
    bl.append(b)
    if rule["kind"] == "hand":
        beta = float(rule["beta"]); b = Block("D=beta(q_i v_j + r_i z_j)", N)
        for k, (i, j) in enumerate(E):
            b.product({I("q", i): beta}, {I("v", j): 1.0}, {I("D", k): 1.0}); b.product({I("r", i): beta}, {I("z", j): 1.0}, {I("D", k): 1.0})
        bl.append(b)
    elif rule["kind"] == "learned":
        b = Block("f1=q_i v_j, f2=r_i z_j", N)
        for k, (i, j) in enumerate(E):
            b.product({I("q", i): 1.0}, {I("v", j): 1.0}, {I("f1", k): 1.0}); b.product({I("r", i): 1.0}, {I("z", j): 1.0}, {I("f2", k): 1.0})
        bl.append(b)
        p = rule["phi"]; Wg, Wv = np.asarray(p["Wg"]), np.asarray(p["Wv"]); bg, bv, u, c = np.asarray(p["bg"]), np.asarray(p["bv"]), np.asarray(p["u"]), float(np.asarray(p["c"]))
        b = Block("D=ReGLU_phi(f1,f2,B,diag) [PROTECTED higher rule]", N)
        for k, (i, j) in enumerate(E):
            dg = 1.0 if i == j else 0.0
            for h in range(len(u)):
                b.row({I("f1", k): Wg[h, 0], I("f2", k): Wg[h, 1], I("Br", k): Wg[h, 2]}, bg[h] + Wg[h, 3] * dg,
                      {I("f1", k): Wv[h, 0], I("f2", k): Wv[h, 1], I("Br", k): Wv[h, 2]}, bv[h] + Wv[h, 3] * dg, {I("D", k): u[h]})
            b.row({}, 1.0, {}, c, {I("D", k): 1.0})
        bl.append(b)
    elif rule["kind"] != "none": raise ValueError(rule["kind"])
    b = Block("u=Br+clip(D,+-dmax)", N)
    for k in range(n):
        b.row({}, 1.0, {I("Br", k): 1.0}, 0.0, {I("u", k): 1.0}); b.row({I("D", k): 1.0}, dmax, {}, 1.0, {I("u", k): 1.0})
        b.row({I("D", k): 1.0}, -dmax, {}, 1.0, {I("u", k): -1.0}); b.row({}, 1.0, {}, -dmax, {I("u", k): 1.0})
    bl.append(b)
    b = Block("t=relu(u+bmax)", N)
    for k in range(n): b.row({I("u", k): 1.0}, bmax, {}, 1.0, {I("t", k): 1.0})
    bl.append(b)
    b = Block("Bn=t-bmax-relu(t-2bmax)", N)
    for k in range(n): b.row({}, 1.0, {I("t", k): 1.0}, -bmax, {I("Bn", k): 1.0}); b.row({I("t", k): 1.0}, -2 * bmax, {}, 1.0, {I("Bn", k): -1.0})
    bl.append(b)
    arrs, man = {}, {"kind": "spd", "rule_kind": rule["kind"], "d": d, "entries": E, "dmax": dmax, "bmax": bmax, "eps": eps, "layout": L, "blocks": [], "out_slot": "Bn",
                     "rule": {k: (v if k != "phi" else {kk: np.asarray(vv).tolist() for kk, vv in v.items()}) for k, v in rule.items()}}
    for bi, blk in enumerate(bl):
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

def circuit_macs(circ):
    """Deployed arithmetic count per call: stored nonzeros of G, Vm, U (one multiply-add each) + one gate*value multiply per row."""
    tot = 0
    for b in circ.blocks: tot += b["G"].nnz + b["Vm"].nnz + b["U"].nnz + b["G"].shape[0]
    return int(tot)
