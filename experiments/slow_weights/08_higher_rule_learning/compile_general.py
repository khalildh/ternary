"""COMPILE TIME ONLY. Composite update circuit with an ACTIVE update map P (full d x d, or diagonal).
Learner p = w.x, g = (p - y) x,  w' = w - P g                       (P used as circuit weights)
Fixed meta rule (validation example xv, yv):  Lv = 0.5 (w'.xv - yv)^2
  dLv/dP_ij = -(w'.xv - yv) xv_i g_j ;  m = -beta dLv/dP (masked to active entries)
  P' = clip(P + clip(m, -dmax, dmax), -pmax, pmax)
Primitive: S <- S + U @ (relu(G S + bg) * (Vm S + bv)). The active vector P (one entry per active (i,j))
is the CSR data array of Vm in two blocks: read_P (P -> stream) and apply_P (w -= P g)."""
import json, numpy as np, scipy.sparse as sp

def active_entries(d, structure):
    return [(i, j) for i in range(d) for j in range(d) if structure == "full" or i == j]

def layout(d, n):
    spec = [("w", d), ("x", d), ("y", 1), ("xv", d), ("yv", 1), ("one", 1), ("Pr", n), ("p", 1), ("g", d),
            ("pv", 1), ("q", d), ("m", n), ("u", n), ("t", n), ("Pn", n)]
    L, o = {}, 0
    for k, c in spec: L[k] = [o, o + c]; o += c
    L["dim"] = o; return L

class B:
    def __init__(self, name, dim): self.name, self.dim, self.rows = name, dim, []
    def row(self, gate, gb, value, vb, out): self.rows.append((gate, gb, value, vb, out))
    def product(self, gate, value, out):
        n = lambda q: {k: -v for k, v in q.items()}
        self.row(gate, 0.0, value, 0.0, out); self.row(n(gate), 0.0, value, 0.0, n(out))
    def build(self):
        m, n = len(self.rows), self.dim
        G, V, U = sp.lil_matrix((m, n)), sp.lil_matrix((m, n)), sp.lil_matrix((n, m)); bg, bv = np.zeros((m, 1)), np.zeros((m, 1))
        for r, (g, gb, v, vb, o) in enumerate(self.rows):
            for k, c in g.items(): G[r, k] += c
            for k, c in v.items(): V[r, k] += c
            for k, c in o.items(): U[k, r] += c
            bg[r], bv[r] = gb, vb
        return {"G": G.tocsr(), "bg": bg, "Vm": V.tocsr(), "bv": bv, "U": U.tocsr()}

def tied(name, n_rows, dim, vm_cols, out_rows, out_sign):
    G = sp.csr_matrix((np.zeros(0), np.zeros(0, int), np.zeros(n_rows + 1, int)), shape=(n_rows, dim))
    U = sp.csr_matrix(sp.coo_matrix((np.full(n_rows, float(out_sign)), (np.asarray(out_rows), np.arange(n_rows))), shape=(dim, n_rows)))
    return {"name": name, "tied": True, "G": G, "bg": np.ones((n_rows, 1)), "bv": np.zeros((n_rows, 1)), "U": U,
            "Vm_indices": np.asarray(vm_cols, dtype=np.int32), "Vm_indptr": np.arange(n_rows + 1, dtype=np.int32), "Vm_shape": np.array([n_rows, dim])}

def compile_general(path, d, structure, beta, dmax, pmax, P0):
    E = active_entries(d, structure); n = len(E); L = layout(d, n); N = L["dim"]; I = lambda k, j=0: L[k][0] + j
    blocks = []
    b = B("one", N); b.row({}, 1.0, {}, 1.0, {I("one"): 1.0}); blocks.append(b)
    blocks.append(tied("read_P [ACTIVE P]", n, N, [I("one")] * n, [I("Pr", k) for k in range(n)], +1.0))
    b = B("p=w.x", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("x", j): 1.0}, {I("p"): 1.0})
    blocks.append(b)
    b = B("g=(p-y)x", N)
    for j in range(d): b.product({I("p"): 1.0, I("y"): -1.0}, {I("x", j): 1.0}, {I("g", j): 1.0})
    blocks.append(b)
    blocks.append(tied("apply_P w-=P g [ACTIVE P]", n, N, [I("g", j) for (_, j) in E], [I("w", i) for (i, _) in E], -1.0))
    b = B("pv=w'.xv", N)
    for j in range(d): b.product({I("w", j): 1.0}, {I("xv", j): 1.0}, {I("pv"): 1.0})
    blocks.append(b)
    b = B("q=(pv-yv)xv", N)
    for i in range(d): b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("xv", i): 1.0}, {I("q", i): 1.0})
    blocks.append(b)
    b = B("m_ij=beta*q_i*g_j", N)
    for k, (i, j) in enumerate(E): b.product({I("q", i): beta}, {I("g", j): 1.0}, {I("m", k): 1.0})
    blocks.append(b)
    b = B("u=Pr+clip(m,+-dmax)", N)
    for k in range(n):
        b.row({}, 1.0, {I("Pr", k): 1.0}, 0.0, {I("u", k): 1.0})
        b.row({I("m", k): 1.0}, dmax, {}, 1.0, {I("u", k): 1.0})
        b.row({I("m", k): 1.0}, -dmax, {}, 1.0, {I("u", k): -1.0})
        b.row({}, 1.0, {}, -dmax, {I("u", k): 1.0})
    blocks.append(b)
    b = B("t=relu(u+pmax)", N)
    for k in range(n): b.row({I("u", k): 1.0}, pmax, {}, 1.0, {I("t", k): 1.0})
    blocks.append(b)
    b = B("Pn=t-pmax-relu(t-2pmax)", N)
    for k in range(n):
        b.row({}, 1.0, {I("t", k): 1.0}, -pmax, {I("Pn", k): 1.0})
        b.row({I("t", k): 1.0}, -2 * pmax, {}, 1.0, {I("Pn", k): -1.0})
    blocks.append(b)
    arrs, man = {}, {"d": d, "structure": structure, "entries": E, "beta": beta, "dmax": dmax, "pmax": pmax,
                     "layout": L, "blocks": [], "kind": structure, "out_slot": "Pn"}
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
    P0 = np.asarray(P0, float)
    arrs["active_P"] = np.array([P0[i, j] for (i, j) in E])
    arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8)
    np.savez_compressed(path, **arrs)
