"""COMPILE TIME ONLY. Composite update circuit whose LEARNING-RULE weights are active tensors.

Learner: scalar linear regression p = w.x, loss 0.5(p-y)^2.  Inner rule (ACTIVE gains A, d entries):
    g = (p - y) x ;  w' = w - A * g
Meta rule (FIXED, protected): one-step hypergradient of validation loss Lv = 0.5(w'.xv - yv)^2
    dLv/dA_j = -(w'.xv - yv) xv_j g_j ;  A' = clip(A + clip(-beta dLv/dA, -dmax, dmax), amin, amax)
Block primitive: S <- S + U @ (relu(G S + bg) * (Vm S + bv)).
The vector A is stored ONCE and is the CSR data array of the Vm matrix of TWO blocks:
  'read_gains'  (hidden_j = relu(1) * A_j * one_j  -> a_r slot: the circuit reads its own weights)
  'apply_gains' (hidden_j = relu(1) * A_j * g_j    -> subtracted from w: the circuit USES them)"""
import json, numpy as np, scipy.sparse as sp

def layout(d):
    spec = [("w", d), ("x", d), ("y", 1), ("xv", d), ("yv", 1), ("one", d), ("a_r", d), ("p", 1), ("g", d),
            ("pv", 1), ("q", d), ("m", d), ("u", d), ("t", d), ("a_new", d)]
    L, o = {}, 0
    for k, n in spec: L[k] = [o, o + n]; o += n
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

def tied_block(name, L, src, dst, d, sign_out):
    """rows j: gate = bias 1, value = A_j * stream[src_j], out dst_j += sign_out * hidden.  Vm.data == A."""
    n = L["dim"]; G = sp.csr_matrix((n and np.zeros(0), np.zeros(0, int), np.zeros(d + 1, int)), shape=(d, n))
    Vm_idx = np.arange(L[src][0], L[src][0] + d); Vm_ptr = np.arange(d + 1)
    U = sp.csr_matrix(sp.coo_matrix((np.full(d, float(sign_out)), (np.arange(L[dst][0], L[dst][0] + d), np.arange(d))), shape=(n, d)))
    return {"name": name, "tied": True, "G": G, "bg": np.ones((d, 1)), "Vm_indices": Vm_idx, "Vm_indptr": Vm_ptr,
            "Vm_shape": np.array([d, n]), "bv": np.zeros((d, 1)), "U": U}

def compile_rule(path, d, beta, amin, amax, a0, dmax):
    L = layout(d); n = L["dim"]; I = lambda k, j=0: L[k][0] + j; blocks = []
    b = B("ones", n)
    for j in range(d): b.row({}, 1.0, {}, 1.0, {I("one", j): 1.0})
    blocks.append(b)
    blocks.append(tied_block("read_gains [ACTIVE A]", L, "one", "a_r", d, +1.0))
    b = B("p=w.x", n)
    for j in range(d): b.product({I("w", j): 1.0}, {I("x", j): 1.0}, {I("p"): 1.0})
    blocks.append(b)
    b = B("g=(p-y)x", n)
    for j in range(d): b.product({I("p"): 1.0, I("y"): -1.0}, {I("x", j): 1.0}, {I("g", j): 1.0})
    blocks.append(b)
    blocks.append(tied_block("apply_gains w-=A*g [ACTIVE A]", L, "g", "w", d, -1.0))
    b = B("pv=w'.xv", n)
    for j in range(d): b.product({I("w", j): 1.0}, {I("xv", j): 1.0}, {I("pv"): 1.0})
    blocks.append(b)
    b = B("q=(pv-yv)xv", n)
    for j in range(d): b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("xv", j): 1.0}, {I("q", j): 1.0})
    blocks.append(b)
    b = B("m=beta*q*g  (= -beta dLv/dA)", n)
    for j in range(d): b.product({I("q", j): beta}, {I("g", j): 1.0}, {I("m", j): 1.0})
    blocks.append(b)
    b = B("u=a_r+clip(m,-dmax,dmax)", n)
    for j in range(d):
        b.row({}, 1.0, {I("a_r", j): 1.0}, 0.0, {I("u", j): 1.0})
        b.row({I("m", j): 1.0}, dmax, {}, 1.0, {I("u", j): 1.0})
        b.row({I("m", j): 1.0}, -dmax, {}, 1.0, {I("u", j): -1.0})
        b.row({}, 1.0, {}, -dmax, {I("u", j): 1.0})
    blocks.append(b)
    b = B("t=relu(u-amin)", n)
    for j in range(d): b.row({I("u", j): 1.0}, -amin, {}, 1.0, {I("t", j): 1.0})
    blocks.append(b)
    b = B("a_new=amin+t-relu(t-(amax-amin))", n)
    for j in range(d):
        b.row({}, 1.0, {I("t", j): 1.0}, amin, {I("a_new", j): 1.0})
        b.row({I("t", j): 1.0}, -(amax - amin), {}, 1.0, {I("a_new", j): -1.0})
    blocks.append(b)
    arrs, man = {}, {"d": d, "beta": beta, "dmax": dmax, "amin": amin, "amax": amax, "layout": L, "blocks": [],
                     "active_tensor": "A (learning-rule gains): Vm.data of tied blocks", "proposal_slots": {"w": "w", "A": "a_new"}}
    for i, blk in enumerate(blocks):
        if isinstance(blk, dict):
            for k in ("G", "U"):
                A_ = blk[k]; arrs.update({f"b{i}_{k}_data": A_.data, f"b{i}_{k}_indices": A_.indices, f"b{i}_{k}_indptr": A_.indptr, f"b{i}_{k}_shape": np.array(A_.shape)})
            arrs.update({f"b{i}_Vm_indices": blk["Vm_indices"], f"b{i}_Vm_indptr": blk["Vm_indptr"], f"b{i}_Vm_shape": blk["Vm_shape"],
                         f"b{i}_bg": blk["bg"], f"b{i}_bv": blk["bv"]})
            man["blocks"].append({"name": blk["name"], "tied_active_A": True, "width": d})
        else:
            M = blk.build()
            for k in ("G", "Vm", "U"):
                A_ = M[k]; arrs.update({f"b{i}_{k}_data": A_.data, f"b{i}_{k}_indices": A_.indices, f"b{i}_{k}_indptr": A_.indptr, f"b{i}_{k}_shape": np.array(A_.shape)})
            arrs.update({f"b{i}_bg": M["bg"], f"b{i}_bv": M["bv"]})
            man["blocks"].append({"name": blk.name, "tied_active_A": False, "width": len(blk.rows)})
    arrs["active_A"] = np.full(d, float(a0))
    arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8)
    np.savez_compressed(path, **arrs)
