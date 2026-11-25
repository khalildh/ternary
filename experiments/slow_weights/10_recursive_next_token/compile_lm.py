"""COMPILE TIME ONLY. Two serialized residual-ReGLU circuits, S <- S + U @ (relu(G S + bg) * (Vm S + bv)).
U-CIRCUIT (column-batched: every column is one coordinate; the SAME arrays process learner coordinates and phi coordinates).
  inputs per column: s (signal), p (parameter value), gv (validation gradient entry; 0 when unused).
  ACTIVE array theta = phi (20) = CSR data of the tied read block (a view): ph <- phi in every column.
  m_k = relu(A_k.f); b_k = V_k.f; h_k = m_k b_k; d = sum_k u_k h_k = U_phi(s,p)           (fixed-gate ReLU rows + signed products)
  per-coordinate hypergradient terms: c[V_kj] = gv u_k m_k f_j, c[u_k] = gv h_k
  pw = clip(p + d, +-WMAX) (learner write);  pc = clip(p + clip(d, +-dmax), +-pmax) (phi write)
REDUCE-CIRCUIT (single column): H_q = sum_e c_q,e  (fixed rows gate 1, value = sum)."""
import json, numpy as np, scipy.sparse as sp
from compile_general import B as Block, tied
import urule_lm as R
Hh, F, NP, A = R.H, R.F, R.NPHI, R.A
vi = lambda k, j: k * F + j; ui = lambda k: Hh * F + k
def layout():
    spec = [("s", 1), ("p", 1), ("gv", 1), ("one", 1), ("ph", NP), ("m", Hh), ("b", Hh), ("h", Hh), ("d", 1), ("q", Hh), ("r", Hh), ("c", NP), ("pw", 1), ("uu", 1), ("tt", 1), ("pc", 1)]
    L, o = {}, 0
    for k, c in spec: L[k] = [o, o + c]; o += c
    L["dim"] = o; return L
def _ser(bl, arrs, man):
    for k_, blk in enumerate(bl):
        if isinstance(blk, dict) and blk.get("tied"):
            for k in ("G", "U"):
                M = blk[k]; arrs.update({f"b{k_}_{k}_data": M.data, f"b{k_}_{k}_indices": M.indices, f"b{k_}_{k}_indptr": M.indptr, f"b{k_}_{k}_shape": np.array(M.shape)})
            arrs.update({f"b{k_}_Vm_indices": blk["Vm_indices"], f"b{k_}_Vm_indptr": blk["Vm_indptr"], f"b{k_}_Vm_shape": blk["Vm_shape"], f"b{k_}_bg": blk["bg"], f"b{k_}_bv": blk["bv"]})
            man["blocks"].append({"name": blk["name"], "tied_active_P": True})
        else:
            M = blk.build() if hasattr(blk, "build") else blk
            for k in ("G", "Vm", "U"):
                X = M[k]; arrs.update({f"b{k_}_{k}_data": X.data, f"b{k_}_{k}_indices": X.indices, f"b{k_}_{k}_indptr": X.indptr, f"b{k_}_{k}_shape": np.array(X.shape)})
            arrs.update({f"b{k_}_bg": M["bg"], f"b{k_}_bv": M["bv"]}); man["blocks"].append({"name": getattr(blk, "name", M.get("name", "")), "tied_active_P": False})
def compile_U(path, phi0, dmax, pmax=R.PMAX, wmax=R.WMAX):
    L = layout(); N = L["dim"]; I = lambda k, j=0: L[k][0] + j; bl = []; P = lambda n: (bl.append(Block(n, N)) or bl[-1])
    b = P("one"); b.row({}, 1.0, {}, 1.0, {I("one"): 1.0})
    bl.append(tied("read phi -> ph [ACTIVE]", NP, N, [I("one")] * NP, [I("ph", q) for q in range(NP)], +1.0))
    gate = lambda k: ({I("s"): A[k, 0], I("p"): A[k, 1]}, A[k, 2])
    b = P("m=relu(Af); b=V f")
    for k in range(Hh):
        gd, gb = gate(k); b.row(gd, gb, {}, 1.0, {I("m", k): 1.0})
        b.product({I("ph", vi(k, 0)): 1.0}, {I("s"): 1.0}, {I("b", k): 1.0}); b.product({I("ph", vi(k, 1)): 1.0}, {I("p"): 1.0}, {I("b", k): 1.0})
        b.row({}, 1.0, {I("ph", vi(k, 2)): 1.0}, 0.0, {I("b", k): 1.0})
    b = P("h=relu(Af)*b")
    for k in range(Hh): gd, gb = gate(k); b.row(gd, gb, {I("b", k): 1.0}, 0.0, {I("h", k): 1.0})
    b = P("d=u.h; q=u*m; c[u]=gv*h")
    for k in range(Hh):
        b.product({I("ph", ui(k)): 1.0}, {I("h", k): 1.0}, {I("d"): 1.0}); b.product({I("ph", ui(k)): 1.0}, {I("m", k): 1.0}, {I("q", k): 1.0})
        b.product({I("gv"): 1.0}, {I("h", k): 1.0}, {I("c", ui(k)): 1.0})
    b = P("r=gv*q; pw=p+d; uu=p+clip(d,+-dmax)")
    for k in range(Hh): b.product({I("gv"): 1.0}, {I("q", k): 1.0}, {I("r", k): 1.0})
    b.row({}, 1.0, {I("p"): 1.0, I("d"): 1.0}, 0.0, {I("pw"): 1.0})
    b.row({}, 1.0, {I("p"): 1.0}, 0.0, {I("uu"): 1.0}); b.row({I("d"): 1.0}, dmax, {}, 1.0, {I("uu"): 1.0}); b.row({I("d"): 1.0}, -dmax, {}, 1.0, {I("uu"): -1.0}); b.row({}, 1.0, {}, -dmax, {I("uu"): 1.0})
    b = P("c[V]=r*f; pw clip; tt=relu(uu+pmax)")
    for k in range(Hh):
        b.product({I("r", k): 1.0}, {I("s"): 1.0}, {I("c", vi(k, 0)): 1.0}); b.product({I("r", k): 1.0}, {I("p"): 1.0}, {I("c", vi(k, 1)): 1.0}); b.row({}, 1.0, {I("r", k): 1.0}, 0.0, {I("c", vi(k, 2)): 1.0})
    b.row({I("pw"): 1.0}, -wmax, {}, 1.0, {I("pw"): -1.0}); b.row({I("pw"): -1.0}, -wmax, {}, 1.0, {I("pw"): 1.0}); b.row({I("uu"): 1.0}, pmax, {}, 1.0, {I("tt"): 1.0})
    b = P("pc=tt-pmax-relu(tt-2pmax)"); b.row({}, 1.0, {I("tt"): 1.0}, -pmax, {I("pc"): 1.0}); b.row({I("tt"): 1.0}, -2 * pmax, {}, 1.0, {I("pc"): -1.0})
    arrs, man = {}, {"kind": "U", "nphi": NP, "dmax": dmax, "pmax": pmax, "wmax": wmax, "layout": L, "blocks": [], "A": A.tolist()}
    _ser(bl, arrs, man); arrs["active_P"] = np.asarray(phi0, float).copy(); arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8); np.savez_compressed(path, **arrs)
def compile_reduce(path, n_coord):
    dim = NP * n_coord + NP; m = NP
    G = sp.csr_matrix((m, dim)); Vm = sp.csr_matrix((np.ones(NP * n_coord), np.arange(NP * n_coord), np.arange(0, NP * n_coord + 1, n_coord)), shape=(m, dim))
    U = sp.csr_matrix((np.ones(NP), (NP * n_coord + np.arange(NP), np.arange(NP))), shape=(dim, m))
    M = {"name": "H_q = sum_e c_q,e", "G": G, "Vm": Vm, "U": U, "bg": np.ones((m, 1)), "bv": np.zeros((m, 1))}
    arrs, man = {}, {"kind": "reduce", "n_coord": n_coord, "layout": {"c": [0, NP * n_coord], "H": [NP * n_coord, dim], "dim": dim}, "blocks": []}
    _ser([M], arrs, man); arrs["active_P"] = np.zeros(0); arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8); np.savez_compressed(path, **arrs)
def circuit_macs(circ, n_cols=1):
    return int(sum(b["G"].nnz + b["Vm"].nnz + b["U"].nnz + b["G"].shape[0] for b in circ.blocks) * n_cols)
