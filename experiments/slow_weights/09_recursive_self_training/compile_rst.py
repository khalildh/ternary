"""COMPILE TIME ONLY. Serializes the deployed recursive updater as residual ReGLU blocks
S <- S + U @ (relu(G S + bg) * (Vm S + bv)).  ONE active array theta = phi (20 numbers; mode fixed_self: [phi, phi0 copy]).
theta is the CSR data of the tied read blocks (views, not copies): each call reads the CURRENT phi into the stream.
Everything else is fixed rows: signed products relu(a)b - relu(-a)b = ab, fixed-gate ReLU rows for U's hidden units, ReLU clips.
Modes: 'rec' (self-update weights = current phi), 'fixed_self' (self-update weights = frozen phi0 copy; feedback ablation),
'none' (no self-update rows; dphi = 0).  Order inside ONE call (all reads of phi_t happen before any commit):
  wo=w; g=(w.x-y)x; m,b,h (U hidden on f_i=(g_i,wo_i,1)); w=clip(w+u.h,+-WMAX); e=(w.xv-yv)xv;
  H=dLv/dphi (one-step, through U_phi on the w coordinates); dphi_q=U_ps(H_q, phi_q); phin=clip(phi+clip(dphi,+-dmax),+-pmax)."""
import json, numpy as np
from compile_general import B as Block, tied
import urule as R
Hh, F, NP, A = R.H, R.F, R.NPHI, R.A
vi = lambda k, j: k * F + j; ui = lambda k: Hh * F + k
def layout(d):
    spec = [("w", d), ("x", d), ("y", 1), ("xv", d), ("yv", 1), ("one", 1), ("ph", NP), ("ps", NP), ("p", 1), ("wo", d), ("g", d), ("m", d * Hh), ("b", d * Hh),
            ("h", d * Hh), ("dw", d), ("pv", 1), ("e", d), ("em", d * Hh), ("c", Hh * F), ("H", NP), ("bb", NP * Hh), ("hh", NP * Hh), ("dphi", NP), ("uu", NP), ("tt", NP), ("phn", NP)]
    L, o = {}, 0
    for k, c in spec: L[k] = [o, o + c]; o += c
    L["dim"] = o; return L
def compile_rst(path, d, mode, phi0, dmax, pmax, wmax=R.WMAX):
    L = layout(d); N = L["dim"]; I = lambda k, j=0: L[k][0] + j; mi = lambda i, k: I("m", i * Hh + k); bi = lambda i, k: I("b", i * Hh + k)
    hi = lambda i, k: I("h", i * Hh + k); emi = lambda i, k: I("em", i * Hh + k); bbi = lambda q, k: I("bb", q * Hh + k); hhi = lambda q, k: I("hh", q * Hh + k)
    bl = []; P = lambda name: (bl.append(Block(name, N)) or bl[-1])
    b = P("one"); b.row({}, 1.0, {}, 1.0, {I("one"): 1.0})
    if mode == "fixed_self":
        bl.append(tied("read [phi | phi0copy] [ACTIVE]", 2 * NP, N, [I("one")] * (2 * NP), [I("ph", q) for q in range(NP)] + [I("ps", q) for q in range(NP)], +1.0))
    else:
        bl.append(tied("read phi -> ph [ACTIVE]", NP, N, [I("one")] * NP, [I("ph", q) for q in range(NP)], +1.0))
        if mode == "rec": bl.append(tied("read phi -> ps [ACTIVE, same array]", NP, N, [I("one")] * NP, [I("ps", q) for q in range(NP)], +1.0))
    b = P("p=w.x; wo=w")
    for j in range(d): b.product({I("w", j): 1.0}, {I("x", j): 1.0}, {I("p"): 1.0}); b.row({}, 1.0, {I("w", j): 1.0}, 0.0, {I("wo", j): 1.0})
    b = P("g=(p-y)x")
    for j in range(d): b.product({I("p"): 1.0, I("y"): -1.0}, {I("x", j): 1.0}, {I("g", j): 1.0})
    gate = lambda s, pp, k: ({s: A[k, 0], pp: A[k, 1]}, A[k, 2])
    b = P("U_phi on w coords: m=relu(Af), b=V f")
    for i in range(d):
        for k in range(Hh):
            gd, gb = gate(I("g", i), I("wo", i), k); b.row(gd, gb, {}, 1.0, {mi(i, k): 1.0})
            b.product({I("ph", vi(k, 0)): 1.0}, {I("g", i): 1.0}, {bi(i, k): 1.0}); b.product({I("ph", vi(k, 1)): 1.0}, {I("wo", i): 1.0}, {bi(i, k): 1.0})
            b.row({}, 1.0, {I("ph", vi(k, 2)): 1.0}, 0.0, {bi(i, k): 1.0})
    b = P("h=relu(Af)*b")
    for i in range(d):
        for k in range(Hh): gd, gb = gate(I("g", i), I("wo", i), k); b.row(gd, gb, {bi(i, k): 1.0}, 0.0, {hi(i, k): 1.0})
    b = P("dw=u.h; w+=dw")
    for i in range(d):
        for k in range(Hh): b.product({I("ph", ui(k)): 1.0}, {hi(i, k): 1.0}, {I("w", i): 1.0, I("dw", i): 1.0})
    b = P("w=clip(w,+-WMAX)")
    for i in range(d): b.row({I("w", i): 1.0}, -wmax, {}, 1.0, {I("w", i): -1.0}); b.row({I("w", i): -1.0}, -wmax, {}, 1.0, {I("w", i): 1.0})
    b = P("pv=w'.xv")
    for j in range(d): b.product({I("w", j): 1.0}, {I("xv", j): 1.0}, {I("pv"): 1.0})
    b = P("e=(pv-yv)xv")
    for j in range(d): b.product({I("pv"): 1.0, I("yv"): -1.0}, {I("xv", j): 1.0}, {I("e", j): 1.0})
    b = P("H[u_k]=sum_i e_i h_ik; em=e*m")
    for i in range(d):
        for k in range(Hh): b.product({I("e", i): 1.0}, {hi(i, k): 1.0}, {I("H", ui(k)): 1.0}); b.product({I("e", i): 1.0}, {mi(i, k): 1.0}, {emi(i, k): 1.0})
    b = P("c_kj=sum_i em_ik f_ij")
    for i in range(d):
        for k in range(Hh):
            b.product({emi(i, k): 1.0}, {I("g", i): 1.0}, {I("c", vi(k, 0)): 1.0}); b.product({emi(i, k): 1.0}, {I("wo", i): 1.0}, {I("c", vi(k, 1)): 1.0})
            b.row({}, 1.0, {emi(i, k): 1.0}, 0.0, {I("c", vi(k, 2)): 1.0})
    b = P("H[V_kj]=u_k c_kj")
    for k in range(Hh):
        for j in range(F): b.product({I("ph", ui(k)): 1.0}, {I("c", vi(k, j)): 1.0}, {I("H", vi(k, j)): 1.0})
    if mode in ("rec", "fixed_self"):
        b = P("SELF: U_ps on phi coords: bb=V_s f")
        for q in range(NP):
            for k in range(Hh):
                b.product({I("ps", vi(k, 0)): 1.0}, {I("H", q): 1.0}, {bbi(q, k): 1.0}); b.product({I("ps", vi(k, 1)): 1.0}, {I("ph", q): 1.0}, {bbi(q, k): 1.0})
                b.row({}, 1.0, {I("ps", vi(k, 2)): 1.0}, 0.0, {bbi(q, k): 1.0})
        b = P("SELF: hh=relu(A f)*bb")
        for q in range(NP):
            for k in range(Hh): gd, gb = gate(I("H", q), I("ph", q), k); b.row(gd, gb, {bbi(q, k): 1.0}, 0.0, {hhi(q, k): 1.0})
        b = P("SELF: dphi=u_s.hh")
        for q in range(NP):
            for k in range(Hh): b.product({I("ps", ui(k)): 1.0}, {hhi(q, k): 1.0}, {I("dphi", q): 1.0})
    b = P("uu=ph+clip(dphi,+-dmax)")
    for q in range(NP):
        b.row({}, 1.0, {I("ph", q): 1.0}, 0.0, {I("uu", q): 1.0}); b.row({I("dphi", q): 1.0}, dmax, {}, 1.0, {I("uu", q): 1.0})
        b.row({I("dphi", q): 1.0}, -dmax, {}, 1.0, {I("uu", q): -1.0}); b.row({}, 1.0, {}, -dmax, {I("uu", q): 1.0})
    b = P("tt=relu(uu+pmax)")
    for q in range(NP): b.row({I("uu", q): 1.0}, pmax, {}, 1.0, {I("tt", q): 1.0})
    b = P("phn=tt-pmax-relu(tt-2pmax)")
    for q in range(NP): b.row({}, 1.0, {I("tt", q): 1.0}, -pmax, {I("phn", q): 1.0}); b.row({I("tt", q): 1.0}, -2 * pmax, {}, 1.0, {I("phn", q): -1.0})
    arrs, man = {}, {"kind": "rst", "mode": mode, "d": d, "nphi": NP, "dmax": dmax, "pmax": pmax, "wmax": wmax, "layout": L, "blocks": [], "A": A.tolist()}
    for k_, blk in enumerate(bl):
        if isinstance(blk, dict):
            for k in ("G", "U"):
                M = blk[k]; arrs.update({f"b{k_}_{k}_data": M.data, f"b{k_}_{k}_indices": M.indices, f"b{k_}_{k}_indptr": M.indptr, f"b{k_}_{k}_shape": np.array(M.shape)})
            arrs.update({f"b{k_}_Vm_indices": blk["Vm_indices"], f"b{k_}_Vm_indptr": blk["Vm_indptr"], f"b{k_}_Vm_shape": blk["Vm_shape"], f"b{k_}_bg": blk["bg"], f"b{k_}_bv": blk["bv"]})
            man["blocks"].append({"name": blk["name"], "tied_active_P": True, "width": int(blk["Vm_shape"][0])})
        else:
            M = blk.build()
            for k in ("G", "Vm", "U"):
                X = M[k]; arrs.update({f"b{k_}_{k}_data": X.data, f"b{k_}_{k}_indices": X.indices, f"b{k_}_{k}_indptr": X.indptr, f"b{k_}_{k}_shape": np.array(X.shape)})
            arrs.update({f"b{k_}_bg": M["bg"], f"b{k_}_bv": M["bv"]})
            man["blocks"].append({"name": blk.name, "tied_active_P": False, "width": len(blk.rows)})
    phi0 = np.asarray(phi0, float).ravel(); arrs["active_P"] = np.concatenate([phi0, phi0]) if mode == "fixed_self" else phi0.copy()
    arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), np.uint8); np.savez_compressed(path, **arrs)
def circuit_macs(circ):
    tot = 0
    for b in circ.blocks: tot += b["G"].nnz + b["Vm"].nnz + b["U"].nnz + b["G"].shape[0]
    return int(tot)
