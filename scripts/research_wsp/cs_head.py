"""A copy-suppression head written into the grown layer 12 of next6-l8 (docs/weight_space_edit.md "A written
copy-suppression head"): no training; the integers come from statistics of the layer's input on the base model's own
dev transcripts.

runs/wsp/cs/g13 is next6-l8 grown by one appended layer (python -m grow --layers 13 --where append: W_o and C of the new
layer zero, the same logits bit for bit). Head HD (a global head, sink at position 0) of layer 12 gets:
  q, k (the 22 slow RoPE pairs 26..47, both halves: <= 6% rotation over 600 positions): c(h) = Pc h, Pc the top 44
      principal directions of the normed input h (the mean projected out), the same map for q and k, so q.k measures
      how alike two positions' states are (step 0, cs_probe.py: the turn-1 position that predicted the token being
      copied matches at 99%);
  k, the recency penalty (the 16 fastest pairs 0..15, first halves): q_i = A, k_i = -A from the near-constant input
      coordinate, so the score falls by A^2 sum_i cos(w_i (t - s)), largest at s = t and its neighbours;
  k, the role penalty (pair 25's first half): -B (user score of the key), so keys in user turns score low;
  v: Pv h, Pv the top 96 principal directions, made orthogonal to the sink's (BOS) state and the mean;
  o (head HD's columns): -alpha Pv^T, divided by the gain, in residual units (calibrated: rms of the layer's input).
Everything else of layer 12 stays zero (other heads' o columns, the cube C), so with alpha = 0 the model is next6-l8.

    uv run python scripts/research_wsp/cs_head.py --alpha 0.5 --gamma 1 --out runs/wsp/cs/h1

Python, not tern: numpy design over the reference forward (wsp.py), writing a checkpoint directory.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from tern import intref_train as RT  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

G13 = wsp.ROOT / "runs" / "wsp" / "cs" / "g13" / "step_03973"
RES = wsp.ROOT / "runs" / "wsp" / "res"
DH, D, L = 96, 768, 12
SLOW = list(range(30, 48))
GATE = list(range(26, 30))
FAST = list(range(0, 16))
ROLE = 25


def collect(M, tok):
    """Layer 12's normed input (real units) on the dev transcripts, with per-position roles."""
    res = json.load(open(RES / "base_dev.json"))["results"]
    H, role, bos = [], [], None
    for r in res:
        msgs = []
        for u_, rep in zip(r["turns"], r["replies"]):
            msgs += [{"role": "user", "content": u_}, {"role": "assistant", "content": rep}]
        ids = build_prompt(tok, msgs[:-1])[0] + tok.encode(r["replies"][-1])
        x = M.forward(ids, keep_probs=False)["rec"][f"{L - 1}.resid"]
        q8, a, _ = RT.inorm(x, M.g[f"{L}.ga"], M.cfg.D0)
        h = q8.astype(np.float64) * (a.astype(np.float64)[:, None] / 2 ** 24)
        # roles: 1 inside an assistant reply (after <|assistant|> up to its <|end|>), 0 elsewhere
        rl, cur = [], 0
        for t in ids:
            if t == 3:
                cur = 1
            elif t in (2, 4):
                cur = 0
            rl.append(cur)
        if bos is None:
            bos = h[0]
        H.append(h[1:])
        role.append(np.asarray(rl[1:]))
    for f in sorted((RES / "valwin").glob("valid_512_*.npy"))[:3]:      # plain text: role 0
        x = M.forward(np.load(f)[:384], keep_probs=False)["rec"][f"{L - 1}.resid"]
        q8, a, _ = RT.inorm(x, M.g[f"{L}.ga"], M.cfg.D0)
        h = q8.astype(np.float64) * (a.astype(np.float64)[:, None] / 2 ** 24)
        H.append(h[1:])
        role.append(np.full(len(h) - 1, 2))
    return np.concatenate(H), np.concatenate(role), bos


def readout_basis(M, k):
    """The top k directions of the final norm's input that the head reads: eigenvectors of (E gf)^T (E gf)."""
    E = M.W["E"].astype(np.float32) * (M.e["E"].astype(np.float32) / 2 ** 32)[:, None]
    gf = M.g["gf"].astype(np.float32) / 2 ** 16
    C = (E.T @ E).astype(np.float64) * np.outer(gf, gf)
    w, V = np.linalg.eigh(C)
    return V[:, ::-1][:, :k].T


def design(M, H, role, bos, alpha, gamma, A, B, vbasis="state", Csink=0.0):
    A, B, Csink = A * np.sqrt(DH), B * np.sqrt(DH), Csink * np.sqrt(DH)    # the scores are q.k / sqrt(DH): in logits
    Hall = H
    H = H[role != 2]
    mu = H.mean(0)
    mh = mu / np.linalg.norm(mu)
    Hc = H - np.outer(H @ mh, mh)                     # the mean direction projected out (a linear map: I - m m^T)
    U, S, Vt = np.linalg.svd(Hc - Hc.mean(0), full_matrices=False)
    Pc = Vt[:2 * len(SLOW)]                           # (44, D)
    # value basis: orthogonal to the mean and the sink's state
    Pv = Vt[:DH].copy() if vbasis == "state" else readout_basis(M, DH)
    for b in (mh, bos / np.linalg.norm(bos)):
        Pv -= np.outer(Pv @ b, b)
    scale = 1.0 / np.sqrt((Hc @ Pc.T).var(0).mean())  # content coordinates ~ unit variance
    const = int(np.argmax(np.abs(Hall.mean(0)) / (Hall.std(0) + 1e-9)))
    cval = Hall[:, const].mean()
    # the assistant-reply score: the mean difference between assistant-reply positions and everything else (user
    # turns, plain text: role 2), scaled so the two classes' means are 1 apart, centred between them
    asst = Hall[role == 1].mean(0) - Hall[role != 1].mean(0)
    sa, so = Hall[role == 1] @ asst, Hall[role != 1] @ asst
    gap = sa.mean() - so.mean()
    asst /= gap
    a_mid = 0.5 * (sa.mean() + so.mean()) / gap
    print(f"assistant score: separation {gap / (sa.std() + so.std()) * 2:.2f} sd; plain text "
          f"{((Hall[role == 2] @ asst) - a_mid).mean():+.2f}, user {((Hall[role == 0] @ asst) - a_mid).mean():+.2f}, "
          f"assistant {(sa / gap - a_mid).mean():+.2f}")

    Wq = np.zeros((DH, D))
    Wk = np.zeros((DH, D))
    for j, i in enumerate(SLOW):                      # content: pair i's two halves
        for half in (0, 1):
            row = Pc[2 * j + half] * scale * gamma
            row = row - mh * (row @ mh)
            Wq[i + 48 * half] = row
            Wk[i + 48 * half] = row
    for i in FAST:                                    # recency penalty from the constant coordinate
        Wq[i, const] = A / cval
        Wk[i, const] = -A / cval
    for i in GATE:                                    # role gate over 4 pairs: q const, k = assistant score - midpoint
        Wq[i, const] = np.sqrt(B / len(GATE)) / cval
        Wk[i] = np.sqrt(B / len(GATE)) * asst
        Wk[i, const] -= np.sqrt(B / len(GATE)) * a_mid / cval
    # the sink term (pairs GATE's second halves): q const, k = C x (the BOS score: 1 at the sink's state, ~0 elsewhere)
    bd = bos - Hall.mean(0)
    bsc = bd / (bd @ bd)
    boff = Hall.mean(0) @ bsc
    print(f"BOS score: sink {bos @ bsc - boff:.2f}, others {(Hall @ bsc - boff).mean():+.3f} +- {(Hall @ bsc).std():.3f}")
    for i in GATE:
        Wq[i + 48, const] = np.sqrt(Csink / len(GATE)) / cval
        Wk[i + 48] = np.sqrt(Csink / len(GATE)) * bsc
        Wk[i + 48, const] -= np.sqrt(Csink / len(GATE)) * boff / cval
    Wv = Pv * (1.0 / np.sqrt((H @ Pv.T).var(0).mean()))
    return {"Wq": Wq, "Wk": Wk, "Wv": Wv, "Pv": Pv, "alpha": alpha, "const": const}


def to_ints(Wreal, e_old_like):
    """Real weights (rows) -> int16 masters (int8 * 256) and per-row Q32 scales: real = W8 * e / 2^32."""
    m = np.abs(Wreal).max(1)
    m = np.where(m > 0, m, 1.0)
    W8 = np.round(Wreal / m[:, None] * 127)
    e = np.round(m / 127 * 2 ** 32)
    return (W8 * 256).astype(np.int64), e.astype(np.int64)


def write(d, M, out, hd, rms_scale):
    P = np.load(G13 / f"{L}.qkv.npy").astype(np.int64)
    e = np.load(G13 / f"{L}.qkv.e.npy").astype(np.int64)
    for off, W in ((0, d["Wq"]), (D, d["Wk"]), (2 * D, d["Wv"])):
        Pi, ei = to_ints(W, e)
        P[off + hd * DH: off + (hd + 1) * DH] = Pi
        e[off + hd * DH: off + (hd + 1) * DH] = ei
    # o: head hd's columns = -alpha Pv^T / gain, times the residual's rms at this layer (rms_scale), in residual units
    g = M.g[f"{L}.ga"].astype(np.float64) / 2 ** RT.R.F_G if hasattr(RT, "R") else M.g[f"{L}.ga"].astype(np.float64)
    Wo_real = -d["alpha"] * (d["Pv"].T / np.where(np.abs(g) > 0, g, 1)[:, None]) * rms_scale
    Po = np.zeros((D, D), np.int64)
    m = np.abs(Wo_real).max(1)
    m = np.where(m > 0, m, 1.0)
    Po[:, hd * DH:(hd + 1) * DH] = np.round(Wo_real / m[:, None] * 127) * 256
    eo = np.round(m / 127 * 2 ** 32).astype(np.int64)
    return wsp.save_ckpt(out, {f"{L}.qkv": P, f"{L}.qkv.e": e, f"{L}.o": Po, f"{L}.o.e": eo}, base=G13)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--A", type=float, default=3.0)
    ap.add_argument("--B", type=float, default=3.0)
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--rms", type=float, default=1.0, help="the output's scale (residual units per unit of h)")
    ap.add_argument("--C", type=float, default=0.0, help="the sink's score")
    ap.add_argument("--vbasis", default="state", choices=["state", "readout"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M, tok = wsp.Model(ckpt=G13), wsp.tokenizer()
    H, role, bos = collect(M, tok)
    d = design(M, H, role, bos, a.alpha, a.gamma, a.A, a.B, a.vbasis, a.C)
    step = write(d, M, a.out, a.head, a.rms)
    print(json.dumps({"step": str(step), "positions": len(H), "const_coord": d["const"]}))


if __name__ == "__main__":
    main()
