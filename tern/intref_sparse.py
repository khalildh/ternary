"""Block-sparse prefill attention, the spec (docs/latent_sparse_attention.md "Block-sparse prefill";
examples/hybrid_int_gen.tern sattn=, kernels sp_kst / sp_sel and ps_* over a block table).

The batched prefill's chunk of C >= 8 positions from p0 is cut into query blocks of QBLK = 64 positions (p0 + 64 i ..;
the last may be shorter). The keys are cut into blocks of KBLK = 64 positions from 0. Each query block of a global
head (W = 0) reads only some key blocks:
- block 0 (the sinks);
- every block from the window's start through the block of the query block's last position. The window's start is
  the key max(0, a + 1 - win), where a is the query block's first position (so every query sees at least its
  last `win` keys);
- the nsel other blocks with the highest score. The score of a block is the Quest bound
  sum_d max(qs_d kmax_d, qs_d kmin_d). Here qs is the sum of the block's queries q^ (s_q n_q; int32 q: q itself),
  and kmax / kmin are the per-dimension max and min of the block's keys k^ = s_j n_j. All integers. Ties go to the
  later block.
The causal mask applies on top. Local heads (W > 0), chunks of fewer than 8 positions, steps and block-diffusion
steps read every key, as before.

The training-free reading of Latent Sparse Attention (Prefrontal AI, arXiv 2610.42147) at the granularity of the GPU
prefill's tiles: whole 64-key blocks per 64-query block, chosen by an integer upper bound on the block's best score.
"""

import numpy as np

I64 = np.int64
KBLK = 64
QBLK = 64


def nslots(win, nsel):
    """The table slots per (row, head, query block): an upper bound on the blocks read, a multiple of 4 (a virtual
    chunk of the ps_* kernels: 4 blocks = 256 keys). Block 0, at most (win + 62) // 64 + 2 window blocks (a query
    block of 64 positions and its window, at any alignment), and nsel chosen ones."""
    n = 3 + (win + 62) // KBLK + nsel
    return 4 * -(-n // 4)


def block_stats(ke, L):
    """Per key block of the L keys ke (L, R, H, DH) int64: the per-dimension max and min (NB, R, H, DH); padding
    (past L) excluded."""
    nb = -(-L // KBLK)
    pad = nb * KBLK - L
    big = I64(1) << 50
    hi = np.concatenate([ke, np.full((pad,) + ke.shape[1:], -big, I64)]) if pad else ke
    lo = np.concatenate([ke, np.full((pad,) + ke.shape[1:], big, I64)]) if pad else ke
    sh = (nb, KBLK) + ke.shape[1:]
    return hi.reshape(sh).max(1), lo.reshape(sh).min(1)


def select(qs, kmax, kmin, p0, a, b, win, nsel):
    """The key blocks (ascending) one head's query block reads: positions p0 + a .. p0 + b - 1 of the chunk, qs the
    sum of their queries (DH,), kmax / kmin the head's block statistics (NB, DH)."""
    last = p0 + b - 1
    nkb = last // KBLK + 1
    wfirst = max(0, p0 + a + 1 - win) // KBLK
    chosen = {0} | set(range(wfirst, nkb))
    cand = list(range(1, wfirst))
    if cand and nsel > 0:
        sc = np.where(qs[None, :] >= 0, qs[None, :] * kmax[cand], qs[None, :] * kmin[cand]).sum(1)
        order = sorted(range(len(cand)), key=lambda i: (-int(sc[i]), -cand[i]))
        chosen |= {cand[i] for i in order[:nsel]}
    return sorted(chosen)


def keep(qe, ke, p0, C, win, nsel, glob):
    """(C, R, H, L) bool: the keys each query of the chunk reads (before the causal mask). qe (C, R, H, DH) the
    chunk's queries q^, ke (L, R, H, DH) the cache's keys k^ (L = p0 + C), glob (H,) bool: the global heads (the
    others read every key)."""
    C_, R, H, DH = qe.shape
    L = ke.shape[0]
    out = np.ones((C, R, H, L), bool)
    if C < 8:
        return out
    kmax, kmin = block_stats(ke, L)
    for r in range(R):
        for h in range(H):
            if not glob[h]:
                continue
            for a in range(0, C, QBLK):
                b = min(C, a + QBLK)
                qs = qe[a:b, r, h].sum(0)
                cols = np.zeros(L, bool)
                for blk in select(qs, kmax[:, r, h], kmin[:, r, h], p0, a, b, win, nsel):
                    cols[blk * KBLK:(blk + 1) * KBLK] = True
                out[a:b, r, h] = cols[None, :]
    return out
