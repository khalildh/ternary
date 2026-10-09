"""Exact check: how many ternary Golay [11,6,5] codewords can be pairwise >= 8 apart?

The code is linear, so translating a subset by a codeword keeps all distances: WLOG the subset
contains 0, and we search for a max clique of the graph "Hamming distance >= 8" among the
codewords, starting from 0. Bitset branch and bound with a greedy-colouring bound (Tomita style).
Result: 9 (about 2-3 minutes in pure Python), so no 10 codewords with min distance 8 exist and
the best 10 have min distance 6 (Golay distances are 0, 5, 6, 8, 9, 11; 7 never occurs).

    uv run python ecoc/golay_clique.py [D]     # default D = 8
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_mnist as t  # noqa: E402

d = int(sys.argv[1]) if len(sys.argv) > 1 else 8
c = t.golay_python()
D = t.hamming_matrix(c, c)
W = (c != 0).sum(1)
A = D >= d
nbr = [sum(1 << int(j) for j in np.flatnonzero(A[i])) for i in range(len(c))]


def coloured(P):
    """Greedy colouring of the vertex bitset P: [(v, colour)] in colour order."""
    order, col, U = [], 0, P
    while U:
        col += 1
        Q = U
        while Q:
            v = (Q & -Q).bit_length() - 1
            Q &= ~(1 << v)
            Q &= ~nbr[v]
            U &= ~(1 << v)
            order.append((v, col))
    return order


best = [0]


def expand(R, P):
    for v, cnum in reversed(coloured(P)):
        if len(R) + cnum <= best[0]:
            return
        P2 = P & nbr[v]
        if P2:
            expand(R + [v], P2)
        elif len(R) + 1 > best[0]:
            best[0] = len(R) + 1
            print("clique of size", best[0], flush=True)
        P &= ~(1 << v)


t0 = time.time()
zero = int(np.where(W == 0)[0][0])
expand([zero], nbr[zero])
print(f"max number of Golay codewords pairwise >= {d} apart: {best[0]} ({time.time() - t0:.0f}s)")
