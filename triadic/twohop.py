# Multi-hop recall from one triadic memory, by looping reads (DiscoLoop's question, hand-built memory).
# Facts (entity, relation, entity) are stored as counter writes C += x⊗y⊗z. A k-hop query
# (e, r1, ..., rk) reads the cube k times; between reads the result is handed to the next read as:
#   raw     the read vector itself, dense (a linear hand-off: the superposition of everything it hit)
#   topp    the memory's own cleanup: the p largest-magnitude positions with their signs
#   soft a  DiscoLoop's Φ: r̂ + a · Σ_e softmax(β cos(r, code_e)) ĉode_e (decode, re-encode, add)
#   top4    the 4 nearest entities' codes summed, weighted by score (no softmax: topk + take_wsum)
#   snap    the nearest entity's clean code (hard decode-then-encode; soft with a → ∞)
# The final read is decoded to the nearest entity for every variant.
# usage: twohop.py ENTITIES(comma list) RELATIONS HOPS(comma list) [BETA] [SEED]
import numpy as np, sys
n, p = 300, 10
ES = [int(a) for a in sys.argv[1].split(',')]
R = int(sys.argv[2])
HOPS = [int(a) for a in sys.argv[3].split(',')]
BETA = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
Q = 300
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = np.random.default_rng(SEED)

def codes(m):  # m sparse ternary codes as dense vectors (p of n positions, ±1)
    V = np.zeros((m, n), np.float32)
    for v in V: v[rng.choice(n, p, replace=False)] = rng.choice([-1, 1], p)
    return V

def run(E):
    ent, rel = codes(E), codes(R)
    nxt = rng.integers(E, size=(E, R))           # the graph: nxt[e, r] is e's r-neighbour
    C = np.zeros((n, n, n), np.int32)
    for r in range(R):                           # write all E facts of relation r
        yi = np.nonzero(rel[r])[0]; ys = rel[r][yi]
        for e in range(E):
            xi = np.nonzero(ent[e])[0]; xs = ent[e][xi]
            z = ent[nxt[e, r]]
            C[np.ix_(xi, yi)] += (xs[:, None] * ys[None, :])[:, :, None].astype(np.int32) * z.astype(np.int32)
    entn = ent / np.sqrt(p)
    slab = [np.einsum('ijk,j->ik', C[:, np.nonzero(rel[r])[0], :].astype(np.float32), rel[r][np.nonzero(rel[r])[0]]) for r in range(R)]

    def read(x, r):                              # x dense (n), relation code sparse
        return x @ slab[r]

    def handoff(v, kind, a=0.0):
        if kind == 'raw': return v
        if kind == 'topp':
            out = np.zeros(n, np.float32); i = np.argsort(-np.abs(v))[:p]; out[i] = np.sign(v[i]); return out
        cos = entn @ (v / (np.linalg.norm(v) + 1e-9))
        if kind == 'snap': return ent[np.argmax(cos)]
        if kind == 'top4':                       # integer-friendly: Σ of the 4 best codes weighted by score
            i = np.argsort(-cos)[:4]; return np.maximum(cos[i], 0) @ ent[i]
        w = np.exp(BETA * (cos - cos.max())); w /= w.sum()
        return v / (np.linalg.norm(v) + 1e-9) + a * (w @ entn)

    kinds = [('raw', 0), ('topp', 0), ('soft', 0.5), ('soft', 1), ('soft', 2), ('soft', 4), ('top4', 0), ('snap', 0)]
    res = {}
    for k in HOPS:
        starts = rng.integers(E, size=Q); paths = rng.integers(R, size=(Q, k))
        gold = starts.copy()
        for h in range(k): gold = nxt[gold, paths[:, h]]
        bridge = nxt[starts, paths[:, 0]]
        for kind, a in kinds:
            ok = okb = 0
            for q in range(Q):
                v = ent[starts[q]]
                for h in range(k):
                    v = read(v, paths[q, h])
                    if h == 0: okb += np.argmax(entn @ v) == bridge[q]
                    if h < k - 1: v = handoff(v, kind, a)
                ok += np.argmax(entn @ v) == gold[q]
            res[(k, kind, a)] = (ok / Q, okb / Q)
    return res

print(f"n={n} p={p}, R={R} relations, random ternary entity codes, plain counter writes, β={BETA}, seed {SEED}, {Q} queries")
print("accuracy of the k-hop answer (nearest entity to the last read); hop-1 = the bridge decoded after read 1")
for E in ES:
    res = run(E)
    for k in HOPS:
        h1 = res[(k, 'raw', 0)][1]
        row = '  '.join(f"{(kind if kind != 'soft' else f'soft{a:g}')}={res[(k, kind, a)][0]:.2f}"
                        for kind, a in [('raw', 0), ('topp', 0), ('soft', 0.5), ('soft', 1), ('soft', 2), ('soft', 4), ('top4', 0), ('snap', 0)])
        print(f"E={E:>5} facts/rel={E:>5} total={E*R:>6} hops={k} | hop-1 {h1:.2f} (hop-1^k {h1**k:.2f}) | {row}", flush=True)
