import math
def limb(a, b, L):
    """min passes: a, b magnitude bits; pieces <= 11 bits (fp16 exact |x|<=2048), L * 2^(wa+wb) <= 2^24."""
    if a == 0 or b == 0: return 0, None
    best = None
    for wa in range(1, 12):
        for wb in range(1, 12):
            if L * 2 ** (wa + wb) <= 2 ** 24:
                n = math.ceil(a / wa) * math.ceil(b / wb)
                if best is None or n < best[0]: best = (n, (wa, wb))
    return best
def rns(res_bits, L):
    # symmetric residues |r| <= m/2 <= 2048, L * (m/2)^2 <= 2^24; need prod m > 2^(res_bits+1)
    m = min(4096, int(2 * math.sqrt(2 ** 24 / L)))
    # pick pairwise-coprime moduli downward (odd primes / coprimes)
    mods, x = [], m
    while sum(math.log2(q) for q in mods) <= res_bits + 1:
        if all(math.gcd(x, q) == 1 for q in mods): mods.append(x)
        x -= 1
    return len(mods), mods[0]
def int32_slice(a, b):
    # longest L with L * 2^a * 2^b < 2^31 (a, b magnitude bits: |x| < 2^a)
    return 2 ** max(0, 31 - a - b)
if __name__ == "__main__":
    import sys
    T, DH = 1024, 96
    lg = math.log2
    dSp = 32.1 - lg(DH) / 2         # dS' worst (spec docstring)
    rows = {  # name: (A bits, B bits, result bits worst, note)
      "dQ  dS'.k^ (B=k^ 20b)": (math.ceil(dSp), 20, 53),
      "dQ  (dS' s).t, KVQ=1":  (math.ceil(dSp) + 20, 1, 53),
      "dK  dS'^T.q":           (math.ceil(dSp), 20, 62),
      "dV  P^T.dO":            (16, 31, 15 + 31 + 10),
      "PV  (P s).t, KVQ=1":    (16 + 20, 1, 36),
      "PV  P.v^":              (16, 20, 36),
    }
    print(f"{'product':24} {'A':>3} {'B':>3} {'int32 L':>8} | limb L=32 / L=8   | RNS L=32 / L=8 (res bits)")
    for n, (a, b, r) in rows.items():
        l32, l8 = limb(a, b, 32), limb(a, b, 8)
        print(f"{n:24} {a:3} {b:3} {int32_slice(a, b):8} | {l32[0]:2} {l32[1]} / {l8[0]:2} {l8[1]} | {rns(r,32)[0]} / {rns(r,8)[0]}  ({r})")
