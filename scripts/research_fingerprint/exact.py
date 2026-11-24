import numpy as np, hooked, inthybrid as IH
from paths import VALID
m = hooked.model()
txt = [s.strip() for s in open(VALID).read().split('<|endoftext|>')[:3]]
ids = [hooked.encode(s, 40) for s in txt]
T = min(map(len, ids))
a, b = IH.Decoder(m, 3, T), hooked.Hooked(m, 3, T)
for t in range(T):
    la = a.step([i[t] for i in ids]); lb = b.step([i[t] for i in ids], lambda *x: None)
    assert (la == lb).all(), t
print("bit-exact over", T, "positions x 3 rows")
