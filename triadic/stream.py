# Store now, consolidate later, with facts arriving in two halves.
#   A: the first half of the facts is written plainly, then consolidated with delta passes (replay).
#   B: the second half arrives; it is written online (plain, or one delta write each), no replay.
#   C: all facts are replayed with delta passes.
# Reports exact recall (overlap) of own facts for the old and new halves, and generalization to
# held-out cities, after each phase. Float cells; setup as delta.py.
# usage: python stream.py <s list> <replay passes> <online rule: plain|delta>
import sys
import numpy as np
import delta as D

def own_queries(trip, ids):
    return [(trip[t][0], trip[t][1], trip[t][2]) for t in ids if trip[t][3] == 'own']

if __name__ == '__main__':
    if len(sys.argv) > 4: D.NC, D.RC, D.RS, D.Q = 2, 5, 5, 20   # smoke
    passes, online = int(sys.argv[2]), sys.argv[3]
    print(f"n={D.n} p={D.p}, {D.NC} countries x {D.CPC} cities; replay passes {passes}; online writes: {online}")
    print(f"{'s':>2} {'phase':<34} | {'old own':>11} | {'new own':>11} | {'held-out':>11}")
    for s in [int(a) for a in sys.argv[1].split(',')]:
        trip, G, K, S = D.build(s)
        perm = D.rng.permutation(len(trip))
        old, new = perm[:len(trip)//2], perm[len(trip)//2:]
        qo = [own_queries(trip, old)[i] for i in D.rng.choice(len(own_queries(trip, old)), D.Q, replace=False)]
        qn = [own_queries(trip, new)[i] for i in D.rng.choice(len(own_queries(trip, new)), D.Q, replace=False)]
        st = D.new_state('delta')
        f = lambda v: f"{v[0]:.2f} ({v[1]:.2f})"
        def report(phase):
            C = st['C']
            print(f"{s:>2} {phase:<34} | {f(D.score(C, qo)):>11} | {f(D.score(C, qn)):>11} | {f(D.score(C, G)):>11}", flush=True)
        D.run(trip, 'plain+delta', 1, st, old);                         report('A: old written plainly')
        D.run(trip, 'delta', passes, st, D.rng.permutation(old));       report(f'A: + {passes} delta replay passes (old)')
        if online == 'plain': D.run(trip, 'plain', 1, st, new)
        else:                 D.run(trip, 'delta', 1, st, new)
        report(f'B: new written online ({online})')
        D.run(trip, 'delta', passes, st, D.rng.permutation(perm));      report(f'C: + {passes} delta replay passes (all)')
