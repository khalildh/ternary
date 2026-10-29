"""tokens/s of draft-model speculative decoding relative to AR, in AR-step units (one d768 L12 step = 1).
Round: k-1 draft steps at cost c each, one verify pass over k rows at cost V(k); tokens per round with i.i.d.
per-token acceptance a: E = (1 - a^k) / (1 - a) (Leviathan et al.: k-1 drafts + the AR draw).
speedup = E / ((k-1) c + V(k)).
Verify pass costs (docs): measured on next6 under contention, pass_rows (the batched prefill's GEMM path) ~3.5 steps
for 8-16 rows; the mv path's many-row cost if a k-row causal mv kernel existed: 8 rows for different sequences cost
2.1 steps (600 vs 2250 tok/s at 1 / 8 rows, docs/integer_hybrid.md "Speed"); the dispatch-bound ideal ~1.3."""
def E(a, k): return (1 - a ** k) / (1 - a) if a < 1 else k
drafts = {  # name: (cost c per draft step, acceptance per token greedy, acceptance sampled 0.7 (coupled))
    "self-draft d=1 (measured: 3.28 tok/round k16; pass as draft)": None,
    "d192 L4 hybrid (c~0.25: latency floor ~30 dispatches)": (0.25, 0.55, 0.40),
    "d384 L4 hybrid (c~0.31 measured 1950 vs 600 tok/s)": (0.31, 0.65, 0.45),
    "early exit 4/12 + tuned-lens head (c~0.36)": (0.36, 0.50, 0.35),
    "n-gram / prompt-lookup (c~0; greedy loops: 4-gram rep 0.6)": (0.0, 0.60, 0.25),
    "n-gram, non-looping text (a~0.3)": (0.0, 0.30, 0.15),
}
for Vname, V in [("verify = prefill GEMM path, 3.5 steps (measured)", lambda k: 3.5),
                 ("verify = mv path, 8 rows = 2.1 steps (docs' multi-row scaling)", lambda k: 1 + 0.16 * (k - 1)),
                 ("verify = dispatch-bound ideal 1.3 steps", lambda k: 1.3)]:
    print("==", Vname)
    for name, d in drafts.items():
        if d is None:
            for k, tpr in [(16, 3.28), (8, 3.25)]:
                print(f"  {name:62s} k={k:2d}  greedy {tpr / (1 * V(k) + V(k)):.2f}x  (fill pass + verify pass, each V)")
            continue
        c, ag, asmp = d
        best = max(((E(ag, k) / ((k - 1) * c + V(k)), k) for k in (2, 3, 4, 6, 8, 12, 16)))
        bests = max(((E(asmp, k) / ((k - 1) * c + V(k)), k) for k in (2, 3, 4, 6, 8, 12, 16)))
        print(f"  {name:62s} greedy {best[0]:.2f}x @k{best[1]:<2d} (E={E(ag,best[1]):.2f})   temp0.7 {bests[0]:.2f}x @k{bests[1]}")
