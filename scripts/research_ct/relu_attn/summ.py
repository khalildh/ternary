import json, collections, numpy as np
rows = [json.loads(l) for l in open(__import__("pathlib").Path(__file__).with_name("relu_attn_runs.jsonl"))]
g = collections.defaultdict(list)
for r in rows: g[(r["T"], r["variant"])].append(r)
for (T, v), rs in sorted(g.items()):
    fin = np.array([r["log"][-1][1:] for r in rs]); half = np.array([r["log"][1][1] for r in rs])
    print(f"T={T} {v:7s} n={len(rs)} step{rs[0]['log'][-1][0]} loss {fin[:,0].mean():.3f}±{fin[:,0].std():.3f} "
          f"markov {fin[:,1].mean():.3f} copy {fin[:,2].mean():.3f} | mid {half.mean():.3f} | {np.mean([r['sec'] for r in rs]):.0f}s sat {sum(r['sat'] for r in rs)}")
