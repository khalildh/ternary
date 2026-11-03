# Depth attention on the integer hybrid (spec trainer A/B)

Depth-Attention (arXiv 2606.05014; Nanbeige's Depth-Hybrid-Attention): `Trainer(dattn=s, dmix=)` in
`tern/intref_hybrid.py` (`depth_mix`, `depth_mix_bwd`; tests `tests/test_dattn.py`). Not in the tern model yet.

Run (CPU, numpy spec, ~1.7 s/step on one core): TinyStories validation split (6.0M tokens: the last 300k held out),
a 2048-token BPE (`prep.py`), V 2048, D 128, 4 layers, 4 heads, F 24, KVQ 4, batch 8 x 128, 1500 steps (1.5M tokens),
warmup 75, cosine; same init and data order within a seed. Val: 65536 held-out tokens, nats per token.

| run | 500 | 1000 | 1500 |
|---|---|---|---|
| base, seed 1 | 3.5053 | 3.1056 | 2.9493 |
| dattn=2 softmax, seed 1 | 3.5126 | 3.1156 | 2.9483 (-0.0010) |
| dattn=2 uniform, seed 1 | 3.5205 | 3.1265 | 2.9641 (+0.0148) |
| dattn=2 softmax, v~ unquantized (dquant=0), seed 1 | 3.5220 | 3.1033 | 2.9425 (-0.0068) |
| base, seed 2 | 3.4911 | 3.1071 | 2.9547 |
| dattn=2 softmax, seed 2 | 3.5048 | 3.0947 | 2.9383 (-0.0164) |

Softmax depth mixing: behind early, ahead by the end (-0.001 and -0.016, mean -0.009); uniform mixing is worse.
Two seeds of a 4-layer model (two mixing layers, one source each) at 1.5M tokens: suggestive, not conclusive.
