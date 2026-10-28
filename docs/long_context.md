# Long contexts: the integer hybrid past its trained 1024 positions

The d768 hybrid trains on 1024-token windows with RoPE (Q14 integer tables, base 10000, head dim 96). Its weights do
not depend on the context length, and the forward is exact at any T: the attention's sums and the integer softmax
hold for longer rows (docs/integer_hybrid.md, the bounds; `Cfg`'s T ≤ 1024 bounds only the training backward), and
the decoder runs any `tmax` on its GPU matrix-vector path (docs/integer_hybrid.md "Long contexts"). Causal attention
and relative RoPE make the first 1024 positions of a longer context bit-identical to a 1024-token run. What does not
come free is quality past 1024: the model never saw a query-key distance above 1023.

Measured on runs/mix-d768-l12-v3-decay100m/step_268556 (the 100M-token decay of v3), loss per token (nats) by
position bucket on random windows of data/mix/text/gutenberg.valid.txt (book text: long documents), no training.

## RoPE variants

With s = T / 1024 and θ_j = 10000^(−2j / 96):

- plain: θ_j (the trained table).
- PI (position interpolation): θ_j / s.
- NTK-aware: base 10000 · s^(96 / 94).
- YaRN: by-parts interpolation, r_j = 1024 / (2π / θ_j), γ_j = clip((r_j − 1) / 31, 0, 1),
  θ'_j = (1 − γ_j) θ_j / s + γ_j θ_j (high frequencies kept, low ones interpolated), and the attention temperature
  (0.1 ln s + 1)² applied to q only (K is quantized per head vector, which would divide a scale on k out).

Tables: Q14 cos / sin rounded as tern's (`scripts/research/ctxlen.py` `table()`, the plain table equal to
tern/intref_hybrid.py `rope_table` bit for bit); in the decoder `rope=yarn yarn=L` (examples/hybrid_int_gen.tern).

## Results

T = 2048, 16 windows (CPU, exact numpy forward, `scripts/research/ctxlen.py CKPT 2048 16 plain,pi,ntk,yarn`):

| RoPE | 0–256 | 256–512 | 512–1024 | 1024–1536 | 1536–2048 |
|---|---:|---:|---:|---:|---:|
| plain | 3.815 | 3.624 | 3.541 | 3.934 | 4.739 |
| PI | 4.321 | 4.206 | 4.151 | 4.202 | 4.054 |
| NTK | 3.847 | 3.656 | 3.556 | 3.563 | 3.559 |
| **YaRN** | 3.838 | 3.649 | 3.555 | 3.562 | **3.450** |

T = 4096, 8 windows (CPU):

| RoPE | 0–256 | 512–1024 | 1024–1536 | 1536–2048 | 2048–3072 | 3072–4096 |
|---|---:|---:|---:|---:|---:|---:|
| plain | 3.807 | 3.614 | 3.963 | 4.898 | 5.159 | 5.376 |
| NTK | 3.916 | 3.683 | 3.635 | 3.630 | 3.608 | 4.441 |
| **YaRN** | 3.880 | 3.673 | 3.619 | 3.615 | 3.555 | **3.581** |

T = 8192, 8 windows (GPU decoder, per-position logits of `check=`; `scripts/research/ctxgpu.py 8192 8 plain,yarn`;
the GPU and the CPU forward agree, e.g. at T = 2048 on 2 windows: plain 1024–2048 4.203, YaRN 3.408):

| RoPE | 0–256 | 256–512 | 512–1024 | 1024–2048 | 2048–4096 | 4096–6144 | 6144–8192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 3.815 | 3.633 | 3.592 | 4.464 | 5.318 | 5.645 | 5.703 |
| **YaRN** | 3.915 | 3.751 | 3.712 | 3.733 | 3.670 | 3.745 | **3.661** |

- Plain RoPE breaks right past the trained length: +0.4 nats at 1024–1536, +1.2 at 1536–2048, 5.7 by 8k.
- PI without training costs ~0.5 nats everywhere (the high frequencies, which carry local order, are compressed).
- NTK holds to about 3k at s = 4 and breaks in the last quarter (4.44).
- **YaRN holds to the full window at 2×, 4× and 8×**: the last bucket is at or below the trained-range loss under
  YaRN. Its price is at short range and grows with the stretch: about +0.02 nats in the first 1024 positions at
  T = 2048, +0.06 at 4096, +0.10–0.12 at 8192. A request should take the smallest yarn length that covers it (the
  first 1024 positions are bit-identical to the trained model only with the plain table); a short fine-tune at the
  target length (YaRN's own recipe) would be expected to remove most of the short-range cost (not run).
- Noise: 8–16 windows of one corpus, about ±0.05 nats per bucket.

## Exact decoding far past the trained length

Three changes (docs/integer_hybrid.md "Long contexts", "Integer RoPE tables"; `tests/test_longctx.py`), each keeping
the spec and every tern implementation equal bit for bit and every existing checkpoint's integers unchanged by default:

- `pbits=N` (`hybrid_int_gen`, the reference `Decoder(pbits=)`): the global heads' probabilities in QN instead of Q15
  (`auto`: 15 + ⌈log2(tmax/1024)⌉ ≤ 24). On next6-l8's global heads Q15 loses 0.13 % → 1.1 % → 2.1 % of a row's mass
  to rounding at 2K → 8K → 16K (`scripts/research/ctx256k.py`); QN shrinks that by ~2^(N − 15).
- The RoPE / YaRN tables from integers (`tern/std/ropeint.tern`), the same on every machine, are the default
  everywhere; libm's (machine-dependent) only with `rope_int=0` (a run trained so keeps `ropeint.npy = [0]`). They
  equal glibc's libm tables at every table the existing checkpoints use (to 2·L, DH 16..128) and differ in 2
  near-tie q entries of 25M at 256K. The existing checkpoints were trained on a Mac: confirm
  `uv run python scripts/research/ropeint_diff.py --checkpoints` prints `total differing entries: 0` there.
- YaRN past the checkpoint's L: `tmax` > L takes L = `tmax` over the same T0 (a note says so; the output lines record
  `rope=yarn:L/T0:stretched`). next6-l8 (L 8192) with its own tables breaks right past 8K; with L = 16384 passkey 2/3 at
  16K, incl. 14.7K back.

```sh
./build/hybrid_int_gen runs/next6-l8-final-full/step_03973 tmax=262144 pbits=auto idsfile=long.npy score=s
```

## Retrieval

Lower loss at long range is the model using distant context in general, not exact lookup. Passkey retrieval and
40-pair key-value recall (MQAR) — `python -m trimem eval` on branch `trimem` (docs/trimem.md there) — the model
alone: passkey 0.00 at 512, 1024, 2048 and 4096 positions (plain and YaRN); MQAR 0.19 / 0.06 at 512 / 1024, 0.00
past. The base model does not retrieve a planted number even inside its window (log-prob of the passkey's digits
−9.3 at 512 positions; −25 to −28 past 1024 with plain RoPE, −11 to −13 with YaRN). Exact recall at these lengths
comes from the triadic side memory (docs/trimem.md on that branch), not from the attention.

## Speed

The decoder's GPU path at any context (docs/integer_hybrid.md "Long contexts"), step_268556, 1 row, greedy, 128
new tokens: prompt 900 / 1900 / 3900 / 8000 tokens: 1.8 / 4.0 / 9.2 / 22.7 s, generation 399 / 414 / 350 / 260
tokens/s (at ≤ 1024: ~440 tokens/s). Before that change the decoder fell back past 1024 to a slower kernel that also
overflowed its 1024-entry score buffer (65 / 44 / 27 tokens/s, wrong output). `rope=yarn` runs at plain's speed
(1900 / 8000-token prompts: 3.59 / 18.09 s and 505 / 347 tokens/s vs plain 3.57 / 17.98 s and 508 / 353; an
apparent 9× slowdown measured earlier was GPU contention with another job). Prefill runs one decode step per prompt
token (batched prefill: in progress).

## Fine-tuning at 4k (training)

The integer trainer trains windows up to 8192 exactly (docs/integer_hybrid.md "Long windows": the bounds, dK̂'s exact
block sums), with two options for long windows:

- `attn=recompute`: no T × T tensor kept per layer (the backward recomputes the probabilities from each row's m and
  Ss by chunks of query rows; the same integers as the stored attention, bit for bit). The stored attention needs
  B·H·T²·4 bytes per layer for P plus ~5× that of scratch: 9 GB at T 4096 B 1, 36 GB at B 4.
- `rope=yarn` (`yarn=L`, default the window; `yarn_base=T0`, default the `from=` checkpoint's 1024): the decoder's YaRN
  tables (q with the temperature, k plain), so the fine-tuned model decodes with exactly the tables it was trained on;
  the run keeps them in `RUN/rope.npy`, which `hybrid_int_gen` reads for its checkpoints (default `rope=yarn yarn=L`
  over T0; `rope=plain` overrides).

Data: `data/longdoc` (`train.bin` = `data/mix/tokens/train.gutenberg.bin`, 84.6M tokens in 752 books, ~112k tokens
each; `valid.bin` = `data/mix/valid_gutenberg.bin`, 14 books; the mix tokenizer): windows of 4096 rarely cross a
document boundary there (in `data/mix/train.bin` the documents average ~1k tokens, so most 4k windows would span
several unrelated documents).

Measured (docs/integer_hybrid.md "Long windows" has the table; d768, 400k-token runs): 4096 × 1 trains at ~1920
tokens/s with a 5.8 GB heap (1024 × 4: 4150 stored, 3950 recomputed), 8192 × 1 at ~1130 tokens/s with 8.5 GB; the
val loss at 4096 (65536 tokens of book windows) went 3.761 (YaRN, no training) → 3.721 after 400k tokens with
`from_opt=1`, and at 8192 3.844 → 3.741.

The 4k fine-tune (about 87 min per 10M tokens at 1920 tokens/s, plus ~1 min per checkpoint's val and save; 8k: ~2.5 h
per 10M):

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
./build/hybrid_int_train train runs/mix-d768-yarn4k from=runs/mix-d768-l12-v3-decay100m/step_268556 from_opt=1 \
    data=data/longdoc seq=4096 batch=1 rope=yarn yarn=4096 attn=recompute \
    tokens=10000000 lr=268435 sched=wsd decay=0.2 seed=2
./build/hybrid_int_gen runs/mix-d768-yarn4k/step_02442 tokenizer=data/mix/tokenizer.json tmax=4096 text="..."   # YaRN from rope.npy
```

(`batch=2` fits in ~8 GB and keeps 8192 tokens per step; books only drift the model toward book text, so a mix with
`data/mix`'s documents would be the next step.)

## Files

`scripts/research/ctxlen.py` (CPU: T, windows, modes; the per-head attention and the chunked FFN keep T = 8192
under ~10 GB), `scripts/research/ctxgpu.py` (GPU decoder; T, windows, modes), results runs/ctxlen_T2048.json,
runs/ctxlen_T4096.json, runs/ctxlen_gpu_T2048.json, runs/ctxlen_gpu_T8192.json (git-ignored).
