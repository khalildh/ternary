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

## GPU prefill (attn=fast) to 256K

`hybrid_int_gen`'s default batched-prefill attention since 2026-10-28 (`attn=fast`;
`examples/hybrid_int_kernels.tern` `ps_qk` / `ps_st` / `ps_pv` / `ps_out`, `examples/hybrid_int_decode.tern`
`ps_attn`). It produces the same integers as `attn=recompute` and `attn=stored`, and so the same integers as the
step-by-step decoder. What changed:

- **The scores are computed once**, not three times. They are kept as int32 (clamped to ±(2³¹−1)). `ps_st` checks
  the query's maximum m: a clamped score is exact for every reader when m ≤ 2³¹−1 and m ≥ −(2³¹−1) + 1862466. Outside
  that range the run stops with `gpu_fail(7)` and does not return a different number.
- **Work is split by head class.** A layer's global heads cover every key chunk. Its local heads cover only the
  chunks of their sinks and windows, so no threadgroup is spent on a skipped chunk. `G` heads run per pass; G is
  sized so the buffers stay within `fast_mb` (default 640 MB), below the GPU batch's 1 GB sync threshold.
- **P·v̂ is summed over at most 32 key splits per query**, not over one partial per 256 keys. That partial-sum
  traffic and `pf_out`'s per-chunk loop are what made the old prefill grow faster than T² at 256K.
- **`ps_qk` takes q as one float32 piece** instead of two half pieces. The accumulators are flushed according to the
  block's largest |q|, which keeps the matrix units exact. A threadgroup covers 64 queries and loops over its split's
  chunks; the next tile's key words and scales are fetched during the current tile's products.
- **`ps_st` writes e_j = iexp(S_j − m) over S_j**, so `ps_pv` computes no exponential. It also writes
  emin = ⌈⌈Ss/2⌉ / 2^hb⌉: p_j > 0 exactly when e_j ≥ emin, so `ps_pv` skips the division below it.
- **`ps_pv`'s division** (`pdiv`) uses an int32 / float32 estimate corrected to the exact quotient, with no 64-bit
  conversions. A simdgroup's tile with every p = 0 skips the products. The p·s′ pieces are 19 − ⌈log₂ KVQ⌉ bits
  wide. There is one threadgroup barrier per tile, and the next tile's e_j, scales and words are fetched during the
  current tile's products.

The scan's integers match the old prefill:

- 2K, 16K and 32K: the loss and greedy arrays are equal element by element.
- 32K: `scripts/research/ctx256k_gpu.py` (pbits 15, three windows, stats 1024) writes a JSON whose buckets, passkeys
  and every head's rounding statistics equal `runs/ctx256k/next6-l8_T32768_yarn32768_gpu.json`.
- 256K: the passkey log-p, the greedy tokens and every bucket match the earlier run to the digits it recorded. That
  run's per-position arrays were not kept, so this comparison is not element by element.

Tests: `tests/test_hybrid_decode.py` `test_fast_prefill` (with an interpreter variant), `test_head2_decode.py`
`test_scan`, and `test_hybrid_window.py` `test_fast_prefill_windows` (1100 positions, 3 sinks, one head per pass).

Timings: next6-l8, rope=yarn, pbits=auto, one window (depth 50), M4 Pro with 20 GPU cores, no other GPU job running.
Prefill is the scan, with the trainer's head on every row. Decode is 64 greedy tokens after `kv_load` of the scan's
cache. The reference is `scripts/research/ctx256k_mlx_ref.py`: random weights with the same shapes in float16 MLX,
`mx.fast.scaled_dot_product_attention` (fused), chunks of 4096, global K/V for the whole context and local K/V for
the window only.

| context | prefill before (recompute) | attn=fast (first) | attn=fast (now) | MLX fp16 | decode tern | MLX decode | peak memory (prefill / decode) |
|---|---|---|---|---|---|---|---|
| 32K | 22.5 s | 8.7 s | 7.8 s | 3.6 s | 5.6 ms/token | 6.2 ms | 2.4 / 2.3 GB |
| 64K | 88 s | 29.3 s | 25.8 s | 9.5 s | | 10.0 ms | 3.2 GB |
| 128K | | 117 s | | 29.7 s | 16 ms/token | 15.0 ms | 6.9 / 5.4 GB |
| 256K | ~2340 s | 441 s | 382 s | 101 s | 31 ms/token | 27.7 ms | 9.7 / 9.4 GB |

The "first" column is the version that introduced attn=fast; "now" adds the kernel work in the per-kernel table below.
Both give the same integers. The 32K, 64K and 256K scans' loss and greedy arrays are equal element by element, and the
32K driver JSON is identical. At 64K and 256K the peak memory of "now" is measured without `kv_save`.

Per kernel at 32K, measured with `ps_rep=` (a kernel's second launch in the batch costs the extra time):

| | `ps_qk` | `ps_pv` | `ps_st` + everything else | total |
|---|---|---|---|---|
| attn=fast (first) | 2.09 s | 3.86 s | 0.72 + 2.05 s | 8.72 s |
| attn=fast (now) | 1.91 s | 3.10 s | 2.76 s | 7.77 s |

`ps_st` now writes e_j, so a second launch is not idempotent and it can't be timed alone; it was 0.5–0.7 s before.

- **Prefill:** 3.4× (64K) to 6× (256K) faster than recompute, and 2.2× (32K) to 3.8× (256K) slower than the
  float16 reference.
- **Where the gap comes from:** exact integer attention does about 3 matrix-unit products per score (q·k plus 2–3
  pieces of p·s′) against MLX's 2, and makes three passes over the stored scores. With `examples/ps_attn_bench.tern`
  (the kernels alone on synthetic data):
  - `ps_qk`: about half is the products. The other half is the epilogue (the int64 score expression and the stores,
    about 20%) and the key staging and barriers.
  - `ps_pv`: about 60% is the piece loop. That loop runs at about 3.4 TFLOPS in isolation, limited by its B-fragment
    loads from threadgroup memory. The exact division was about 30% before `pdiv` and `ps_st`'s e_j.
- **Tried and dropped** (same integers, no gain at 32K / 64K):
  - `ps_qk` with 16 queries per simdgroup, or 128 per threadgroup.
  - Keys read as a float32 copy straight from device memory instead of staged.
  - Twelve or four independent P·v̂ accumulators.
  - Skipping whole 256-key chunks where every p is 0 (exact through iexp's prefix maximum).
- **Decode** is unchanged by this work (the matrix-vector step, `attn_split`). It is already at the float16
  reference's per-token speed: it reads 4-bit K/V, against MLX's 16-bit K/V.

### Saving the cache

`kv_save=PRE` (after the prompt, or after a `scan=`) writes the cache to `PRE_*.npy`: per layer, the levels as
stored and the scales, plus `PRE_ids.npy` and a meta vector. `kv_load=PRE` starts a decoder from that cache; the
prompt (at least one token) is the document's continuation. `examples/hybrid_int_decode.tern` `save_cache` /
`load_cache` check the shapes, KVQ, packing, pbits and the RoPE tables' rows for the cached positions; tmax may
differ. The tokens equal one uninterrupted run, greedy and sampled, on CPU and GPU (`test_kv_reload`). At 256K the
cache is 2.6 GB and loads in 6.6 s, against 441 s to prefill. The chat engine uses it when `TERN_HYBRID_KVCACHE=DIR`
is set (`chat/engine.py` `HybridBackend`): a prompt that extends a saved one loads that cache and feeds only the
rest. With one process per reply (`TERN_HYBRID_SERVE=0`), prompts of at least `TERN_HYBRID_KVCACHE_MIN` tokens
(default 4096) save their own (`test_chat_kv_cache`). By default, though, the chat keeps one persistent decoder
(`hybrid_int_gen serve=1`) with the cache in memory, and saves only when switching conversations or at exit
(docs/chat.md "Long conversations"). At 128K a later turn then takes 1.2 s, with no reload from disk (6.6 s at 256K)
and no prefill of the previous reply again.

```sh
./build/hybrid_int_gen runs/next6-l8/step_03973 idsfile=doc.npy tmax=262224 pbits=23 rope=yarn yarn=262144 n=0 kv_save=/tmp/doc
./build/hybrid_int_gen runs/next6-l8/step_03973 ids=... tmax=262224 pbits=23 rope=yarn yarn=262144 kv_load=/tmp/doc n=64
```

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
