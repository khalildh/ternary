# research_ct: speedup ideas from category theory and algebra, checked

The scripts behind docs/research_ct_speedups.md, one directory per idea. All run on the CPU from the repo (`uv run
python scripts/research_ct/<dir>/<script>.py ...`) against the numpy specs (tern/intref_hybrid.py, linear/intref.py,
tern/wcomp.py), patching them at runtime where a variant is tried; none touches tracked files or needs data/ or a
checkpoint. Results files (`*_runs.jsonl`, `headtest_runs.txt`) are the runs the doc's tables quote.

| directory | idea | what runs |
|---|---|---|
| `bitwidths/` | proved operand widths, matrix-unit pass counts | `passes.py` (worst-case table); `measure.py` (ranges on a random-init spec model, ~minutes) |
| `fused_attn/` | fused tiled attention from per-row statistics | `flash_proto.py` (bit-exact vs `attend` / `attn_bwd` on every mask); `dcheck.py` (rd vs FlashAttention-2's D) |
| `cube_rank/` | low-rank structure of the cube C | `rank.py` (unfoldings, CP-ALS on a random C: baseline only) |
| `backward_maps/` | cheaper error signals | `exp.py VARIANT SEED STEPS` (spec Trainer, synthetic corpus); `probe.py` |
| `linear_scan/` | exact chunked delta-rule scan; incremental weight compilation | `la.py`; `wc.py` |
| `strassen/` | Strassen-Winograd over the integers | `strassen.py` (exactness at the GEMMs' operand widths) |
| `relu_attn/` | softmax-free integer attention | `exp.py VARIANT SEED STEPS [T]` (base, relu_t, relu_z, topk); `summ.py` (the table) |
| `gauge/` | the code-rotation gauge | `gauge.py D F` (exactness of the gauge in integers); `exp.py VARIANT SEED STEPS`, `runall.sh` |
| `fusion/` | kernel fusion | `launches.txt` (every launch site of examples/hybrid_int_model.tern) |
| `speculative/` | draft-model speculative decoding | `spec_draft_verify.py` (exact verification on the spec decoder); `speedup_model.py` |
| `head/` | tree / product output heads | `headtest.py` (tiny char LM, flat vs two-level vs tree vs product) |
