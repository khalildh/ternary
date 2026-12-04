# Research status: which results were checked at real scale

An audit (2026-10-19) of the headline claims in `docs/*.md` and the READMEs under `triadic/`, `tern/`, `phase0/`,
`scripts/`, sorted by how far each has been checked. "Real scale" means the setting the claim is about: a trained
model of the size the doc names, the real dataset or benchmark, the real hardware. Pure language and compiler docs
(LANGUAGE.md, debugging, fuzzing, merging, tensor logic, adapt, selfhost tracks 1-2) are left out: their claims are
checked by the test suite. Docs whose headline was provisional and said so only far down now carry a
**Status: provisional** line under their title.

Status legend:

- **verified**: measured in the setting the claim is about (possibly one seed; the doc says so).
- **small / synthetic**: measured, but only on tiny, random or synthetic models / data, or a smoke-sized run.
- **never run**: code exists, no result of the real experiment yet.
- **planned**: neither code nor result; the doc proposes it.
- **checked here**: something was run for this audit, on the x86-64 Linux container (4 shared cores, no GPU, no
  `data/`, no checkpoints). See "Checks run for this audit".

Costs are the docs' own estimates where they give one ("~" otherwise rough), on the M4 Pro unless noted.

## Provisional: never run at real scale

| claim | doc | status | what verifies it | command | cost |
|---|---|---|---|---|---|
| NLA-lite explanations carry part of an activation (FVE: lens only 0.54, templates 0.40, Claude −4.9 / −3.2) | nla.md | small / synthetic: tiny *random damped* integer models (d 64, 2 layers); **checked here** on a small *trained* model (below) | the same table on a trained integer model or hybrid, with a Claude verbalizer and an AR refit on prose | `uv run python -m lens.nla stats/bootstrap/verbalize/fit/eval --model data/int_train/model.npz --layer L --text story.txt` (nla.md "Commands") | CPU minutes; Claude calls (~$1-2 for 8 × 3 samples + flips) |
| a trained cross-model NLA (Qwen reader + adapter, SFT then GRPO) reconstructs activations; the `--freeze-ar` control and the flip audit guard against private codes | nla_train.md | never run: only a tiny random-init reader (MLX CPU) on random targets | SFT + RL with Qwen2.5-0.5B-Instruct on a trained target, with the `--freeze-ar` control and the grounding audit | nla_train.md "Running it" (`python -m lens.nla_train ... --reader Qwen/Qwen2.5-0.5B-Instruct --k 4 --adapter mlp`, then `--rl-steps 300 --freeze-ar`) | ~0.5 h on the Mac for 0.5B (1.5-2 h for 1.5B; ~$35 on one H100 for 7B in the open replications) |
| an NLA trained in one tern process (AV = the hybrid itself, soft-token adapter, SFT + RL) | nla_tern.md | small / synthetic: interpreter only, tiny random hybrids; cost extrapolated | `nla sft` / `rl` / `eval` on `runs/hybrid-d384-10m-chat-steps` layer 3, `freeze_ar=1` control | nla_tern.md "Commands (Mac)": `build/nla sft ... minutes=15`, `build/nla rl ... minutes=40`, `build/nla eval` | ~1 h of GPU (extrapolated ~1 s / RL iteration) |
| exact unlearning on TOFU with an erasable triadic memory on a frozen Llama-3.2-1B; approximate methods leave a relearnable trace | triadic/tofu/README.md | never run: only the dry run at random weights (4 of 16 layers, CPU, 2.8 GB) and the tiny-random smoke test | `calibrate` (reproduce OpenUnlearning's 0.60 / 0.59), `write` + `eval` independent and sequential, forget10 | `U="uv run --with mlx-lm --with datasets --with scipy --with rouge-score python -m triadic.tofu.run"`; `$U calibrate`; `$U write --run runs/tofu/ind`; `$U eval --run runs/tofu/ind --forget forget10`; then the `seq` / `seq-ret10` pair | GPU timings unknown (`python -m triadic.tofu.dryrun`, ~1 min, measures them); 200 authors × 40 Adam steps of writes; memory 0.27 GB int64 |
| ternary-code SAEs vs TopK on the d768 hybrid (smoke: FVU 0.115 vs 0.070, 29% dead) | sae.md | small: 205k rows, 500 steps, non-decayed checkpoint | 50M rows of layer 6 of a decayed checkpoint, TopK vs trit at k 32 and 64, spliced loss, feature reports, triadic demo | sae.md "Tomorrow's run": `$B acts $CK layer=6 data=data/mix tokens=50000000 batch=4 out=runs/acts/l6`, then `sae.train --tokens 50000000` per SAE, `sae.splice`, `sae.features`, `sae.triadic` | ~1 h dump (77 GB on disk) + one 50M-row pass per SAE (4 SAEs); GPU memory a few GB |
| the trit SAE is "SOTA-comparable" on interpretability (autointerp detection 0.76 vs TopK 0.69); the sign mostly packs unrelated features; `--split-at` fixes that for free | sae_interp.md | small: 1M rows, 4 passes (~4M tokens), one seed, non-decayed checkpoint, 58 units per SAE scored | the same harness on the 50M-row SAEs above, two seeds | `uv run python -m sae.interp ...` / `sae.autointerp` on the SAEs of the full run (sae_interp.md "The harness") | autointerp ~$2 and ~10 min per 4 SAEs; the SAEs as above |
| ranked SAE recipe changes (pre-norm, gain, anneal: trit gap to TopK +0.046 → +0.026 FVU, dead 29% → 2%) | sae_research.md | small: 2M training rows on 200k distinct rows, one seed; "the ranking may change at 50M rows" | the ablation at 50M rows | as sae.md's full run, with the options of the table | as above, per option |
| sparse triadic codes win clearly at equal FLOPs (n256 k8 FVU 0.285 vs dense 0.496); lose at equal parameters | transcoder.md | small: one seed, 3-5M-token transcoders, non-decayed checkpoint (caveated in the doc) | pretraining a hybrid with a sparse cube in 2-4 layers vs dense at equal FLOPs; longer transcoders | transcoder.md "Next steps" 1 and 3 (no command yet; the integer path needs the sparse cube's kernels) | d384 10M tokens: ~5 min of GPU per run at 33k tokens/s once kernels exist; kernels: agent-days |
| gpu kernels run on NVIDIA through PTX + the CUDA driver API, bit-identical to the simulation | cuda.md, porting_plan.md step 2a | never run on a GPU; **checked here**: real `ptxas` accepts every module, ptxsim and the fake driver match the interpreter | the compiled programs with the real `libcuda.so.1` | `TERN_REAL_CUDA=1 uv run pytest -q tests/test_gpu_ptx.py` on a Linux machine with an NVIDIA GPU (sm_90 PTX: Hopper; older GPUs need another `.target`) | ~1 h of a rented H100 / GH200 (a few dollars) |
| the trainer runs on CUDA (GH200) | porting_plan.md step 3 | planned | the integer trainer's GPU batches on CUDA, bit-identical to the CPU | — | 2-4 agent-days plus rented time (the plan's estimate) |
| images help captioning: 1.17 nats per caption token after 4 minutes of stage 1 | vlm.md | small: 300 steps (614k tokens) smoke runs; captions still generic | full stage 1 (26M tokens) and stage 2 (37M tokens), caption metrics (CIDEr on val2017), a VQA set | vlm.md "Training": `hybrid_int_train train runs/vlm-s1 ... freeze=1 tokens=26000000 lr=4294967 sched=wsd decay=0.2`, stage 2 `tokens=37000000 lr=268435`, then `eval` and `phase0.vlm_data caption` | stage 1 ~1.5 h, stage 2 ~4 h of GPU; data prep ~35 min, 20 GB |
| equal-memory hypothesis: latent-free ternary beats float AdamW and BitNet at a fixed memory budget | equal_memory.md | small: one seed, 0.5 GB budget only (lf-fused *lost*: 3.168 vs 2.259); has its own status line | the pre-registered 2 GB run, 3 seeds per method, then 1 GB | `uv run python -m phase2.run_equal_memory --budgets 2`; `--budgets 1 0.5`; `uv run python -m phase2.analyze_equal_memory --json runs/equal_memory/verdict.json` | 2 GB: ~55-60 min; all three budgets ~2.7 h (idle GPU required by the gate) |
| ternary dW (cheaper weight gradients) | dw_variants.md | inconclusive (doc's own status): within run-to-run noise | several runs per variant, or a bit-reproducible trainer | `phase2/train_fused.py --acc trit2` per variant, ≥ 3 runs each (dw_variants.md "Method") | ~minutes per 1M-token run at 100m; ×3 seeds × variants |
| integer SR for non-ternary parameters is as good as fp32 AdamW (4.016 vs 4.007) | integer_params.md | small: 1M tokens (123 steps), one seed, within the 0.05-0.3 seed spread; `--exact`, ef, int16 Lion not run at 100m | a longer run (≥ 10M tokens) with seeds; the integer hybrid now uses `srm` at d768, which is indirect evidence | `phase2/train_intparams.py` (integer_params.md) at 100m, more tokens, ≥ 2 seeds | ~1 h per 10M-token run |
| SR cannot be replaced by round-to-nearest (+EF) | rounding.md | small: 1M tokens, one seed (robust parts named in its caveats); EF-trit unsettled | repeats of EF-trit on a bit-reproducible trainer | `phase2/train_fused.py --acc-rounding rtn-ef` / `train_intparams.py --rounding` (rounding.md "Method") | minutes per run |
| finer trit accumulators (`frac`) help | integer_update.md | small: smoke presets; "larger presets and longer runs" not tested; no GPU kernel for F > 0 | a larger preset on the integer trainer | `train_int_tensor` with the cfg's `ACC_FRAC` entry > 0 (examples/int_tensor_trainer.tern) | ~hours (F > 0 has no GPU batch path) |
| TIES merging of ternary forks | ties_merge.md | small / synthetic: `--preset tiny` (dim 64, 2 layers), synthetic corpus, 40 facts per fork (caveated) | TinyStories, `--preset small` or larger, longer base, BPE names, ≥ 3 forks | `uv run python -m phase2.ties_merge --preset small ...` with data/ (ties_merge.md "Caveats and next steps") | MLX GPU, ~1-2 h |
| the recommended architecture: ternary K/V attention + triadic FFNs (OOD 0.990 vs 0.887 for the transformer, pruning-safe) | triadic/README.md §36 | small / synthetic: the CoT two-hop task, seed 0. On TinyStories (10M tokens) the hybrid is 0.19-0.21 nats *worse* than the matched transformer (modelbench.md) | the fact-store advantage on real text at d768: fact recall / pruning / relearning on the mix-trained hybrid | `phase0/babi*` and `prune.py --relearn` on a mix checkpoint (no ready command) | ~hours |
| exact unlearning, and the relearning attack recovers "unlearned" triples | triadic/README.md §51 | small / synthetic: random triples, n 100, one seed; TOFU is the real version | TOFU above | as TOFU | as TOFU |
| a weight-compiled trit layer needs 3.8x fewer additions than one per nonzero (1024²) | weight_compiler.md | small / synthetic: random matrices at the trained density; "measuring that on a real checkpoint is the next step"; **checked here** on a tiny trained model (below) | `wcomp stats` on a real checkpoint's matrices (100m / d768) | `uv run python -m tern.wcomp stats model.npz` (weight_compiler.md "Running it on trained weights") | CPU minutes per 1024² matrix (CSE compile is the slow part) |
| HTM with ternary synapses as an online anomaly detector | htm.md | small / synthetic: one synthetic benchmark, 3 seeds, untuned; compiled run **checked here**; e-means pooler rule: +0.06 AUROC by the likelihood over 15 seeds (int / ternary); NAB run once, seed 0: near the random baseline | NAB with more seeds and a time-of-day encoder; the native ARM64 compiled timing | `uv run python -m htm.nab` (data/nab/ from NAB's GitHub); `uv run python -m htm.check_tern --compiled --steps 2000` on the Mac | NAB: ~40 min per detector and seed on 3 cores |
| ternary autoencoders as anomaly detectors | anomaly_detection.md | small: 8×8 scikit-learn digits instead of MNIST (caveated) | MNIST | `uv run python -m anomaly.run --tasks mnist --hidden 128 512` (with `data/mnist/`) | CPU minutes |
| a proved patch inside the integer model (adder, silent elsewhere) | wire_patch.md | small: on a *random-weights* base model (said in the doc) | the same graft on the trained `data/int_train/model.npz` | the doc's tests with the trained model in place of the random one | CPU minutes |
| grafted wire modules, transformer programs, code vs knowledge, compiled circuits as init | wire_graft.md, wire_transformer_programs.md, code_vs_knowledge.md, wire_init.md | small by design (input spaces ≤ 360 sequences, toy models); the docs list what the real model needs | the "What remains for the real model" / "Does this scale?" items | — | research, not a run |
| STARK proofs of the integer model's evaluation | wire_stark.md | estimate, not measured (its "Extrapolation" section) | proving one BitLinear of the real model's size end to end | `wire_stark bitlinear M K` at the model's M, K | the doc's extrapolation |
| a grown checkpoint (L24, d960, F 90) keeps training | grow.md | the growth is **verified** on a real d768 checkpoint (all logits equal); continued training of a grown model only in a CPU test | a grown d768 run continued for tens of millions of tokens vs the source | grow.md "Continuing training": `$B train runs/mix-d768-l24-ft from=runs/mix-d768-l24/step_247804 from_opt=1 data=data/mix tokens=50000000 ...` | ~2x the source's step time; ~hours |
| interpretability tools: echo neurons (30-47% of units), attribution-graph approximation error, weak activations / recursive generalization | neurons.md, attribution.md, neuron_development.md | small: neurons' and attribution's numbers are from the tests' random models; neuron_development reports no measurements | the same measurements on trained checkpoints | `uv run python -m lens.weak --model runs/hyb/step_02000 --text story.txt`; `lens.develop` over a run's checkpoints | CPU minutes each |
| integer HiT (learned token grouping in a pixel diffusion transformer): with trits, learned grouping was worse than a fixed grid and at chance purity; with the hybrid's int16 weights (`wq=1`) learned grouping beats the grid on every seed (val loss 0.564 vs 0.613) with fewer groups, purity 0.90 vs chance 0.80, groups follow objects; no grouping is still best (0.534) | hit.md | small / synthetic: 16x16 synthetic shapes, D 32, 4000 steps, 3 seeds, x86-64 CPU; samples are backgrounds and blobs, no class shapes | larger images where grouping saves compute, compute-matched vs no grouping, purity on real segmentations | `examples/hit_int.tern mode=0/1/2 pred=1 wq=1 alibi=262144 posfix=1 sched=1 B=32` | CPU hours |
| integer HiT on text (bytes as an 8x32 grid, `text=1`): learned 2-D grouping does not pay on code: 3.461 bits per byte vs grid 3.392 and none 3.389; its groups follow columns (indentation, line ends), purity 0.82 vs grid 0.86 (chance 0.75) | hit.md | small: D 32, 4000 steps, 3 seeds, one corpus (examples/*.tern), x86-64 CPU | 1-byte tokens, longer runs, code-aware purity | `examples/hit_int.tern text=1 corpus=... mode=0/1/2 wq=1 alibi=262144 posfix=1 sched=1 B=32` | CPU hours |
| integer HiT, looped middle blocks (`loop=R`, shared weights on the groups): no gain: loop 1 0.564, loop 2 0.570, loop 3 0.581, 4 distinct blocks at loop 2's compute 0.573 | hit.md | small: images, D 32, 4000 steps, 3 seeds, x86-64 CPU | larger models / longer runs, varied loop counts, InfiLoop's averaging | `examples/hit_int.tern mode=1 loop=2/3 NM=4 ...` | CPU hours |
| integer HiT, prototype grouping after e-means (`mode=3`: shared prototypes, moving-average updates, revival by splits): matches or beats the average-linkage merge tree on all 3 seeds (0.555 vs 0.564) with 0.27 vs 0.45 groups per token and the least token work; no grouping still best (0.534) | hit.md | small: images, D 32, 4000 steps, 3 seeds, x86-64 CPU | text with one byte per token (running), larger models | `examples/hit_int.tern mode=3 KP=64 pa=4 ...` | CPU hours |
| one integer hybrid with an AR and a block-diffusion mode (`mixed=`): AR cost 0.17 nats, diffusion gains from sharing; block diffusion could be faster than AR | diffusion.md | small: d64, 2 layers, a 2M-character byte corpus, CPU spec, one seed (full-window diffusion, not blocks); the trainer is checked bit for bit, never run at scale | the mixed fine-tune of the trit-E d768 model (AR val vs the parent), and decoder steps of 1 / 4 / 8 / 16 rows timed | diffusion.md "Commands (the Mac)" | ~20M tokens of fine-tuning (hours of GPU); timing: minutes |
| low-rank adapters on the integer hybrid: below full fine-tuning's gain / forgetting front once its lr is lowered; bake (merging into the masters) loses < 0.002 nats | lora.md | small: d128 L4 (0.85M parameters) on the repo's markdown, one seed, CPU (the GPU path: checked in the kernels' simulation, Metal not run) | chat SFT from a d768 mix base, adapters vs full at matched forgetting (masked chat val vs mix val), seeds | `hybrid_int_train train RUN from=STATE data=data/sft-mix lora=16 lr_lora=3 ...` vs full fine-tuning at lower `lr=` (lora.md "What next") | ~hours of GPU per arm |
| the 91M step time with the newest GPU kernels | gpu_training.md | never measured ("has not been measured yet") | a timed 91M run | `TERN_DEVICE=auto ./train_int_tensor ...` at the 100m preset | minutes on an idle GPU |
| learned integer-softmax knobs in the integer hybrid: a learned per-head score gain helps (−0.039 nats at 4× the training window, every seed; layer-2 heads learn 0.06–0.58, softer); SSMax / the log n rule, a renormalized cutoff and the zero threshold don't (the float proxy's log n win reversed) | research_isoftmax_knobs.md | small / synthetic: the spec trainer at V 512, D 64, 2 layers, 2M TinyStories tokens, 3 seeds; plus a one-layer float proxy | the per-head gain in the tern trainer at real scale, several seeds, modelbench | `python scripts/research_isoftmax_knobs/hybrid.py --corpus DIR` | ~50 min (container) |
| neuron-ID fingerprints (top / bottom neuron IDs of the prefill, 320 bytes) as a memory index; the post's claim is that they beat embeddings + RAG | neuron_fingerprints.md | small: one model (the 95M TinyStories hybrid), 400 held-out stories and 160 synthetic facts, one seed; on it the claim **fails** (R@1 0.42 vs MiniLM 0.93, BM25 0.84) | the same harness on a larger general model (the 114M mix checkpoint, or an open 1-8B model) | neuron_fingerprints.md "Running it" | ~15 min of CPU for the 95M model |

## Verified (in the setting the claim names)

| claim | doc | evidence (scale) |
|---|---|---|
| the integer hybrid trains as well as its float twin | integer_hybrid.md | TinyStories d192 / d384 at 2M and 10M tokens: 2.297 vs 2.293 (d192), 2.200 vs 2.226 (d384); d768 runs exist without a float twin |
| the integer forward pass equals the float model | integer_spec.md | a 1M-token `ternary-bitnet` checkpoint: gap < 1e-4 nats, 20 / 20 greedy tokens |
| tern training is bit-identical across devices, threads, splits | reproducibility.md | smoke preset, 100 and 500 steps, one seed (holds by construction; caveated) |
| function-preserving growth | grow.md | d768 L12 checkpoint grown to L24 / F 90 / d960: millions of logits equal |
| fact editing into the triadic cubes works only for the exact phrasing | fact_editing.md | the d768 SFT checkpoint, one seed |
| the hybrid trails the matched transformer on TinyStories; no 4-layer model does in-context recall | modelbench.md | 10M-token models, paired differences |
| gradient-free training trails backprop on MNIST, wins in RL | neuroevolution.md | MNIST / Fashion-MNIST and RL tasks, small MLPs (the claim's own scale) |
| ternary codes beat binary at equal shortlist | ternary_search.md | 100k MiniLM sentence embeddings |
| Golay codes add nothing over random spaced codes | golay_ecoc.md | MNIST |
| energy models, Datalog as trit tensors, wire compile / decompile / VM / merge / proofs | energy.md, tensor_logic.md, wire*.md | exact results on their own (small) problems; nothing scale-dependent is claimed |
| a ternary-converted SmolLM2-135M heals past next6 (1.078 bpb) within ~0.1B tokens | smollm_conversion.md | float proxy only (fit: 57-110M). In the integer trainer (fully ternary, rotated, trit update, KL to an int8 teacher at 0.954) **not reached**: 1.214 bpb at 37.5M tokens (constant lr, run stopped); next6's own format (int8 matrices) passes it in the proxy at 1.5M but the integer CE heal reaches 1.205 there |
| distilling SmolLM2-135M into next6 across tokenizers (byte-aligned, exact-string projection) improves next6 | smollm_conversion.md | **no**: 5M tokens at next6's final lr, one seed: CE control 1.0784, teacher targets +0.008 to +0.029 bpb, 0.2 mix in English windows +0.0008 (neutral) |
| Ternary-Bonsai-1.7B in our formats (row scales, int8 activations, trit E, 8-level rotated q / k / v) scores 1.002 bpb with no training, below next6's 1.078 | bonsai_comparison.md | float simulation of the formats (norms, softmax, SiLU, RoPE in float32), one model, 64 windows, no multiple choice; 1.7B vs 114M, Qwen's pretraining likely overlaps the held-out mix; with next6's 4-level q / k / v it is 1.48 (rotated) or 3.50. Bonsai 2.5 27B (Hadamard-rotated weights): 0.808 bpb, int8 activations free (KL 0.0004), other formats not measured |
| a compiled tool grafts onto a model we did not train (the calculator on Bonsai-1.7B): 56/60 with the net vs 2 without, 14 Bonsai alone | bonsai_graft.md | one run, one seed, 60 problems, LoRA stopped at step ~55 (memory); the host is float MLX, not the integer forward; failures are the host's digit copying |
| the self-hosted compiler reaches its fixed point | selfhost.md | on x86-64 Linux and the Mac (`scripts/bootstrap.py`) |

## Checks run for this audit

All on the x86-64 Linux container, 2026-10-19, at most two cores.

**CUDA port: real `ptxas`, simulator and fake driver.** `nvcc` is not installed, but NVIDIA's
`nvidia-cuda-nvcc-cu12` wheel (12.9.86, from PyPI) ships `ptxas`. With it on `PATH` and SIMDe's headers (Ubuntu's
`libsimde-dev` 0.7.2, unpacked; the compiled tests need them on x86-64):

```sh
uv pip install --target $T nvidia-cuda-nvcc-cu12     # ptxas in $T/nvidia/cuda_nvcc/bin
PATH=$T/nvidia/cuda_nvcc/bin:$PATH CPATH=<simde>/usr/include \
    uv run pytest -q -n 2 tests/test_gpuk_ptx_emit.py tests/test_gpu_ptx.py tests/test_ptxsim.py
```

225 passed, 8 skipped (the real-GPU tests). So `ptxas -arch=sm_90` accepts the PTX of every gpu kernel program in
the repo and of LANGUAGE.md's examples, and the compiled programs give the interpreter's output through the fake
driver. What remains unverified is only the real driver and hardware.

**HTM, compiled.** `uv run python -m htm.check_tern --sp int --tm int --steps 2000 --compiled` and the same in
`ternary` mode: every raw anomaly score, likelihood and final synapse identical to Python. Times on the loaded
machine: compiled 12.9 s / 19.1 s, Python 13.7 s / 16.0 s. The doc's "the native build should be far faster" does
not hold for the x86-64 translation under this load; the ARM64 native timing is still unmeasured.

**NLA-lite on a trained model instead of a random one.** nla.md's real2 recipe (160 windows of 32 tokens of the
held-out text, 6 positions each, 3 template explanations per position, ridge AR, layer 1; offline templates, no
Claude) on the trained micro model above and on its own random init (undamped, same tokenizer and text):

```sh
C="--model runs/q7-nla/trained/m.npz --layer 1 --tokenizer data/repodocs/tokenizer.json --text data/repodocs/valid.txt --windows 160 --len 32"
uv run python -m lens.nla stats $C
uv run python -m lens.nla bootstrap $C --positions sample:6 --variants 3     # appends 2880 templates, fits, evaluates
```

| held-out FVE (176 targets, per row / pooled) | random init | trained (400 steps) | nla.md, random *damped* |
|---|---|---|---|
| AR validation FVE | 0.026 | 0.406 | 0.23 |
| logit lens only (its own AR) | 0.221 / 0.228 | **0.657 / 0.697** | 0.543 / 0.549 |
| template (its own AR) | 0.121 / 0.131 | **0.610 / 0.650** | 0.399 / 0.406 |
| main AR, templates: every sample / best of 3 | 0.046 / 0.112 | **0.467 / 0.592** | 0.242 / 0.338 |
| grounded fraction (8 held-out, offline flips) | — (not reached) | 0.66: lens 0.75, neuron 0.62, norm 0.50 | 0.48 |

So the machinery's numbers move the right way on a trained model: explanations reconstruct 0.47-0.59 of the variance
where the undamped random model gives ~0.05-0.11 (nla.md's "about 0 for undamped random layers"), and more claims are
grounded. Two of nla.md's observations carry over unchanged: the logit lens alone still beats the full template
(the extra fields are noise to a ~2k-sample ridge map), and nearly all of the FVE comes from naming the predicted
tokens. What this does **not** show: anything about Claude's verbalizer (not run: no `claude` CLI calls here), or
about a model large enough to have nameable features (d 64, 2 layers, 410k tokens of markdown). The real check is
still the trained `data/int_train/model.npz` or a d768 hybrid with Claude, and the trained NLAs of nla_train.md /
nla_tern.md. Cost here: the fit traces every explanation through the numpy reference forward, ~40 min per model on
one loaded core; the later `verbalize` / `eval` steps were stopped for time.


**A small trained model for the checks below.** No trained checkpoint is in the container and Hugging Face is not
reachable, so a model was trained here, in tern, on the only real text at hand: the repo's own markdown (67 files;
`docs/chat.md` and `docs/explanations.md` held out). Byte-level BPE, vocabulary 2048 (HF `tokenizers`), 509k train /
30k valid tokens. The integer trainer compiled for x86-64 (`examples/train_tiny_end_to_end.tern`, `preset=micro`:
d 64, 2 layers, 4 heads, 232k parameters), 400 steps of 8 × 128 tokens (410k tokens, under one epoch), 17.6 min on
2 shared cores; valid loss 7.64 → 6.51 / 5.94 / 5.73 / 5.65 nats at steps 0 / 100 / 200 / 300 / 400 (uniform over the
vocabulary: 7.62). A weak but trained model, at the d 64 / 2-layer size of nla.md's random models. 47% of its trits
differ from the init's.

```sh
uv run python scripts/repodocs_corpus.py data/repodocs   # corpus + tokenizer
uv run python -m tern.compiler examples/train_tiny_end_to_end.tern -o build/train_e2e
./build/train_e2e out=runs/q7-micro corpus=repodocs preset=micro steps=400 warmup=30 eval_every=100 eval_windows=32
```

**Weight compiler on trained weights.** `uv run python -m tern.wcomp stats runs/q7-micro/model_out.npz --methods
naive,rsr,cse,rsr+cse --json`, summed over the 14 matrices (64 × 64 and 64 × 176), against the same model's init:

| additions per weight | naive | rsr | cse | rsr+cse |
|---|---|---|---|---|
| random init (density 0.68) | 0.676 | 0.319 | 0.269 | 0.271 |
| trained 400 steps (density 0.75) | 0.745 | 0.319 | 0.273 | 0.273 |

Training raised the density and left the shared-subexpression cost per weight where it was: no structure beyond what a
random matrix of that density has showed up (2.5x → 2.7x fewer additions than naive, only because naive got dearer).
These matrices are 16-64x smaller than the 1024² of the doc's headline and the training is short, so this is not the
real-checkpoint check; it shows only that the tool runs on trained exports and that a short training run does not
create CSE-friendly structure.

