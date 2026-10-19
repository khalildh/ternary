# Q1: is the trit optimizer, not the trit format, holding the ternary work back?

Three earlier negative results were said to have used the old whole-level ("coarse") trit accumulator:
ternary SAM, wire's net repair, and TIES merging. This note re-runs each one with the fine accumulator
(5 fractional bits, docs/integer_update.md "Finer accumulators"). Each re-run sits next to a coarse control at the
same scale. The note also adds the GPU kernel the fine accumulator was missing.

**Answer.** It depends on the experiment:

- **SAM: mostly the optimizer.** The fine accumulator lifts every trit rule. Trit SAM's deficit shrinks from
  about 10 points to about 6 points behind trit backprop, or 4 points at a larger gain. The gap does not close.
- **Wire repair: not the accumulator.** The fine accumulator makes no difference: still 0 of 16 functional repairs
  at k = 1. The failure is in the landscape and the simultaneous-flip dynamics.
- **TIES: not the accumulator either.** The published TIES runs never used the coarse accumulator. They used the
  MLX `LatentFree` rule, whose accumulator is float32. The comparison is still informative: the coarse format
  makes the forks churn more trits, and the fine one matches float (table below).

So the accumulator was one real handicap in one of the three negative results (SAM). In the other two it was not
the cause.

Environment: Linux x86-64 container, 4 shared cores, no Metal and no Apple Silicon. Everything below ran on CPU.
Where the published scale fit, I ran it at the published scale, and each coarse control reproduced the published
numbers exactly or to the reported precision.

## (a) Where the accumulator lives, and what each experiment used

| | rule | accumulator in the published run | how F is set now |
|---|---|---|---|
| fine accumulator | `tern/intref_update.py` `TrainState(..., frac=F)` (the spec); `examples/trit_update.tern` `state_frac(W, seed, F)` → `step_frac` | — | F in 0..5, int8, units of 2⁻ᶠ level |
| trit SAM (`sam` branch: `sam/ref.py`, `examples/sam.tern`; docs/sam.md "Trit weights") | `apply_update` from `TrainState(rows, cols, seed)` | **F = 0 (coarse)** | `scripts/research_q1/sam_frac.py` patches `ref.TrainState` |
| wire repair `u` (`examples/wire/recover.tern` `train_u`; docs/wire.md) | `U.state(...)` = `state_frac(..., 0)` | **F = 0 (coarse)** | `Cfg.frac`, `recover_bench ... -f5` |
| TIES (`phase2/ties_merge.py` → `phase0.train.make_optimizer` → `phase0/optim.LatentFree`) | float rule `a = (1−γ)a + γ ĝ`, deterministic flip at `|a| > τ` | **float32, not coarse** | `LatentFree(acc_frac=F)`, `--set acc_frac=F` (−1: float) |

The fine accumulator changes two lines of the per-weight step (docs/integer_update.md): the decayed term
`floor(A·(2¹⁶ − γ) / 2ᶠ)`, and stochastic rounding to `floor((u + r)/2¹⁶⁻ᶠ)` with `16 − F` random bits, clipped to
`−4·2ᶠ … min(4·2ᶠ, 127)`. For the float MLX rule I added the same quantization:
`a = clip(floor(a/q + U), −4·2ᶠ, min(4·2ᶠ, 127))·q` with `q = τ/2/2ᶠ`, applied after the reset. That is phase2's
`trit2` format with F fractional bits.

## (b) Re-runs

### Trit SAM (8×8 digits, 64-64-64-10, 60 epochs, seeds 1-3: the published scale)

`sam/ref.py` on the `sam` branch, all four pathways ternary, η = 3000, γ = 100 (docs/sam.md). Test accuracy is
mean ± sd over 3 seeds. Flips are summed over all trained matrices for the whole run.

| mode | F = 0 (coarse, control) | F = 5 (fine) | flips F = 0 / F = 5 |
|---|---|---|---|
| bp | 94.6 ± 0.3 | **96.2 ± 0.4** | 34k / 3.8k |
| fa | 92.8 ± 0.4 | **96.1 ± 0.3** | 33k / 6.4k |
| kp | 92.5 ± 1.7 | **95.6 ± 0.1** | 49k / 6.7k |
| **sam** | 84.7 ± 0.6 | **90.3 ± 2.5** | 105k / 19k |
| sam, downstream 4× | 87.0 ± 1.8 | **90.4 ± 1.1** | 522k / 112k |

Gain sweep for SAM (3 seeds each, picked on the test set, so optimistic):

| η | 1500 | 3000 | 6000 | 12000 |
|---|---|---|---|---|
| F = 0 | 84.5 ± 2.6 | 84.7 ± 0.6 | 83.7 ± 2.8 | 83.5 ± 3.3 |
| F = 5 | 89.5 ± 1.8 | 90.3 ± 2.5 | **92.4 ± 2.2** | 92.2 ± 0.8 |

- The F = 0 column reproduces docs/sam.md exactly (94.6 / 92.8 / 92.5 / 84.7 / 87.0).
- **F = 5 lifts every rule.** Trit bp, fa and kp reach the float level (float: 96.5 / 95.8 / 96.1). Trit SAM gains
  6 points (8 at its best gain), with 5× fewer flips.
- **SAM's specific deficit shrinks but stays.** Against trit bp, SAM goes from −9.9 points (F = 0) to −5.9 (F = 5, η
  3000) or −3.8 (η 6000). Retuning the gain doesn't help F = 0 at all (83.5–84.7).
- The drives' cosines with backprop barely change for SAM (0.70–0.80 on W₀). kp's cosines rise to 0.97. So the
  fine accumulator lets the trits follow a given direction better. It does not give SAM a better direction.
- **Verdict:** the −10 points were mostly the optimizer: about 6 of them come back with the fine accumulator, and
  4 remain. SAM still trails the trit baselines by 4–6 points, more than seed noise (±1–2.5). docs/sam.md's
  remaining explanation, the loose V/V̄ alignment, is still open.

### Wire net repair (docs/wire.md "Recovering compiled programs")

Compiled `recover_bench` on x86-64, so every published configuration ran in seconds. "exact / function (test)"
counts trials summed over programs.

| run | k=1 | k=2 | k=4 | k=8 | layer | mean final distance |
|---|---|---|---|---|---|---|
| `u-s150 4 ge sel minmax max4` (published row) | 0 / 0 of 16 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 20.1 |
| same, **F = 5** | 0 / 0 of 16 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 19.3 |
| `u-gn-s150 4 ...` (published) | 2 / 4 of 16 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 1 | 7.5 |
| same, **F = 5** | 4 / 6 of 16 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 1 | 7.0 |
| `u-s300 8` (all 8 programs) | 1 / 6 of 64 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 61.4 |
| same, **F = 5** | 1 / 6 of 64 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 59.0 |
| `u-gn-s300 8` | 11 / 24 of 64 | 2 / 5 | 1 / 1 | 0 / 0 | 0 / 2 | 26.9 |
| same, **F = 5** | 13 / 25 of 64 | 1 / 3 | 0 / 3 | 0 / 0 | 0 / 1 | 24.8 |
| η 4096 (¼), F = 0 / F = 5 | 3 / 11 · 4 / 10 of 64 | 0 / 2 · 0 / 2 | 0 | 0 | 0 / 1 · 0 / 0 | 53.8 / 49.0 |
| η 65536 (4×), F = 0 / F = 5 | 0 / 4 · 0 / 4 | 0 / 1 · 0 / 1 | 0 | 0 | 0 | 66.6 / 65.7 |
| γ 64, F = 0 / F = 5 | 1 / 6 · 1 / 6 | 0 / 1 · 0 / 2 | 0 | 0 | 0 | 60.8 / 60.4 |
| γ 4096, F = 0 / F = 5 | 1 / 6 · 1 / 6 | 0 / 2 · 0 / 2 | 0 | 0 | 0 | 59.5 / 57.0 |

- The published rows are reproduced exactly (0/0 and 2/4 at k = 1; max4 final distances 59.8 / 54.0 / 52.2 /
  41.0 / 39.2).
- **F = 5 changes nothing that matters.** Over 64 trials the results are within one or two trials, and so is
  every gain and decay tried. The flip-based methods (`flip-gn`: 53 of 64 at k = 1) stay far ahead.
- This fits docs/wire.md's diagnosis. With full-batch, deterministic gradients, all cells with the same normalized
  gradient cross the threshold together, so several trits flip at once in a 20-cell exact net. Finer rounding
  makes those crossings no less simultaneous. **Verdict: not the optimizer's accumulator.** The update rule's
  simultaneous-flip dynamics and the step-function landscape are the barrier.

### TIES merging (docs/ties_merge.md, table 1 scale)

Same synthetic corpus, `--preset tiny`, base of 1000 steps, forks of 1000 steps, heal of 150 steps, MLX CPU
backend (`uv pip install "mlx[cpu]"` works on Linux). One shared base with float accumulators, as published, then
forks with each accumulator. `--skip-joint` drops the joint upper bound, which is not needed for this comparison.
The float row is the control. It reproduces the published table 1 exactly: base 1.2388, fork A 1.2658 / 100%,
moved 50.63% / 49.40%, conflicts 13.09%.

| tau | accumulator | fork A / B own recall | moved A / B | both / conflict | ties | ties + heal | task + heal | avg + heal |
|---|---|---|---|---|---|---|---|---|
| 0.05 | float32 (published) | 100.0% / 100.0% | 50.6% / 49.4% | 27.0% / 13.09% | 2.5% / 12.5% (4.65) | 5.0% / 12.5% (1.26) | 10.0% / 17.5% (1.26) | 10.0% / 5.0% (1.24) |
| 0.05 | F = 0 (coarse) | 100.0% / 100.0% | 60.4% / 60.8% | 38.2% / 17.77% | 0.0% / 0.0% (7.50) | 10.0% / 12.5% (1.25) | 7.5% / 10.0% (1.26) | 5.0% / 5.0% (1.24) |
| 0.05 | F = 5 (fine) | 100.0% / 65.0% | 50.9% / 43.4% | 25.0% / 11.22% | 5.0% / 5.0% (3.15) | 15.0% / 15.0% (1.25) | 10.0% / 12.5% (1.25) | 7.5% / 10.0% (1.26) |
| 0.2 | float32 (published) | 97.5% / 100.0% | 5.2% / 7.2% | 1.8% / 0.38% | 0.0% / 0.0% (7.66) | 15.0% / 12.5% (1.25) | 20.0% / 17.5% (1.24) | 15.0% / 15.0% (1.24) |
| 0.2 | F = 0 (coarse) | 65.0% / 100.0% | 55.7% / 55.7% | 32.4% / 15.89% | 0.0% / 0.0% (6.68) | 10.0% / 5.0% (1.25) | 5.0% / 20.0% (1.26) | 15.0% / 12.5% (1.25) |
| 0.2 | F = 5 (fine) | 100.0% / 100.0% | 6.5% / 6.1% | 2.4% / 0.50% | 10.0% / 12.5% (1.40) | 15.0% / 7.5% (1.24) | 17.5% / 15.0% (1.25) | 20.0% / 20.0% (1.24) |

Recall is A / B on each fork's 40 facts, with general loss in parentheses. Chance recall is about 10%, and one fact
is 2.5 points.

- **No setting keeps the facts after merging.** Every merge, healed or not, is at 0–20% under all three
  accumulators. This holds even when the forks learned their facts (100%). The fine accumulator does not rescue
  merging; the float runs never had the coarse problem in the first place.
- **The coarse format is what you would *not* want for merging.** At τ 0.05, F = 0 moves 60% of the trits per fork
  (float: 50%) and puts 17.8% in conflict (13.1%). At τ 0.2 it is worse. Float and F = 5 move only 5–7% (conflict
  0.4–0.5%), the "sparse, nearly disjoint trit task vectors" of docs/ties_merge.md finding 2, but F = 0 still moves
  56% (conflict 15.9%). With whole levels of τ/2, the stochastic rounding of increments γ·ĝ ≈ 0.01 ≪ τ/2 is a
  random walk that crosses the threshold no matter how high τ is. Raising τ is the merge-friendly knob, and it only
  works with a fine (or float) accumulator.
- **F = 5 reproduces float's churn** at both τ (50.9 / 43.4% and 6.5 / 6.1%). At τ 0.2 its plain TIES merge breaks
  the language model less (general loss 1.40 vs 7.66) and keeps 10 / 12.5% of the facts, which is chance. Fork B at
  τ 0.05 learned only 65% of its facts with F = 5, one seed.
- **Verdict:** TIES' failure is not an accumulator artifact. The published numbers are float and reproduce exactly.
  docs/ties_merge.md's explanation stands: facts live in trits and floats together, and the forks' changes
  interact. Q6 covers merging in depth.

## (c) The GPU kernel for the fine accumulator

- **Kernel.** `tern/gpu/iops.tern` `tu_update` takes `frac` in its parameter block's former padding word, so the
  layout, the bindings and the F = 0 bits are unchanged. `tern/metal/iops_tern.metal` is regenerated from it
  (`uv run python -m tern.gpuk_msl tern/gpu/iops.tern -o tern/metal/iops_tern.metal`; test_gpu_iops checks it is
  current). The hand-written `tern/metal/iops.metal` `tu_update` (`TERN_GPU_KERNELS=metal`) has the same change.
- **Host.** `rt_bq_tu_update(..., frac)` (`tern/rt_gpu_batch.m`, `tern/rt_batch.h`). `tgpu_trit_update` takes
  `P = [K, S, gamma, seed, t]` or `[..., frac]` (`tern/rt_tensor_gpu.c`, which rejects frac outside 0..5).
  `examples/trit_update.tern` `queue` passes `s[S_F]` and no longer declines F > 0. The LLM trainer's
  `HP.acc_frac > 0` therefore keeps the GPU batch path.
- **Tests** (`tests/test_gpu_tu.py`, driver `tests/gpu_tu_update.tern`). Each case runs a chain of steps on its
  own state, and the kernel is compared with the CPU update `U.update` after every step: trits, accumulators,
  flips. `U.update` is pinned bit for bit to the spec by tests/test_ptrit.py. The cases cover F = 0, 2, 3 and 5;
  shapes 1×1, 5×7, 64×3, 9×40, 66×129 and 130×67; full-range gradients; and a spike. The PRNG keys are checked
  against `tern/intref_bwd.py prng_key`.
  - **Ran here:** in the interpreter's kernel simulation (`tern/gpuk_sim.py`, the kernels' reference semantics),
    as PTX in the PTX simulator, and compiled through the fake CUDA driver on x86-64. All pass. A mutation test,
    launching with frac = 0 on the F > 0 cases, fails every F > 0 case.
  - **Not run here:** `test_tu_kernel_metal_equals_interpreter`, which runs Metal from tern and the hand-written
    Metal, and `test_queue_finer_accumulators_on_gpu`, the real GPU-batch path with `TERN_DEVICE=gpu`. Both need
    a Metal device and are skipped on Linux. **The Metal source has not been compiled by a Metal compiler.** The
    tern → MSL generator is the same one the other kernels use, and its output differs only in the expected lines.
    The hand-written edit is four lines, but it has not been compiled either.
- **Default not flipped:** `HP.acc_frac` stays 0. Flipping it needs the two Metal tests to pass on a Mac, and a
  larger LLM run.

## Reproducing on the Mac at full scale

```sh
# the kernel on Metal (the unverified part)
uv run pytest -q tests/test_gpu_tu.py tests/test_gpu_iops.py tests/test_ptrit.py
# trit SAM: extract the sam branch, then F = 0 vs 5 (3 seeds, plus the gain sweep)
git archive -o /tmp/sam.tar origin/sam sam && mkdir -p /tmp/samroot && tar -xf /tmp/sam.tar -C /tmp/samroot
sh scripts/research_q1/sam_grid.sh /tmp/samroot > sam_grid.log
# wire repair (compiles recover_bench; about a minute in total)
sh scripts/research_q1/wire_grid.sh > wire_grid.log && uv run python scripts/research_q1/wire_summary.py wire_grid.log
# TIES at table-1 scale (MLX; ~30 min per setting on CPU, much less on the GPU)
sh scripts/research_q1/ties_grid.sh > ties_grid.log
# the real test for merging: the TinyStories small preset, float vs fine accumulator
uv run python -m phase2.ties_merge --name tm-small-f5 --preset small --base-steps 4000 --fork-steps 1500 \
    --heal-steps 300 --entities 50 --set acc_frac=5
# the LLM trainer with the fine accumulator, now on the GPU batch path
uv run python -m phase2.check_train_int train --acc-frac 5 ...
```

## Caveats

- SAM: 8×8 digits, 3 seeds, and the gain was picked on the test set. Only the η = 3000 column is untuned.
- Wire: 8 trials per program and damage. The published `u` rows used 4 trials on 4 programs, and I added the
  8-program, 300-step rows.
- TIES: the tiny synthetic setting of table 1 only (100k trits, 40 facts per fork). The float control was
  reproduced, but no larger preset was run.
- Nothing was run on a GPU. The new kernel's integer semantics are pinned in simulation only.
