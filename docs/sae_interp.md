# Interpretability of the TopK, ternary and binary SAEs

**Status: provisional** — every measurement here is one seed, ~4M training tokens (1M rows, 4 passes) on the non-decayed `runs/mix-d768-l12/step_07324`; the planned 50M-row SAEs (docs/sae.md) have not been trained, so the findings (including "SOTA-comparable") may change. See [research_status.md](research_status.md).

How interpretable are the ternary-code SAEs of `sae/` (docs/sae.md) compared with a matched TopK SAE and a binary
one, and does the sign help or hurt? A survey of how SAE interpretability is measured and improved (October 2026),
the measurement harness built from it (`sae/interp.py`: LLM-free; `sae/autointerp.py`: LLM-scored), the options it
led to (`--kind binary`, `--split-at`, `--pair-init`), and the measurements.

The starting observation (manual reading of the old trit SAE's feature report): rare latents are often clean
(comparative "more", "we" in worked math, "look" as a verb), frequent ones are syntax (commas, "the"), and **some
ternary latents pack two unrelated features into their + and − polarities** (+ "Confederate / Historic" vs − code
`min / max / x`). The question is whether the sign is a meaningful axis or a cheap way to superpose two features.

## Survey

### Automated interpretability (explain, then score)

- **Bills et al. 2023, "Language models can explain neurons in language models"**
  ([OpenAI](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)): GPT-4 writes an
  explanation from top-activating and random excerpts (activations discretized to 0–10); a simulator predicts
  per-token activations from the explanation alone; the score is the correlation of simulated with true
  activations. Expensive (one simulation per token).
- **Paulo, Mallen, Juang, Belrose 2024, "Automatically Interpreting Millions of Features in LLMs"**
  ([arXiv:2410.13928](https://arxiv.org/abs/2410.13928), EleutherAI `delphi`): the explainer sees ~40 activating
  32-token windows with the active tokens marked `<< >>`; examples **stratified over activation deciles** beat
  top-only (top-only explanations are too narrow); 40 examples saturate, context length 16–64 hardly matters, chain
  of thought doesn't help. Cheap scorers instead of simulation: **detection** (does the window activate the
  feature at all, given the explanation; balanced activating / non-activating windows), **fuzzing** (are the marked
  tokens the right ones), **embedding** (retrieval AUROC), **surprisal**, **intervention**. Fuzzing correlates best
  with simulation (Spearman ≈ 0.75). Gemma-2-9B: median fuzzing / detection 0.76 / 0.74 for a 131k SAE, 0.73 / 0.70
  for 16k, 0.59 / 0.57 for top-k-sparsified neurons. Cost ~$600 per 100k latents with Llama-70B.
- **Gao et al. 2024** ([arXiv:2406.04093](https://arxiv.org/abs/2406.04093)): N2G pattern explanations scored by
  precision / recall, downstream (spliced) loss, probe loss on 61 binary tasks, ablation sparsity.
- **Anthropic, Scaling Monosemanticity** ([2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)):
  a 0–3 specificity rubric rated by Claude per context.

### SAEBench and its metrics

**Karvonen et al. 2025, SAEBench** ([arXiv:2503.09532](https://arxiv.org/abs/2503.09532)), eight metrics:

- **Sparse probing**: per binary task (profession, sentiment, language, programming language, topic; 35 tasks),
  the k ∈ {1, 2, 5} latents of largest mean activation difference between the classes, a logistic probe on them,
  **mean-pooled over the sequence**; test accuracy.
- **Feature absorption** (Chanin et al. 2024, "A is for Absorption", [arXiv:2409.14507](https://arxiv.org/abs/2409.14507)):
  a logistic probe for a token's first letter on the residual stream; the letter's *main* latents by k-sparse
  probing (k grows while F1 gains > τ_fs = 0.03); on tokens where the probe is right but the main latents are silent
  (false negatives), an absorbing latent is one that fires there, has cosine > 0.025 with the probe direction and
  dominates the probe's ablation effect; rate = absorptions / probe true positives. Absorption grows with width and
  sparsity in every SAE family. SAEBench's version allows partial absorption (an absorption fraction).
- **SCR / TPP** (spurious-correlation removal, targeted probe perturbation: ablating a class's latents should only
  hurt that class's probe), **RAVEL** (attribute swaps: cause and isolation), **autointerp** (GPT-4o-mini detection),
  **unlearning** (WMDP-bio).
- Findings: **the sparsity–fidelity frontier does not predict the other metrics**; TopK / BatchTopK best on
  reconstruction; **Matryoshka best on the disentanglement metrics** (absorption, SCR, TPP, RAVEL), its lead growing
  with width; **autointerp barely separates architectures** (TopK, BatchTopK, JumpReLU, Matryoshka about equal at
  L0 40–200); wider dictionaries improve autointerp but worsen absorption ("inverse scaling") except for Matryoshka.

### Absorption, splitting, hedging; LLM-free monosemanticity

- **Matryoshka SAEs** (Bussmann et al. 2025, [arXiv:2503.17547](https://arxiv.org/abs/2503.17547)): nested-prefix
  losses make early latents general; absorption 0.49 → 0.05 on Gemma-2-2B at L0 40 for 2 points of variance
  explained; one latent per first-letter concept instead of three.
- **Feature hedging** (Chanin et al. 2025, [arXiv:2505.11756](https://arxiv.org/abs/2505.11756)): a too-narrow SAE
  mixes correlated features into one latent (the opposite regime of absorption); a "balance Matryoshka" with
  per-level weights helps.
- **OrtSAE** ([arXiv:2509.22033](https://arxiv.org/abs/2509.22033)): a penalty on the max decoder cosine per latent
  (chunked): 65% less absorption, 15% less composition, more unique features. For signed codes the penalty would be
  on |cos| (d and −d are one column).
- **FMS** ([arXiv:2506.19382](https://arxiv.org/abs/2506.19382)): an LLM-free monosemanticity score from decision
  trees on latents against concept labels (accuracy of the best latent, drop when it is removed). Token entropy and
  concept purity are common diagnostics but have no canonical paper.

### Binary, discrete and signed codes

- **Binary Sparse Coding for Interpretability** (Quirke, Shabalin, Belrose 2025, [arXiv:2509.25596](https://arxiv.org/abs/2509.25596)):
  {0, 1} codes (sigmoid STE): unweighted autointerp F1 matches or beats continuous SAEs, but **frequency-weighted
  F1 is worse** and binary transcoders grow ultra-high-frequency latents (> 50% of tokens); "polysemanticity is
  relocated, not removed". Worse FVU and CE.
- **Binary Autoencoder** (Cho et al. 2025, [arXiv:2509.20997](https://arxiv.org/abs/2509.20997)): minibatch entropy
  and covariance penalties against dense / dead binary features.
- **Codebook features** (Tamkin et al. 2023, [arXiv:2310.17230](https://arxiv.org/abs/2310.17230)): VQ codes are more
  precise than neurons on regex-defined features.
- **Sign-aware Gated SAE / Bi-JumpReLU** (Wieciech et al. 2026, [arXiv:2605.28149](https://arxiv.org/abs/2605.28149)),
  the closest work on signed latents: competitive reconstruction with fewer dead latents, and in a blinded audit of
  the top latents "judge-nameable semantic opposition between the two sides of a latent is rare ... for SA-GSAE
  and for all tested baselines": two-sided use is "primarily a capacity mechanism", causally bidirectional under
  intervention but not usually a nameable axis; they note that "unrelated sign-packing" inflates their both-sign
  usage metric. No paper on ternary {−1, 0, +1} SAE codes as such was found.

### Are features bipolar?

- **Toy Models of Superposition** (Elhage et al. 2022, [link](https://transformer-circuits.pub/2022/toy_model/index.html)):
  two sparse features of similar importance share one dimension as an **antipodal pair** (d and −d) once sparse
  enough, and *anti-correlated* (mutually exclusive) features are preferentially packed antipodally; the ReLU
  readout filters the other side. This is exactly the packing seen in the trit SAE: "Confederate" (Wikipedia) and
  `min / max` (code) are in disjoint domains, so they never co-occur, and a ternary code gets the −d slot for free.
- **Antipodal pairs in SAEs**: dense SAE latents form antipodal pairs that reconstruct one residual direction
  (position, binding, entropy, part of speech; [arXiv:2506.15679](https://arxiv.org/abs/2506.15679));
  [arXiv:2607.12166](https://arxiv.org/abs/2607.12166) shows TopK SAEs learning inert atoms for the negative side
  of antipodal ground-truth features.
- **Linear representations with a sign**: concepts as counterfactual-pair directions (male → female,
  English → French; Park et al., [arXiv:2311.03658](https://arxiv.org/abs/2311.03658)); one sentiment axis (Tigges
  et al., [arXiv:2310.15154](https://arxiv.org/abs/2310.15154)); the refusal direction (Arditi et al.,
  [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)). Real bipolar axes exist, but SA-GSAE's audit suggests they
  are a minority of what signed latents encode.

## What applies to us

1. Expect most two-sided ternary latents to be **capacity packing** of mutually exclusive features, not semantic
   axes (Toy Models' condition; SA-GSAE's audit). Measure it: per latent, are the + and − sides related?
2. Treat each polarity as its own unit for every per-feature metric (explanations, purity, probing), and compare
   with a **binary** SAE (the same code without the sign) at the same m (same dictionary) and at 2m (the same number
   of one-sided units), plus TopK.
3. LLM-free proxies with labels we have for free: the corpus source (8 sources of data/mix), the token's class,
   the position in the document; sparse probing as SAEBench (k-sparse, mean difference selection, **pooled** for
   sequence-level labels); first-letter absorption.
4. Autointerp: explain-then-detect with stratified examples; the other polarity's windows as **hard negatives**;
   report frequency-weighted scores (binary-code inflation); an LLM judgment of the two sides' relation.
5. Improvements to try for trits: make incoherent latents one-sided (split them); let the data decide by
   initializing an untied binary SAE with antipodal pairs (`--pair-init`: implemented, not yet run); Matryoshka for
   absorption.

## The harness

`sae/interp.py` (no LLM; ~1 min per SAE on 262k rows):

```sh
uv run python -m sae.interp --sae build/sae/trit.npz [more.npz ..] --acts build/sae/vb [--residual-baseline]
```

writes `SAE.interp.json`. Units are one-sided features: a topk / binary latent, or one polarity of a trit latent.

- **Sign coherence** (trit / trit2): a latent with ≥ 200 activations is *one-sided* if its minor polarity has < 5% of
  them, else *bipolar*; its + and − units are compared by five signals: token-distribution cosine (tok), cosine of
  the centered mean token embeddings (the model's tied E; emb), of the centered label profiles (source, token
  class, position; lab), of the centered co-activation profiles over the other latents (co), and of the centered
  mean residual inputs with the latent's encoder and decoder directions projected out (res). Each signal becomes
  its (mid-rank) percentile among null pairs (the + unit of one bipolar latent vs the − unit of another), the
  relatedness r is their mean, and r > 0.8 counts as **related** (coherent bipolar), else **two unrelated
  features**. Calibration printed with every run: the null pairs' rate at that threshold (~6%), split halves of one
  unit (always related), and, as a positive control for *related but distinct* features, latent pairs with decoder
  cosine 0.4–0.8 (81–95% related). On synthetic data with planted coherent / unrelated bipolar latents
  (`sae/synth.py planted_polarity`) it separates them perfectly (tests). For one-sided SAEs the same runs on
  antipodal decoder pairs (cos < −0.8), if any (none were found: < 0.1% of latents).
- **Proxies**: per unit with ≥ 20 activations, token entropy, top-token share, purity of source / token class /
  position (base rates 0.125 / 0.58), document concentration (medians, and activation-weighted).
- **Sparse probing** (SAEBench-style): k ∈ {1, 2, 5, 20} units chosen by |mean difference| on the training split, a
  logistic regression, balanced accuracy on held-out documents (chunk 3 of every source); source tasks on codes
  mean-pooled over 64-token segments (8 one-vs-rest tasks), token-class tasks per token (6). Trit also with signed
  latents as features (the same numbers), topk also with its support only (activations replaced by 1).
- **Absorption** (first letter, simplified Chanin et al.): residual probe → main units by k-sparse probing (τ 0.03)
  → miss and absorption rates on the probe's true positives (absorbing: the top contributor along the probe has
  decoder cosine ≥ 0.1 and ≥ 40% of the reconstruction's projection).

`sae/autointerp.py` (LLM): explain from 30 activating windows stratified over score deciles (32 tokens, active tokens
`<< >>`), detect on 10 held-out activating + 10 random non-activating windows (+ 5 windows of the other polarity,
hard negatives, for trit units); for trit also an LLM judgment of 40 random bipolar latents' two sides (same /
opposite / related / unrelated):

```sh
uv run python -m sae.autointerp --sae build/sae/trit.npz --acts build/sae/vb --units 60 --pairs 40
```

Backend: the `anthropic` SDK with ANTHROPIC_API_KEY, else Claude Code headless (`claude -p`, no tools, no MCP, a
one-line system prompt, `MAX_THINKING_TOKENS=0`: without it haiku thinks for ~3k tokens per call, 10x the cost).
Only the corpus's text windows are sent. claude-haiku-4-5: ~$0.003 per call, ~$0.45 and ~2–3 min per SAE (4 workers).

## Measurements

Data: layer 6 of `runs/mix-d768-l12/step_07324`. Training: 1,048,576 rows of train.bin from token 400M (a new i16s
dump; the smoke run had 204,800), 1000 steps × 4096 rows (4 passes), m = 16384, k = 32, `--dead-tokens 1000000`,
seed 0; all coded SAEs with `--pre-norm --gain --anneal 0.5`. Evaluation: the old 32k-row smoke valid set (FVU
"smoke", comparable with docs/sae_research.md) and a **broad valid set**: 262,144 int32 rows, 4 chunks of 8
windows spread over each of the 8 `valid_<source>.bin` files (chat, cosmopedia, fineweb-edu, gutenberg, math,
python, tinystories, wikipedia; ~1,300 documents, where the old valid set is mostly a few). Δloss: the spliced
integer model over 16 windows of valid.bin (clean 3.9334, mean ablation 8.0810). Single seed; the autointerp
standard errors are over the ~58 scored units.

| SAE | FVU smoke / broad | dead (broad) | Δloss | one-sided / bipolar latents | bipolar related (LLM: unrelated) | unrelated packing, of latents | neighbors related | token entropy | source / class purity | probe source k1/5/20 | probe class k1/5/20 | autointerp detection (freq-weighted) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| topk | **0.0530** / 0.0525 | 0.009 | **+0.039** | (one-sided) | | 0 | 0.92 | 3.70 | 0.30 / 0.83 | 0.62 / 0.78 / 0.82 | 0.68 / 0.79 / 0.84 | 0.693 ± 0.020 (0.751) |
| binary, m | 0.0782 / 0.0781 | 0.011 | +0.066 | (one-sided) | | 0 | 0.88 | 3.42 | 0.31 / 0.92 | 0.57 / 0.62 / 0.67 | 0.64 / 0.69 / 0.76 | 0.700 ± 0.021 (0.702) |
| binary, 2m | 0.0766 / 0.0764 | 0.071 | +0.058 | (one-sided) | | 0 | 0.81 | 3.21 | 0.33 / 0.94 | 0.58 / 0.61 / 0.64 | 0.63 / 0.69 / 0.74 | |
| trit | 0.0800 / 0.0797 | 0.000 | +0.062 | 0.82 / 0.18 | 0.08 (32 / 40) | 0.165 | 0.89 | 2.75 | 0.32 / 0.94 | 0.62 / 0.64 / 0.69 | 0.61 / 0.68 / 0.74 | **0.761 ± 0.021** (0.736) |
| trit `--split-at 0.3,0.6` | 0.0800 / 0.0799 | 0.004 | +0.064 | 0.96 / 0.04 | **0.31 (16 / 40)** | **0.025** | 0.82 | 3.18 | 0.31 / 0.93 | 0.62 / 0.65 / 0.68 | 0.63 / 0.67 / 0.76 | 0.746 ± 0.020 (0.735) |
| trit `--matryoshka 1024,4096` | 0.0847 / 0.0848 | 0.000 | +0.072 | 0.83 / 0.17 | 0.09 | 0.158 | 0.95 | 2.96 | 0.32 / 0.93 | 0.63 / 0.69 / 0.73 | 0.63 / 0.70 / 0.75 | |
| old smoke trit (no options, 200k rows) | 0.1154 / 0.1187 | 0.281 | +0.109 | 0.86 / 0.14 | 0.07 | 0.13 | 0.99 | 3.44 | 0.31 / 0.93 | 0.70 / 0.75 / – | 0.69 / 0.78 / – | |

Reference: a dense logistic probe on the 768-dim residual stream: source 0.91, token class 0.99. TopK with its
support only (activations → 1): source 0.72 / 0.84 / 0.85, class 0.70 / 0.77 / 0.85, so TopK's probing lead does not
come from its magnitudes. First-letter absorption is uninformative at this scale: the residual probe reaches 0.79,
but no SAE has first-letter latents (main-unit F1 0.29–0.31, ~1.1 main units, miss rate 0.73–0.75 for all) and the
absorption rate is < 1% everywhere; the test needs a model whose latents encode spelling.

The trit sign-coherence detail: of 12,153 evaluable latents 18% are bipolar (the median minor share is 0.3%: most
latents are one-sided in practice); of those, r has median 0.59 (null 0.49), and only 8% are related, against 6% of
random pairs. Per signal (pairs / null median / null 95th percentile / halves): res 0.13 / 0.00 / 0.20 / 0.99, lab
0.05 / −0.02 / 0.87 / 0.97, emb 0.04 / 0.02 / 0.37 / 0.99, co 0.004 / 0.003 / 0.036 / 0.98, tok 0 / 0 / 0 / 0.99 (the
two sides almost never share a token). The LLM judge (40 random bipolar latents) agrees: 32 unrelated, 8
"opposite", of which one is a clean semantic axis (+ he / him / his vs − she / her, r 0.81) and the rest loose
contrasts (code vs prose, technical vs narrative). The judge's "opposite" latents have mean r 0.62 vs 0.60 for its
"unrelated": per latent the metric and the judge agree only roughly, in aggregate they agree. In detection, the
explanation of one polarity rejects 82% of the other polarity's windows: the two sides read as different features.

**Splitting** (4,355 latents made one-sided at 30% of training, 535 more at 60%, 1,424 minor sides moved to spare
latents; 5,913 one-sided at the end) costs nothing measurable: FVU 0.0800 → 0.0800, Δloss +0.062 → +0.064 (within
the 16k-token noise). Latents packing two unrelated features drop from 16.5% to 2.5%. The remaining bipolar latents
are mostly related, by the metric (31% vs 8%) and by the judge (24 of 40 same / opposite / related, vs 8 of 40):
she / he again, the same token in prose vs code (commas, "the", quotes), code vs narrative. One polarity's
explanation now rejects only 52% of the other's windows. Per-unit detection is unchanged within noise (0.746 vs
0.761).

**Matryoshka** costs 0.005 FVU and 0.01 nats. It does not change sign packing (15.8%) and changes probing a little
(k5 source 0.69 vs 0.64, class 0.70 vs 0.68, within what one seed can show). Its absorption effect can't be judged
here (see above).

## Findings

1. **Is the trit SAE SOTA-comparable on interpretability?** On the measures that transfer, per unit, yes.
   Autointerp detection is 0.76 ± 0.02 for a trit polarity, 0.69 ± 0.02 for a TopK latent and 0.70 for a binary
   one (frequency-weighted 0.74 / 0.75 / 0.70). That is the range of EleutherAI's 0.70–0.74 for 16k–131k SAEs on
   Gemma-2-9B (a different model, explainer and example budget, so indicative only). As in Binary Sparse Coding
   (2509.25596), the magnitude-free code's unweighted score is inflated relative to its frequency-weighted one.
   Purity and probing are at the binary SAE's level. TopK probes better (source k5 0.78 vs 0.64) and reconstructs
   and splices much better (FVU 0.053 vs 0.080, Δloss +0.039 vs +0.062). No variant has ultra-high-frequency
   latents (none above 10% of tokens, except 0.1% of TopK's).
2. **Do trits help?** Not as an axis. At the same m the binary SAE, with no sign at all, reconstructs as well as
   trit (FVU 0.078 vs 0.080, Δloss +0.066 vs +0.062). 2m binary latents add little (0.076, +0.058) after 4 passes.
   82% of the latents barely use the sign, and 92% of those that do use it pack two unrelated features. That is
   capacity, as Toy Models of Superposition predicts for mutually exclusive features and as SA-GSAE's audit
   (2605.28149) found for signed latents. Nameable bipolar axes exist (he / she) but are rare.
3. **The sign can be made honest for free.** `--split-at 0.3,0.6` removes 85% of the unrelated packing at no
   reconstruction or loss cost, and the remaining two-sided latents are mostly real contrasts. It is the
   recommended setting for SAEs whose codes are to be read. The triadic-memory use (SDR codes) doesn't need it.
4. **Caveats.**
   - One seed and 4M training tokens, so nothing is converged.
   - Splices cover 16k tokens; differences below ~0.005 nats are noise.
   - Autointerp scored 58 units per SAE (± 0.02), with one model as both explainer and scorer.
   - The label signals are coarse (8 sources), so "related" means related by context, token and residual geometry,
     not by meaning.
   - Autointerp ran on 4 SAEs, one more than the planned 3; total cost $1.87, ~10 min.
