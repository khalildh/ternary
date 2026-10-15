# Interpretability of the TopK, ternary and binary SAEs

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
   initializing an untied binary SAE with antipodal pairs (do they survive?); Matryoshka for absorption.
